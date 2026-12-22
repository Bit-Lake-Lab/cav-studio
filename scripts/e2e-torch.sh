#!/usr/bin/env bash
# End-to-end check of the PyTorch engine, headless:
#
#   1. builds the control and the agent images (native and agent-torch),
#   2. starts the control on the host with a temporary data dir,
#   3. starts agent-1 (native) and agent-torch (PyTorch on CPU) in Docker and,
#      when CAV_STUDIO_PYTHON names a Python with PyTorch, an agent on the host
#      (on a Mac: PyTorch on the GPU through MPS),
#   4. creates a text dataset from samples/llm/stories/en (a path source the
#      control reads, one record per paragraph) and a small causal_lm run (llama-tiny, quick preset) with
#      engine auto on every node: nodes with an accelerator train with
#      PyTorch, the others natively, and their weights average into one model,
#   5. runs a second, short run with engine pytorch on agent-torch alone
#      (PyTorch on CPU inside Docker),
#   6. checks: both runs completed, every node contributed, the engines in
#      the rounds (native and pytorch in the first run when the host agent is
#      there, pytorch on cpu in the second), the loss fell, the perplexity was
#      reported; prints engine@device and tokens/s per node and the
#      held-out perplexity after each round,
#   7. tears everything down, also on failure.
#
# Needs: Docker, cargo, curl, jq, python3. Env: CAV_STUDIO_E2E_PORT (7793),
# CAV_STUDIO_E2E_ROUNDS (6), CAV_STUDIO_E2E_TEMPLATE (llama-tiny),
# CAV_STUDIO_E2E_DATA (samples/llm/stories/en), CAV_STUDIO_PYTHON (the host
# agent's Python; unset = no host agent), CAV_STUDIO_E2E_KEEP=1 to keep the
# temp dir.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${CAV_STUDIO_E2E_PORT:-7793}"
ROUNDS="${CAV_STUDIO_E2E_ROUNDS:-6}"
TEMPLATE="${CAV_STUDIO_E2E_TEMPLATE:-llama-tiny}"
DATA="${CAV_STUDIO_E2E_DATA:-$ROOT/samples/llm/stories/en}"
PROJECT="${CAV_STUDIO_E2E_PROJECT:-cav-studio-torch-e2e}"
COMPOSE=(docker compose -p "$PROJECT" -f "$ROOT/docker/compose.yml" --profile torch)
WORK="$(mktemp -d "${TMPDIR:-/tmp}/cav-studio-e2e-torch.XXXXXX")"
BASE="http://127.0.0.1:$PORT"
CONTROL_PID=""
HOST_PID=""
HOST_AGENT=0
[ -n "${CAV_STUDIO_PYTHON:-}" ] && HOST_AGENT=1

log() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
fail() { printf '\n\033[31mFAIL: %s\033[0m\n' "$*" >&2; exit 1; }

cleanup() {
    local status=$?
    set +e
    if [ "$status" -ne 0 ]; then
        echo "--- control log (tail) ---"; tail -n 60 "$WORK/control.log" 2>/dev/null
        echo "--- agent logs (tail) ---"; "${COMPOSE[@]}" logs --no-color --tail 40 2>/dev/null
        [ "$HOST_AGENT" = 1 ] && { echo "--- host agent log (tail) ---"; tail -n 40 "$WORK/host-agent.log" 2>/dev/null; }
    fi
    log "tearing down"
    "${COMPOSE[@]}" down -v --remove-orphans >/dev/null 2>&1
    for pid in "$HOST_PID" "$CONTROL_PID"; do
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then kill "$pid"; wait "$pid" 2>/dev/null; fi
    done
    if [ "${CAV_STUDIO_E2E_KEEP:-0}" = "1" ]; then echo "kept $WORK"; else rm -rf "$WORK"; fi
    [ "$status" -eq 0 ] && printf '\n\033[32mE2E PASSED\033[0m\n' || printf '\n\033[31mE2E FAILED (%s)\033[0m\n' "$status"
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

for tool in docker cargo curl jq python3; do
    command -v "$tool" >/dev/null || fail "$tool is required"
done
[ -d "$DATA" ] || fail "no dataset folder $DATA"
if curl -fsS "$BASE/v1/status" >/dev/null 2>&1; then
    fail "something already answers on port $PORT"
fi

api() { # api METHOD PATH [JSON]
    local method=$1 path=$2 body=${3:-}
    if [ -n "$body" ]; then
        curl -fsS -X "$method" -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
            --data "$body" "$BASE$path"
    else
        curl -fsS -X "$method" -H "Authorization: Bearer $TOKEN" "$BASE$path"
    fi
}

wait_for() { # wait_for DESCRIPTION TIMEOUT_SECS COMMAND...
    local what=$1 timeout=$2; shift 2
    local start=$SECONDS
    until "$@"; do
        if [ $((SECONDS - start)) -ge "$timeout" ]; then fail "timed out waiting for $what"; fi
        sleep 0.5
    done
}

log "building the control$([ "$HOST_AGENT" = 1 ] && echo " and the host agent")"
PACKAGES=(-p cav-studio-control)
[ "$HOST_AGENT" = 1 ] && PACKAGES+=(-p cav-studio-agent)
(cd "$ROOT/rust" && cargo build --release "${PACKAGES[@]}")

log "building the agent images (native and agent-torch)"
"${COMPOSE[@]}" build agent-1 agent-torch

log "starting the control on :$PORT (data dir $WORK/control)"
"$ROOT/rust/target/release/cav-studio-control" --data-dir "$WORK/control" --listen "0.0.0.0:$PORT" \
    --advertise "http://host.docker.internal:$PORT" >"$WORK/control.log" 2>&1 &
CONTROL_PID=$!
wait_for "the control" 30 curl -fsS -o /dev/null "$BASE/v1/status"
TOKEN="$(cat "$WORK/control/admin.token")"

code() { api POST /v1/enroll-codes '{"labels":["e2e"]}' | jq -r .enroll.code; }
CODE1="$(code)"; CODE3="$(code)"

log "starting agent-1 (native) and agent-torch (PyTorch, CPU)"
CAV_STUDIO_SERVER="http://host.docker.internal:$PORT" CAV_STUDIO_CODE_1="$CODE1" CAV_STUDIO_CODE_3="$CODE3" \
    "${COMPOSE[@]}" up -d agent-1 agent-torch
EXPECTED=2
if [ "$HOST_AGENT" = 1 ]; then
    log "starting an agent on the host with $CAV_STUDIO_PYTHON"
    AGENT="$ROOT/rust/target/release/cav-studio-agent"
    "$AGENT" --data-dir "$WORK/host-agent" join --server "$BASE" --code "$(code)" \
        --name host --labels e2e,host >/dev/null
    "$AGENT" --data-dir "$WORK/host-agent" run >"$WORK/host-agent.log" 2>&1 &
    HOST_PID=$!
    EXPECTED=3
fi
online() { [ "$(api GET '/v1/nodes?state=online,busy' | jq '.items | length')" -ge "$EXPECTED" ]; }
wait_for "$EXPECTED online nodes" 180 online
# PyTorch is probed at start (a few seconds): wait until agent-torch reports it.
has_torch() { api GET '/v1/nodes?engine=pytorch' | jq -e 'any(.items[]; .name == "agent-torch")' >/dev/null; }
wait_for "agent-torch to report the pytorch engine" 120 has_torch
NODES="$(api GET /v1/nodes | jq .items)"
jq -r '.[] | "  \(.name)  \(.id)  \(.hardware.os)/\(.hardware.arch)  container=\(.hardware.container)  " +
    ([.engines[] | "\(.kind) [\([.devices[] | "\(.id)\(if .tflops then " \(.tflops * 100 | round / 100) TFLOPS" else "" end)"] | join(", "))]"] | join("  "))' <<<"$NODES"
N1="$(jq -r '.[] | select(.name == "agent-1") | .id' <<<"$NODES")"
NT="$(jq -r '.[] | select(.name == "agent-torch") | .id' <<<"$NODES")"
export NH; NH="$(jq -r '.[] | select(.name == "host") | .id' <<<"$NODES")"
[ -n "$N1" ] && [ -n "$NT" ] || fail "nodes not found by name"
ALL="$(jq -c '[.[].id]' <<<"$NODES")"

log "creating a text dataset from $DATA (a path the control reads, one record per paragraph)"
DS="$(api POST /v1/datasets "$(jq -n --arg path "$DATA" \
    '{name: "stories", kind: "text", source: {type: "path", path: $path, split: "paragraphs"}}')")"
VID="$(jq -r '.first.id' <<<"$DS")"
jq -r '.first | "  version \(.id): \(.stats.records) records, \(.stats.holdout_records) held out, \(.stats.tokens) tokens"' <<<"$DS"

TPL="$(api GET "/v1/templates/$TEMPLATE" 2>/dev/null)" \
    || fail "the control has no template $TEMPLATE (it needs the engine's contract-v2 template catalog)"
jq -e 'any(.trainable_with[]; . == "pytorch")' <<<"$TPL" >/dev/null \
    || fail "the engine does not list pytorch for $TEMPLATE (trainable_with: $(jq -c .trainable_with <<<"$TPL"))"

create_run() { # create_run NAME ENGINE ROUNDS NODES_JSON
    local recipe
    recipe="$(jq --arg engine "$2" --argjson rounds "$3" \
        '.presets.quick | .rounds = $rounds | .eval_every_rounds = 1
         | .round_timeout_secs = 600 | .engine = $engine | .precision = "fp32"' <<<"$TPL")"
    api POST /v1/runs "$(jq -n --arg name "$1" --arg vid "$VID" --arg t "$TEMPLATE" \
        --argjson recipe "$recipe" --argjson ids "$4" \
        '{name: $name, dataset_version: $vid, architecture: {type: "template", id: $t},
          recipe: $recipe, nodes: {ids: $ids}, hypothesis: "engines average into one model"}')"
}

wait_run() { # wait_run RUN_ID TIMEOUT
    finished() { local s; s="$(api GET "/v1/runs/$1" | jq -r .state)"; [ "$s" != running ] && [ "$s" != queued ]; }
    wait_for "run $1 to finish" "$2" finished "$1"
}

name_of() { jq -r --arg id "$1" '.[] | select(.id == $id) | .name' <<<"$NODES"; }

show_rounds() { # show_rounds ROUNDS_JSON
    jq -r --argjson nodes "$NODES" '
        ($nodes | map({(.id): .name}) | add) as $names |
        sort_by(.round)[] |
        "  round \(.round | tostring | (" " * (2 - length)) + .)  " +
        ([.members[] | "\($names[.node_id] // .node_id):\(.outcome)/\(.engine // "?")@\(.device // "?")/\(.tokens_per_sec // 0 | floor) tok/s"] | join("  ")) +
        "  loss=\(.train_loss // 0 | . * 1000 | round / 1000)  ppl=\(.eval.perplexity // 0 | . * 100 | round / 100)  \(.ended_at - .started_at)ms"' <<<"$1"
}

# Per node over a run: engine@device and the median tokens/s of its rounds.
show_members() { # show_members ROUNDS_JSON
    jq -r --argjson nodes "$NODES" '
        ($nodes | map({(.id): .name}) | add) as $names |
        [.[].members[] | select(.outcome == "done")] | group_by(.node_id)[] |
        (map(.tokens_per_sec // 0) | sort) as $t |
        "  \($names[.[0].node_id] // .[0].node_id): \(map("\(.engine)@\(.device)") | unique | join(", ")), " +
        "\(length) rounds, median \($t[(($t | length) / 2 | floor)] | floor) tok/s"' <<<"$1"
}

# Held-out perplexity after each round.
show_perplexity() { # show_perplexity ROUNDS_JSON
    jq -r '[sort_by(.round)[] | select(.eval.perplexity) | "\(.round): \(.eval.perplexity * 100 | round / 100)"]
        | "  held-out perplexity by round: " + join(", ")' <<<"$1"
}

check() { if eval "$2"; then echo "  ok    $1"; else echo "  FAIL  $1"; FAILED=1; fi; }
FAILED=0

log "run 1: $TEMPLATE, engine auto, $ROUNDS rounds on every node"
RID="$(create_run "e2e torch mixed" auto "$ROUNDS" "$ALL" | jq -r .id)"
wait_run "$RID" 1800
RUN="$(api GET "/v1/runs/$RID")"
R1="$(api GET "/v1/runs/$RID/rounds?sort=round&limit=500" | jq .items)"
show_rounds "$R1"
show_members "$R1"
show_perplexity "$R1"
STATE="$(jq -r .state <<<"$RUN")"
ENGINES="$(jq -c '[.[].members[] | select(.outcome == "done") | .engine] | unique' <<<"$R1")"
FIRST="$(jq -r 'sort_by(.round) | .[0].train_loss // empty' <<<"$R1")"
LAST="$(jq -r 'sort_by(.round) | .[-1].train_loss // empty' <<<"$R1")"
PPL="$(jq -r '[.[] | .eval.perplexity // empty] | last // empty' <<<"$R1")"
check "run 1 completed (state: $STATE)" '[ "$STATE" = completed ]'
check "every node contributed to run 1" \
    '[ "$(jq "[.[].members[] | select(.outcome == \"done\") | .node_id] | unique | length" <<<"$R1")" -eq "$EXPECTED" ]'
if [ "$HOST_AGENT" = 1 ]; then
    check "both engines trained run 1 (engines: $ENGINES)" '[ "$ENGINES" = "[\"native\",\"pytorch\"]" ]'
    check "the host trained with PyTorch on an accelerator" \
        'jq -e --arg h "$NH" "any(.[].members[]; .node_id == \$h and .engine == \"pytorch\" and .device != \"cpu\")" <<<"$R1" >/dev/null'
else
    echo "  note  no accelerator node (set CAV_STUDIO_PYTHON for a host agent): run 1 trains natively everywhere (engines: $ENGINES)"
fi
check "the training loss fell ($FIRST → $LAST)" \
    'python3 -c "import sys; sys.exit(0 if float(sys.argv[2]) < float(sys.argv[1]) else 1)" "$FIRST" "$LAST"'
check "perplexity reported ($PPL)" '[ -n "$PPL" ]'

log "run 2: $TEMPLATE, engine pytorch, 3 rounds on agent-torch (PyTorch on CPU in Docker)"
RID2="$(create_run "e2e torch cpu" pytorch 3 "[\"$NT\"]" | jq -r .id)"
wait_run "$RID2" 1200
R2="$(api GET "/v1/runs/$RID2/rounds?sort=round&limit=500" | jq .items)"
show_rounds "$R2"
show_members "$R2"
show_perplexity "$R2"
STATE2="$(api GET "/v1/runs/$RID2" | jq -r .state)"
check "run 2 completed (state: $STATE2)" '[ "$STATE2" = completed ]'
check "agent-torch trained run 2 with PyTorch on cpu" \
    'jq -e "[.[].members[] | select(.outcome == \"done\")] | length > 0 and all(.engine == \"pytorch\" and .device == \"cpu\")" <<<"$R2" >/dev/null'
check "tokens per second reported" \
    'jq -e "any(.[].members[]; (.tokens_per_sec // 0) > 0)" <<<"$R2" >/dev/null'

GEN="$(api POST "/v1/runs/$RID/infer" '{"op":"generate","prompt":"Once upon a time","max_tokens":40,"temperature":0,"top_k":0}' || true)"
[ -n "$GEN" ] && echo "  run 1 continues \"Once upon a time\": $(jq -r '.text // .' <<<"$GEN" | head -c 300)"
[ "$FAILED" -eq 0 ] || fail "some checks failed"
