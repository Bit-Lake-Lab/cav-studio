#!/usr/bin/env bash
# End-to-end check of CavStudio with Docker, headless:
#
#   1. builds the control (native) and the agent image,
#   2. starts the control on the host with a temporary data dir,
#   3. creates two enrollment codes and starts agent-1 and agent-2 in Docker,
#   4. creates a semantic_toy text dataset and a word2vec run on both agents,
#   5. removes agent-2 from the run mid-way and adds it back,
#   6. checks: both nodes contributed, per-node metrics exist, the rounds show
#      the membership change, neighbor accuracy is far above chance, the
#      export zip is valid, and the v2 reads: pages and cursors, the dataset
#      preview, bounded chart series, the activity feed and engines,
#   7. tears everything down, also on failure.
#
# Needs: Docker, cargo, curl, jq, python3. Env: CAV_STUDIO_E2E_PORT (7790, so
# a control already on the default 7700 is left alone), CAV_STUDIO_E2E_PROJECT
# (cav-studio-e2e: the compose project; give each concurrent run its own),
# CAV_STUDIO_E2E_RECORDS (20000), CAV_STUDIO_E2E_ROUNDS (24),
# CAV_STUDIO_E2E_KEEP=1 to keep the temp dir.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${CAV_STUDIO_E2E_PORT:-7790}"
RECORDS="${CAV_STUDIO_E2E_RECORDS:-20000}"
ROUNDS="${CAV_STUDIO_E2E_ROUNDS:-24}"
PROJECT="${CAV_STUDIO_E2E_PROJECT:-cav-studio-e2e}"
COMPOSE=(docker compose -p "$PROJECT" -f "$ROOT/docker/compose.yml")
WORK="$(mktemp -d "${TMPDIR:-/tmp}/cav-studio-e2e.XXXXXX")"
BASE="http://127.0.0.1:$PORT"
CONTROL_PID=""

log() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
fail() { printf '\n\033[31mFAIL: %s\033[0m\n' "$*" >&2; exit 1; }

cleanup() {
    local status=$?
    set +e
    if [ "$status" -ne 0 ]; then
        echo "--- control log (tail) ---"; tail -n 60 "$WORK/control.log" 2>/dev/null
        echo "--- agent logs (tail) ---"; "${COMPOSE[@]}" logs --no-color --tail 40 2>/dev/null
    fi
    log "tearing down"
    "${COMPOSE[@]}" down -v --remove-orphans >/dev/null 2>&1
    if [ -n "$CONTROL_PID" ] && kill -0 "$CONTROL_PID" 2>/dev/null; then
        kill "$CONTROL_PID"; wait "$CONTROL_PID" 2>/dev/null
    fi
    if [ "${CAV_STUDIO_E2E_KEEP:-0}" = "1" ]; then echo "kept $WORK"; else rm -rf "$WORK"; fi
    [ "$status" -eq 0 ] && printf '\n\033[32mE2E PASSED\033[0m\n' || printf '\n\033[31mE2E FAILED (%s)\033[0m\n' "$status"
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

for tool in docker cargo curl jq python3; do
    command -v "$tool" >/dev/null || fail "$tool is required"
done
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
        sleep 0.2
    done
}

log "building the control"
(cd "$ROOT/rust" && cargo build --release -p cav-studio-control)

log "building the agent image"
"${COMPOSE[@]}" build

log "starting the control on :$PORT (data dir $WORK/control)"
"$ROOT/rust/target/release/cav-studio-control" --data-dir "$WORK/control" --listen "0.0.0.0:$PORT" \
    --advertise "http://host.docker.internal:$PORT" >"$WORK/control.log" 2>&1 &
CONTROL_PID=$!
wait_for "the control" 30 curl -fsS -o /dev/null "$BASE/v1/status"
TOKEN="$(cat "$WORK/control/admin.token")"

log "creating two enrollment codes"
CODE1="$(api POST /v1/enroll-codes '{"labels":["e2e"]}' | jq -r .enroll.code)"
CODE2="$(api POST /v1/enroll-codes '{"labels":["e2e"]}' | jq -r .enroll.code)"
echo "agent-1: $CODE1   agent-2: $CODE2"

log "starting agent-1 and agent-2"
CAV_STUDIO_SERVER="http://host.docker.internal:$PORT" CAV_STUDIO_CODE_1="$CODE1" CAV_STUDIO_CODE_2="$CODE2" \
    "${COMPOSE[@]}" up -d
online() { [ "$(api GET '/v1/nodes?state=online,busy' | jq '.items | length')" -ge 2 ]; }
wait_for "two online nodes" 120 online
NODES="$(api GET /v1/nodes | jq .items)"
N1="$(jq -r '.[] | select(.name == "agent-1") | .id' <<<"$NODES")"
N2="$(jq -r '.[] | select(.name == "agent-2") | .id' <<<"$NODES")"
jq -r '.[] | "  \(.name)  \(.id)  \(.hardware.os)/\(.hardware.arch)  cpus=\(.hardware.cpus)  container=\(.hardware.container)  gflops=\(.calibration.cpu_gflops | floor)  down=\(.calibration.download_mbps // 0 | floor) Mb/s  engines=\([.engines[].kind] | join(","))  labels=\(.labels | join(","))"' <<<"$NODES"
[ -n "$N1" ] && [ -n "$N2" ] || fail "nodes not found by name"

log "creating a semantic_toy dataset ($RECORDS records)"
DS="$(api POST /v1/datasets "{\"name\":\"semantic toy\",\"kind\":\"text\",\"source\":{\"type\":\"synthetic\",\"generator\":\"semantic_toy\",\"records\":$RECORDS,\"seed\":1}}")"
DSID="$(jq -r .id <<<"$DS")"
VID="$(jq -r '.first.id' <<<"$DS")"
jq -r '.first | "  version \(.id): \(.stats.records) records, \(.stats.holdout_records) held out, \(.stats.distinct_words) words"' <<<"$DS"

log "creating a word2vec run on both agents"
RECIPE="$(api GET /v1/templates/word2vec | jq --argjson rounds "$ROUNDS" \
    '.presets.quick | .rounds = $rounds | .eval_every_rounds = 1 | .round_timeout_secs = 120')"
RUN="$(api POST /v1/runs "$(jq -n --arg vid "$VID" --arg n1 "$N1" --arg n2 "$N2" --argjson recipe "$RECIPE" \
    '{name: "e2e word2vec", dataset_version: $vid, architecture: {type: "template", id: "word2vec"},
      recipe: $recipe, nodes: {ids: [$n1, $n2]}, hypothesis: "word groups cluster together"}')")"
RID="$(jq -r .id <<<"$RUN")"
jq -r '"  run \(.id): vocab \(.vocab_size), \(.params) params, \(.recipe.rounds) rounds × \(.recipe.inner_steps) steps, global batch \(.recipe.global_batch)"' <<<"$RUN"

round_at_least() { [ "$(api GET "/v1/runs/$RID" | jq .round)" -ge "$1" ]; }
wait_for "round 3" 300 round_at_least 3

log "removing agent-2 from the run (takes effect at the next round boundary)"
api PUT "/v1/runs/$RID/members" "{\"remove\":[\"$N2\"]}" | jq -r '.members[] | "  \(.node_id) joined=\(.joined_round) left=\(.left_round) pending=\(.pending)"'
solo_round() { api GET "/v1/runs/$RID/rounds" | jq -e "any(.items[]; (.members | length) == 1)" >/dev/null; }
wait_for "a round with agent-1 alone" 300 solo_round

log "adding agent-2 back"
api PUT "/v1/runs/$RID/members" "{\"add\":[\"$N2\"]}" | jq -r '.members[] | "  \(.node_id) joined=\(.joined_round) left=\(.left_round) pending=\(.pending)"'

finished() { [ "$(api GET "/v1/runs/$RID" | jq -r .state)" != "running" ] && [ "$(api GET "/v1/runs/$RID" | jq -r .state)" != "queued" ]; }
wait_for "the run to finish" 900 finished

RUN="$(api GET "/v1/runs/$RID")"
ROUNDS_JSON="$(api GET "/v1/runs/$RID/rounds?sort=round&limit=500" | jq .items)"

log "rounds"
jq -r --arg n1 "$N1" --arg n2 "$N2" '.[] |
    "  round \(.round | tostring | (" " * (2 - length)) + .)  " +
    ([.members[] | "\(if .node_id == $n1 then "agent-1" elif .node_id == $n2 then "agent-2" else .node_id end):\(.outcome)/b\(.batch)/\(.examples_per_sec | floor)ex/s/\(.engine)"] | join("  ")) +
    "  loss=\(.train_loss // 0 | . * 1000 | round / 1000)  acc=\(.eval.neighbor_accuracy // 0 | . * 1000 | round / 1000)  \(.ended_at - .started_at)ms"' <<<"$ROUNDS_JSON"

log "per-node metrics"
for pair in "agent-1:$N1" "agent-2:$N2"; do
    name=${pair%%:*}; id=${pair#*:}
    page="$(api GET "/v1/runs/$RID/metrics?names=train/loss,train/examples_per_sec,sys/cpu_pct&node=$id")"
    jq -r --arg name "$name" '
        [.points[] | select(.name == "train/loss")] as $l |
        [.points[] | select(.name == "train/examples_per_sec") | .value] as $s |
        [.points[] | select(.name == "sys/cpu_pct") | .value] as $c |
        "  \($name): \($l | length) loss points (first \($l[0].value * 1000 | round / 1000), last \($l[-1].value * 1000 | round / 1000)), mean \(if ($s|length) > 0 then ($s | add / length | floor) else 0 end) ex/s, \($c | length) cpu samples"' <<<"$page"
    echo "$page" >"$WORK/metrics-$name.json"
done

log "checks"
check() { if eval "$2"; then echo "  ok    $1"; else echo "  FAIL  $1"; FAILED=1; fi; }
FAILED=0
STATE="$(jq -r .state <<<"$RUN")"
ACC="$(jq -r '.last_eval.neighbor_accuracy // 0' <<<"$RUN")"
FIRST_ACC="$(jq -r '.[0].eval.neighbor_accuracy // 0' <<<"$ROUNDS_JSON")"
SIZES="$(jq -c '[.[] | [.members[] | select(.outcome == "done")] | length]' <<<"$ROUNDS_JSON")"
check "run completed (state: $STATE)" '[ "$STATE" = completed ]'
check "all $ROUNDS rounds recorded" '[ "$(jq length <<<"$ROUNDS_JSON")" -eq "$ROUNDS" ]'
check "both nodes contributed results" \
    '[ "$(jq "[.[].members[] | select(.outcome == \"done\") | .node_id] | unique | length" <<<"$ROUNDS_JSON")" -eq 2 ]'
for name in agent-1 agent-2; do
    check "per-node metrics for $name" '[ "$(jq "[.points[] | select(.name == \"train/loss\")] | length" "$WORK/metrics-$name.json")" -gt 0 ]'
done
check "rounds show the membership change (done members per round: $SIZES)" \
    'jq -e ".[0] == 2 and any(.[]; . == 1) and .[-1] == 2" <<<"$SIZES" >/dev/null'
check "global batch kept in every round" \
    '[ "$(jq --argjson gb "$(jq .recipe.global_batch <<<"$RUN")" "[.[] | ([.members[].batch] | add) == \$gb] | all" <<<"$ROUNDS_JSON")" = true ]'
check "neighbor accuracy $FIRST_ACC → $ACC, far above chance (~0.1)" \
    'python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) >= 0.5 else 1)" "$ACC"'
curl -fsS -H "Authorization: Bearer $TOKEN" -o "$WORK/export.zip" "$BASE/v1/runs/$RID/export"
cat >"$WORK/check_zip.py" <<'PY'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
assert z.testzip() is None
names = set(z.namelist())
need = {"model.safetensors", "vocab.json", "architecture.json", "recipe.json", "embeddings.tsv", "metadata.tsv"}
assert need <= names, names
rows = z.read("embeddings.tsv").decode().splitlines()
meta = z.read("metadata.tsv").decode().splitlines()
assert len(meta) == len(rows) + 1 and meta[0] == "word\tgroup", (len(rows), len(meta))
dim = len(rows[0].split("\t"))
weights = z.getinfo("model.safetensors").file_size
print(f"        {len(rows)} word vectors of dim {dim}, {weights} B of weights, files: {sorted(names)}")
PY
check "export zip is valid" 'python3 -I "$WORK/check_zip.py" "$WORK/export.zip"'

# v2 reads: pages, preview, series, activity, engines.
PAGE1="$(api GET "/v1/runs/$RID/rounds?limit=5")"
PAGE2="$(api GET "/v1/runs/$RID/rounds?limit=5&cursor=$(jq -r .next_cursor <<<"$PAGE1")")"
check "rounds page newest first with a cursor ($(jq -c '[.items[].round]' <<<"$PAGE1") then $(jq -c '[.items[].round]' <<<"$PAGE2"), total $(jq .total <<<"$PAGE1"))" \
    'jq -e --argjson r "$ROUNDS" ".total == \$r and .items[0].round == \$r" <<<"$PAGE1" >/dev/null &&
     [ "$(jq ".items[0].round" <<<"$PAGE2")" -eq $((ROUNDS - 5)) ]'
PREVIEW1="$(api GET "/v1/datasets/$DSID/versions/$VID/preview?limit=7")"
PREVIEW2="$(api GET "/v1/datasets/$DSID/versions/$VID/preview?limit=7&cursor=$(jq -r .next_cursor <<<"$PREVIEW1")")"
check "dataset preview pages by record ($(jq .total <<<"$PREVIEW1") records)" \
    'jq -e ".records | length == 7 and .[0].index == 0" <<<"$PREVIEW1" >/dev/null &&
     jq -e ".records[0].index == 7" <<<"$PREVIEW2" >/dev/null'
HOLDOUT="$(api GET "/v1/datasets/$DSID/versions/$VID/preview?split=holdout&limit=50")"
check "preview of the held-out split only" 'jq -e "(.records | length) > 0 and all(.records[]; .holdout)" <<<"$HOLDOUT" >/dev/null'
SERIES="$(api GET "/v1/runs/$RID/series?names=train/loss&node=all&max_points=50")"
check "series bounded per node ($(jq -c '[.series[] | {points: (.points | length), total: .total_points}]' <<<"$SERIES"))" \
    'jq -e "(.series | length) == 2 and all(.series[]; (.points | length) <= 50 and .total_points > 50 and .downsampled)" <<<"$SERIES" >/dev/null'
EVALS="$(api GET "/v1/runs/$RID/series?names=eval/neighbor_accuracy&node=run")"
check "run-wide eval series ($(jq '.series[0].points | length' <<<"$EVALS") points)" \
    '[ "$(jq ".series[0].points | length" <<<"$EVALS")" -eq "$ROUNDS" ]'
FEED="$(api GET "/v1/activity?run=$RID&limit=500")"
echo "  activity: $(jq -c '[.items[].kind] | group_by(.) | map({(.[0]): length}) | add' <<<"$FEED")"
check "activity of the run (created, joined, left, rounds, completed)" \
    'jq -e --argjson r "$ROUNDS" "[.items[].kind] as \$k | (\$k | index(\"run_created\")) and (\$k | index(\"member_left\")) and
       ([\$k[] | select(. == \"member_joined\")] | length) >= 3 and ([\$k[] | select(. == \"round_completed\")] | length) == \$r and
       any(.items[]; .kind == \"run_state\" and .data.state == \"completed\")" <<<"$FEED" >/dev/null'
check "nodes list engines and filter by them" \
    '[ "$(api GET "/v1/nodes?engine=native&label=e2e" | jq ".items | length")" -eq 2 ] &&
     jq -e "all(.[]; .engines[0].kind == \"native\")" <<<"$NODES" >/dev/null'
check "members trained with the native engine" \
    'jq -e "all(.[].members[]; .engine == \"native\")" <<<"$ROUNDS_JSON" >/dev/null'
INFER="$(api POST "/v1/runs/$RID/infer" '{"op":"neighbors","query":"cat","k":5}' || true)"
[ -n "$INFER" ] && echo "  nearest to \"cat\": $(jq -r '[.items[] | "\(.item) (\(.score * 100 | round / 100))"] | join(", ")' <<<"$INFER")"
[ "$FAILED" -eq 0 ] || fail "some checks failed"
