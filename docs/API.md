# CavStudio control API — v2

The control plane serves one HTTP API on `0.0.0.0:7700` (`--listen`). Bodies
are JSON; every type named here is defined in
[`rust/crates/cav-studio-proto/src/lib.rs`](../rust/crates/cav-studio-proto/src/lib.rs),
which is the source of truth (serde, `snake_case`, tagged enums as documented
there). Times are Unix milliseconds.

## Authentication

- **App / admin**: `Authorization: Bearer <admin token>`. The control writes a
  random token to `<data-dir>/admin.token` (mode 0600) on first start and
  prints its path. The desktop app starts the control with its own data dir
  and reads the file.
- **Agent**: `Authorization: Bearer <node token>`, obtained once by
  `POST /v1/agent/enroll` with an enrollment code. Only a hash is stored.
- `GET /v1/status` needs no token.

## Errors

Status 4xx/5xx with `ApiError { code, message }`. Codes: `unauthorized` (401),
`forbidden` (403, e.g. revoked node), `not_found` (404), `invalid` (400),
`conflict` (409: lease lost, round closed, code used up, state transition not
allowed), `gone` (410: enrollment code expired), `internal` (500).

## Lists: pages, search and filters

No list is ever answered whole: a control may hold billions of metric points,
millions of records and thousands of nodes or runs. Every list endpoint
answers `Page<T> { items, next_cursor, total }` and takes:

- `limit` — default 50, at most 500;
- `cursor` — the previous page's `next_cursor` (opaque; keyset pagination, so
  a page costs the same at any depth and rows inserted meanwhile do not shift
  the pages already read);
- `q` — case-insensitive search over the list's text fields (names, labels,
  ids, hostnames, descriptions…);
- `sort` — where listed below; a leading `-` reverses it;
- its own filters below; a filter that takes several values takes them
  comma-separated (`state=online,busy`).

`total` is the number of rows matching the filters when the control can
count them cheaply (it keeps counters or the table is small), else `null`;
the app then shows "1–50 of many". Search is a substring match for small
tables and may be a prefix or token match where a table is large. Charts never
read raw metric points: they read `/series`, which bounds the points per
series whatever the run's length.

## Language

`Accept-Language: es` (or `en`, the default) selects the language of
`Template.title`/`description` and of `Analysis.errors`/`warnings`. A run
created from a template (`architecture: {type: template}`) names its
architecture with the template's title in the language of that request, as the
catalog showed it; saved and inline architectures keep their own names.
`ApiError.message` stays in English; the app shows its own text by `code`.

## Admin endpoints

| Method and path | Body | Answer |
|---|---|---|
| `GET /v1/status` | — | `Status` |
| `POST /v1/enroll-codes` | `CreateEnrollCode` | `EnrollCodeCreated` |
| `GET /v1/enroll-codes?state=active,used,expired` | — | `Page<EnrollCode>` newest first |
| `DELETE /v1/enroll-codes/{prefix}` | — | 204 (prefix = first 4 characters) |
| `GET /v1/nodes?q=&state=&label=&engine=native,pytorch&accelerator=true&container=true&sort=name\|last_seen\|gflops\|enrolled` | — | `Page<Node>` (default `sort=name`) |
| `GET /v1/nodes/{id}` | — | `Node` |
| `PATCH /v1/nodes/{id}` | `UpdateNode` | `Node` (`drain`: the node finishes its current unit, takes no more and is skipped at round starts until undrained) |
| `DELETE /v1/nodes/{id}` | — | 204; revokes the token, removes it from runs at the next boundary (its current unit is dropped). On a node already revoked: forgets it (`node_removed`) |
| `GET /v1/nodes/{id}/system?since=` | — | `[SystemSample]` (last 10 min, at most 600) |
| `GET /v1/labels?q=` | — | `Page<String>`: labels in use on nodes and codes |
| `GET /v1/templates?q=&family=llm,moe,…&task=&trainable=true&sort=params\|title` | — | `Page<Template>` (default: catalog order) |
| `GET /v1/templates/{id}` | — | `Template` |
| `GET /v1/architectures?q=&task=&source=template,user,import,fork&sort=-created\|name\|params` | — | `Page<Architecture>` (default `-created`) |
| `POST /v1/architectures` | `CreateArchitecture` | `Architecture` (400 if invalid) |
| `GET /v1/architectures/{id}` | — | `Architecture` |
| `DELETE /v1/architectures/{id}` | — | 204 |
| `POST /v1/architectures/analyze` | `AnalyzeRequest` | `Analysis` (always 200; `valid=false` lists errors) |
| `GET /v1/bases?q=&task=&sort=-created\|name\|params` | — | `Page<PretrainedBase>` (default `-created`) |
| `POST /v1/bases` | `CreateBase` | `PretrainedBase`: a model folder of the control's machine, read and converted (seconds; 400 says what is not supported) |
| `GET /v1/bases/{id}` | — | `PretrainedBase` |
| `DELETE /v1/bases/{id}` | — | 204; runs that started from it are not affected |
| `GET /v1/datasets?q=&kind=text,pairs,labeled&sort=-created\|name` | — | `Page<Dataset>` |
| `POST /v1/datasets` | `CreateDataset` | `Dataset` (with its `v1`). Bodies up to 1 GiB; for bigger data use a `path` source on a local control |
| `GET /v1/datasets/{id}` | — | `Dataset` |
| `DELETE /v1/datasets/{id}` | — | 204 (409 if a run uses it) |
| `GET /v1/datasets/{id}/versions?q=&sort=-created` | — | `Page<DatasetVersion>` |
| `GET /v1/datasets/{id}/versions/{vid}` | — | `DatasetVersion` |
| `POST /v1/datasets/{id}/versions` | `CreateVersion` | `DatasetVersion` (same content → same id, not duplicated) |
| `GET /v1/datasets/{id}/versions/{vid}/preview?split=all\|train\|holdout&q=&cursor=&limit=20` | — | `DatasetPreview` (a page of records; `q` searches their text) |
| `GET /v1/runs?q=&state=&task=&dataset=<id>&node=<id>&architecture=<id>&sort=-created\|name\|-updated` | — | `Page<Run>` (default `-created`) |
| `POST /v1/runs` | `CreateRun` | `Run` (state `queued`) |
| `GET /v1/runs/{id}` | — | `Run` |
| `DELETE /v1/runs/{id}` | — | 204 (only when not running) |
| `POST /v1/runs/{id}/pause` · `/resume` · `/stop` | — | `Run` |
| `PUT /v1/runs/{id}/members` | `MembershipChange` | `Run` (changes are `pending` until the next round boundary) |
| `GET /v1/runs/{id}/rounds?sort=-round\|round&node=<id>&outcome=done,dropped,failed,timeout` | — | `Page<RoundRecord>` (default newest first) |
| `GET /v1/runs/{id}/rounds/{round}` | — | `RoundRecord` |
| `GET /v1/runs/{id}/series?names=a,b&node=all\|run\|<id>&max_points=600&from_step=&to_step=` | — | `SeriesSet`: one `Series` per (name, node); `node=all` gives one series per node that has points, `run` the run-wide ones. At most `max_points` (≤ 5 000) per series: longer ranges are bucketed by step (mean, min, max) |
| `GET /v1/runs/{id}/metrics?since=0&names=a,b&node=&limit=10000` | — | `MetricsPage` raw points with `seq > since` (export and tools; at most 10 000 per page) |
| `GET /v1/runs/{id}/checkpoints?sort=-round\|round\|-score` | — | `Page<Checkpoint>` |
| `POST /v1/runs/{id}/promote` | `Promote` | `Run` |
| `POST /v1/runs/{id}/infer` | `InferRequest` | `InferResponse` |
| `GET /v1/runs/{id}/export?round=` | — | `application/zip`: `model.safetensors`, `vocab.json`, `architecture.json`, `recipe.json`, `embeddings.tsv` + `metadata.tsv` (SGNS), `tokenizer.json` (runs from a pretrained base) |
| `GET /v1/activity?run=<id>&node=<id>&kind=a,b` | — | `Page<ActivityItem>` newest first |
| `GET /v1/events` | — | `text/event-stream` of `Event` (`event: <type>`, `data: <json>`), keep-alive comment every 15 s |

A fork is `POST /v1/runs` with `parent: {run_id, round}`: the new run starts
from that checkpoint, keeps the parent's vocabulary and architecture (the
architecture in the body must have the same shapes, else 400), and may change
the dataset version and the recipe.

With `parent.reset_head: true` the new run keeps the parent's *body* and
starts its output layers anew: for a dataset with other labels, or for another
task with `architecture: {type: "parent", task}` (`classifier` or
`embedding_contrastive`). Without it, other labels or another task are 400.

## Pretrained bases

A run can start from a model trained elsewhere instead of random weights:

1. Put the model's folder (Hugging Face format: `config.json`,
   `tokenizer.json` and `model.safetensors`, its shards, or
   `pytorch_model.bin`) on the control's machine. The control downloads
   nothing; `hf download <repo> --local-dir <folder>` does. The model's
   license applies to what is trained from it.
2. `POST /v1/bases` with `{"name": "mmBERT", "source": {"type": "path",
   "path": "/models/mmbert"}}` (an absolute path).
3. `POST /v1/runs` with `architecture: {type: "pretrained", id, task,
   max_len}`. `task` defaults to the first of the base's `specs`; `max_len`
   (tokens read per text) to 512, or the model's limit when lower.

Supported `model_type`s: `modernbert`, `bert`, `roberta`, `xlm-roberta`,
`camembert` (encoders: `classifier`, `embedding_contrastive`), `llama`,
`mistral`, `qwen2`, `qwen3` (`causal_lm`). The run uses the base's tokenizer:
the control sets `Recipe.tokenizer.kind` to `pretrained` and ignores
`Recipe.vocab`. A base and a `parent` exclude each other. `Run.base` names the
base a run started from.

A pretrained model needs a far smaller learning rate than a new one: start
from `inner_lr` 2e-5 to 5e-5, `weight_decay` 0.01, `outer` `{lr: 1, momentum:
0, nesterov: false}` with one member, and a `round_timeout_secs` that leaves
time for a large model. The defaults of the task are for new models and would
erase what the base knows.

## Agent endpoints

| Method and path | Body | Answer |
|---|---|---|
| `POST /v1/agent/enroll` (no token) | `EnrollRequest` | `EnrollResponse` (401 bad code, 410 expired, 409 used up) |
| `POST /v1/agent/heartbeat` | `Heartbeat` | `HeartbeatResponse` |
| `POST /v1/agent/calibration` | `Calibration` | 204 |
| `POST /v1/agent/engines` | `AgentEngines` | 204 (engines changed, e.g. PyTorch installed) |
| `GET /v1/agent/calibration/blob?bytes=` | — | random bytes (≤ 16 MiB) for the download test |
| `POST /v1/agent/claim` | `{}` | `WorkUnit`, or 204 when there is none (a unit already claimed by the node is answered again, with a fresh lease) |
| `POST /v1/agent/leave` | — | 204; the node revokes itself (`cav-studio-agent leave`) |
| `GET /v1/agent/datasets/{vid}` | — | the version's records as JSONL, each line `{"r": <record>, "h": <bool holdout>}`; `ETag` = vid |
| `GET /v1/agent/runs/{run}/vocab` | — | vocabulary JSON (engine format); `ETag` = vocab id |
| `GET /v1/agent/runs/{run}/weights/{round}` | — | safetensors of the global weights *before* `round` (checkpoint `round − 1`) |
| `POST /v1/agent/work/{id}/metrics` | `WorkMetrics` | `WorkLeaseResponse` (also renews the lease) |
| `POST /v1/agent/work/{id}/lease` | `{}` | `WorkLeaseResponse` |
| `PUT /v1/agent/work/{id}/result` | safetensors body, header `X-Cav-Result: <WorkResultMeta JSON>` | 204, or 409 when the round closed / lease lost / member removed |
| `POST /v1/agent/work/{id}/fail` | `WorkFailure` | 204 |

Agents poll `claim` every 2 s when idle (every 200 ms for 10 s after
finishing a unit, when the next round usually starts) and send a heartbeat every
`heartbeat_secs` (default 5). A lease is `lease_secs` (default 30) and is
renewed by every metrics post or lease call. A unit not claimed within
`lease_secs` of its round's start times out like a lost lease. Every
authenticated agent call counts as a sign of life. `EnrollRequest.labels`
(the agent's `--labels`) are added to the code's labels.

## Rounds and metrics

Rounds are numbered from 1 (`Run.round` = rounds completed); checkpoint 0
is the initial weights (for a fork, the parent's checkpoint). A work unit's
`global_step_base` is `(round − 1) × inner_steps`. Besides the series listed
in `MetricPoint`, the control records `round/outer_update_norm` and
`round/max_drift` per round.
A run fails after 3 retried rounds in a row in which every member failed;
`Run.error` then holds the last member's error.

`Recipe.aggregation` says how a round's results are checked and joined
([ARCHITECTURE.md](ARCHITECTURE.md) § Training). Every field has a default,
and a recipe without the block trains as before:

| Field | Default | |
|---|---|---|
| `weighting` | `examples` | or `uniform` |
| `max_weight` | none | the most one member may weigh, in (0, 1] |
| `rule` | `{"kind":"mean"}` | or `{"kind":"median"}`, `{"kind":"trimmed_mean","trim":1}` |
| `quorum` | 1 | accepted results a round needs to change the model |
| `max_distance_ratio` | 0 (off) | leave out a result further from the round's start than this many times the median distance |

`RoundMember.weight`, `drift` and `rejected` (`shape`, `not_finite`,
`too_far`) say what the round did with each result; a rejected member keeps
`outcome = done`. A round starts with at least as many members as its
aggregation can publish from: `min_nodes`, the `quorum`, and for a trimmed
mean `2·trim + 1`; with fewer free the run waits. A round whose accepted
results fall short all the same is not recorded as a round: it is a
`round_short` line of the activity feed, it is run again, and after 3 in a
row the run fails with the count in `Run.error`.

## Engines

Each member trains a work unit with one engine (`WorkUnit.engine`, `device`),
chosen by the control at the round start from `Recipe.engine` and the node's
`engines`:

- `native`: the Rust engine on CPU;
- `pytorch`: only nodes that report a `pytorch` engine are eligible; a selected
  node without it is skipped at round starts (`Run.error` explains it when no
  member is left);
- `auto`: `pytorch` on its first non-CPU device (CUDA, ROCm, MPS, XPU) when the
  node has one, else `native`.

A spec that only one engine can train (`Analysis.trainable_with`) narrows the
choice the same way. Engines share tensor names and math
([ARCHITECTURE.md](ARCHITECTURE.md) § Tensor names and math), so members on
different engines average into one model. `RoundMember.engine`/`device` say
what each member used. Evaluation and inference run on the control with the
native engine.

An agent trains its PyTorch units in one long-lived worker process
(`python -m cav_studio_torch serve`), started on its first PyTorch unit and
reused for the next, so PyTorch's start-up is paid once, not per unit
([ARCHITECTURE.md](ARCHITECTURE.md) § PyTorch worker).

A member's speed is over the time of its steps. `WorkResultMeta.train_ms`
(optional, from agents that measure it) is how long the unit's steps took
without what came before them (inputs, starting the engine, the first step's
device warm-up): the pace from the second step on × the steps.
`duration_ms` is still the whole unit. `RoundMember.examples_per_sec` and
`tokens_per_sec`, and the speeds `balance: by_speed` splits the batch by,
divide by `train_ms` when it is there and by `duration_ms` otherwise;
`RoundMember.train_ms` repeats what the agent sent.

## Language models

`causal_lm` runs build a tokenizer at run start from `Recipe.tokenizer`
(byte-level BPE by default) over the training split; it is the run's
"vocabulary" (`vocab_id`, `/v1/agent/runs/{run}/vocab`). An example is a
window of `Recipe.lm.seq_len` tokens; `global_batch` counts windows. Metrics
add `train/tokens_per_sec` per member and `eval/perplexity` per round; the
best round is the one with the lowest held-out loss. `InferOp::generate`
continues a prompt, `InferOp::perplexity` scores a text.

## How the control serves this contract

Details the contract leaves open, as the control implements them.

**Pages.** `limit` above 500 is lowered to 500; a `limit` that is not a number
is 400. A cursor encodes the last row's sort key and id and belongs to its
`sort`: sent with another sort (or altered) it is 400. A filter or `q` that no
index serves in the list's order is checked on the rows as they are read, at
most 20 000 rows per request: such a page may hold fewer than `limit` items,
even none, and still have a `next_cursor`. Read until `next_cursor` is
`null`, not until a short page. `total`: exact for nodes, labels, templates,
enrollment codes, checkpoints and a dataset's versions; for datasets,
architectures and runs only without filters or `q`; for rounds without
`node`/`outcome`; never for the activity feed.

**Search (`q`).** Case-insensitive substring over: nodes (name, id, host
name, labels, OS, architecture), datasets (name, id), architectures (name, id,
source), runs (name, id, hypothesis, error), templates (id, title,
description, tags), versions (label, id), activity (kind, run and node names
and ids), enrollment codes (prefix, labels, nodes enrolled), labels.

**Defaults.** `GET /v1/enroll-codes` without `state` lists the active codes
and those created or used in the last 24 h; revoked codes are never listed.
`/v1/templates` also takes `sort=catalog` (the default). Checkpoints default
to `-round`; `sort=-score` puts the best first: lowest held-out loss for
language models, else highest neighbor accuracy, else highest accuracy, else
lowest held-out loss; checkpoints without an evaluation come last.

**Dataset preview.** `limit` defaults to 20, at most 500. The cursor is a
record position: a page costs one seek whatever its depth (each version has an
offset index, `datasets/<vid>.idx`, written at creation and built on first use
for versions made by older controls). A request reads at most 20 000 records
or 64 MiB; with `q` it may answer a short page with a `next_cursor`. `total`
is the size of the asked split without `q`, else `null`.

**Series.** Without `node`, every series of the run (run-wide and per node),
at most 200 per request. A range that fits in `max_points` is answered raw
(`min` = `max` = `value`); a longer one is cut into buckets of equal step
width (a multiple of 64 steps), each point carrying the bucket's mean, min and
max at its last step. The control keeps 64-, 4 096- and 262 144-step rollups
of every series as points arrive, so a request reads about `64 × max_points`
rows whatever the run's length. `last_seq` is the newest `seq` in the series.

**Activity.** `data` by kind: `node_enrolled` {code, engines}; `node_state`
{state, from} (online, offline, draining); `node_revoked` {}; `run_created`
{task, dataset_version, parent, params}; `run_state` {state, from, round,
error}; `round_completed` {round, duration_ms, train_loss, holdout_loss,
members, done}; `round_short` {round, usable, quorum, attempt, retrying,
reason}; `member_joined` / `member_left` {round}; `promoted` {round};
`dataset_created` {dataset_id, dataset_name, kind, version_id, records};
`version_created` {dataset_id, dataset_name, version_id, label, parent,
records}. Each line is also sent as the event `activity`.

`Recipe.selection` says what the best round (`Run.best`) is chosen by, and
what a classifier is measured for. Accuracy says little when one label is
rare: 9 of 10 right can mean that none of the rare ones was found.

| Field | Default | |
|---|---|---|
| `best_by` | `auto` | neighbor accuracy, else accuracy, else the held-out loss (only the loss for a language model); or `loss`, `accuracy`, `f1`, `top_k`, the last three for classifiers |
| `positive` | none | classifiers: the label that is looked for |
| `top_k` | 5 | how many records of a list are taken in `EvalReport.top_k` |

`EvalReport.f1` is the F1 of `positive`, or the mean F1 of the labels without
one. `EvalReport.top_k` needs `positive` and records with a `query` or a
`group`: the held-out records of each list are ranked by the probability of
that label, and it is the share of the lists with a positive that have all of
them among the first `top_k` (ties count against). They are the series
`eval/f1` and `eval/top_k`. A pretrained classifier is evaluated on a sample
of a large split; with `positive` the sample takes whole lists. 400 when the
training split does not have the label, or `best_by` is `top_k` and no
held-out record with it belongs to a list.

**Engines.** A node whose agent lists no engine (older agents) has `native`
on its CPU. While selected members cannot train a run (no PyTorch, or the
spec needs an engine they lack), `Run.error` reads `waiting for members that
can train this run: <reasons>` and is cleared once they can. With
`balance: by_speed` the control keeps each member's examples/s per engine
(averaged over rounds); a member not measured yet is estimated from its
device's TFLOPS (else the calibration) scaled by the measured members'
median speed per FLOP, so the first round already gives a GPU most of the
batch. Every member keeps at least one example.

**Language models.** A `causal_lm` recipe without `lm` gets
`defaults::lm_recipe().lm`. Refused with 400: `lm.seq_len` below 2 or above
the spec's `Tokens.max_len` or positional embedding length, a `byte_bpe`
vocabulary outside 258–1 048 576, a negative `grad_clip`, data other than
`text` or `pairs`. `train/tokens_per_sec` is the member's tokens over its
time when the agent counts them, else examples/s × `seq_len`;
`eval/perplexity` is the engine's, else `exp(holdout_loss)`.

**Held-out split.** A `.jsonl` record can say what it belongs to, besides the
fields of its kind: `group` (a document, a customer; a string or a number)
and `query` (the question whose records are ranked against each other).
Records with the same `group`, or the same `query` when they have no group,
stay on the same side of the split, the first one and every `holdout`
operation: the share held out can fall a little short of the fraction. A
source can also choose the split itself with `"split": "holdout"` (`test`,
`dev` and `validation` mean the same) and `"split": "train"`; as soon as one
record is marked as held out nothing is drawn, and the unmarked ones train.
400 when a group has records in both splits. `split` is not kept in the
record; a `holdout` operation draws again over the marks. Until this existed
the three fields were ignored: a version that is already stored keeps its split.

**Datasets.** Only `POST /v1/datasets` takes bodies up to 1 GiB; other admin
bodies stop at 16 MiB (413, code `invalid`). A `path` source reads `.txt`, `.md` and `.jsonl` files
(recursively for a directory, sorted by path, hidden entries skipped,
symlinked directories not followed), UTF-8 only, at most
`--max-path-bytes` in all (env `CAV_STUDIO_MAX_PATH_BYTES`, default 4 GiB).

**Upgrades.** A data dir of the v1 control is migrated in place at start, in
one transaction (`PRAGMA user_version` 2): new columns and tables are filled
from the stored JSON (run members, round outcomes, checkpoint scores, metric
series and rollups, dataset version counts, architecture parameter counts).
Finished runs are read from the store, not kept in memory.

