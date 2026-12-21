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
`Template.title`/`description` and of `Analysis.errors`/`warnings`.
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
| `GET /v1/runs/{id}/export?round=` | — | `application/zip`: `model.safetensors`, `vocab.json`, `architecture.json`, `recipe.json`, `embeddings.tsv` + `metadata.tsv` (SGNS) |
| `GET /v1/activity?run=<id>&node=<id>&kind=a,b` | — | `Page<ActivityItem>` newest first |
| `GET /v1/events` | — | `text/event-stream` of `Event` (`event: <type>`, `data: <json>`), keep-alive comment every 15 s |

A fork is `POST /v1/runs` with `parent: {run_id, round}`: the new run starts
from that checkpoint, keeps the parent's vocabulary and architecture (the
architecture in the body must have the same shapes, else 400), and may change
the dataset version and the recipe.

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
in `MetricPoint`, the control records `round/outer_update_norm` per round.
A run fails after 3 retried rounds in a row in which every member failed;
`Run.error` then holds the last member's error.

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

## Language models

`causal_lm` runs build a tokenizer at run start from `Recipe.tokenizer`
(byte-level BPE by default) over the training split; it is the run's
"vocabulary" (`vocab_id`, `/v1/agent/runs/{run}/vocab`). An example is a
window of `Recipe.lm.seq_len` tokens; `global_batch` counts windows. Metrics
add `train/tokens_per_sec` per member and `eval/perplexity` per round; the
best round is the one with the lowest held-out loss. `InferOp::generate`
continues a prompt, `InferOp::perplexity` scores a text.
