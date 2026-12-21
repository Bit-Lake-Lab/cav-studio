# CavStudio architecture

CavStudio trains models on one PC, a home lab or a company's machines. It is
three programs and one contract:

```text
 ┌──────────────── desktop (Mac / Windows / Linux) ────────────────┐
 │ CavStudio app (Compose Multiplatform, Kotlin)                   │
 │   panels, editor, charts, playground                            │
 │        │ HTTP + SSE (admin token)                               │
 │        ▼                                                        │
 │ cav-studio-control (Rust)  ◄── started by the app, or remote    │
 │   SQLite + files in its data dir                                │
 └────────▲───────────────────────────▲────────────────────────────┘
          │ HTTP (node token)         │
 ┌────────┴─────────┐       ┌─────────┴────────┐
 │ cav-studio-agent │  …    │ cav-studio-agent │   one per machine / container
 │  engine (candle) │       │  engine (candle) │
 └──────────────────┘       └──────────────────┘
```

- **Contract**: `rust/crates/cav-studio-proto` (types) + `docs/API.md` (routes).
- **Engine** (`cav-studio-engine`, library): data, vocabulary, models,
  training steps, evaluation, inference, analysis. Used by the control
  (evaluation, inference, outer step, vocabulary) and by the agent (inner steps).
- **Control** (`cav-studio-control`, binary): the API, the store, the
  scheduler and the DiLoCo coordinator.
- **Agent** (`cav-studio-agent`, binary): joins with a code, measures itself,
  heartbeats, claims work units, trains, uploads.
- **App** (`app/`, Gradle): the UI. It holds no training logic.

## Training: elastic DiLoCo rounds

Every run, on one node or many, is a sequence of **rounds** (Douillard et al.,
*DiLoCo*, 2023). The control holds the global weights θ and the outer
optimizer state.

1. **Round start.** Pending membership changes are applied (joins and leaves
   take effect only here). If fewer than `min_nodes` members are online the
   run waits. Each member gets a work unit: shard `i` of `n`, batch =
   its share of `global_batch` (equal, or proportional to the examples/s it
   measured in the previous round with `balance = by_speed`, never below 1),
   `steps = inner_steps`, the round's inner LR (schedule over rounds, warmup
   first), and a seed derived from `(recipe.seed, round, shard.index)`.
2. **Inner steps (agent).** The agent loads θ, keeps its own AdamW state for
   the run between rounds (a node that joins late starts with a fresh one),
   samples its batches deterministically from its shard of the training split
   (never the held-out split), takes `steps` steps, posts step metrics as it
   goes (every step, batched at most every 500 ms) and uploads θᵢ.
3. **Round close.** When every member has uploaded, or `round_timeout_secs`
   passed and at least one has: pseudo-gradient Δ = Σ wᵢ (θ − θᵢ) with
   wᵢ = examplesᵢ / Σ examples; outer step with Nesterov momentum:
   `m = μ·m + Δ; θ ← θ − lr_out · (Δ + μ·m)` (or `m` without Nesterov). A
   member that failed, timed out, or was removed mid-round is recorded with
   its outcome and its result is not used. A round with no result is retried.
4. **Evaluation** every `eval_every_rounds` by the control on the held-out
   split, then a checkpoint `rounds/<r>.safetensors` (θ after round r) plus
   the outer state, so a control restart resumes the run at the last round.

With one member and `outer.lr = 1, momentum = 0` this is plain training.
Membership changes never change `global_batch`, so a run's tokens per round
stay constant whatever the fleet does; what changes is how it is split.

Work units are leased (default 30 s, renewed by metrics posts). A node that
stops heartbeating for 3 periods is `offline`: its lease is broken, the round
closes without it, and it is kept as a member (it rejoins the next round if it
comes back). Removing a node from a run, draining it or revoking it makes it
leave at the next boundary; the current round's lease answers
`keep_going=false`.

## Engine

Built on `candle-core` / `candle-nn` (CPU; the Metal/CUDA features can be
added later). Public API (the control and the agent use only this):

```rust
pub mod data {
    pub struct Record { pub value: serde_json::Value, pub holdout: bool }
    pub struct DatasetContent { pub kind: DatasetKind, pub records: Vec<Record>,
                                pub categories: BTreeMap<String, String> }
    /// Text of a record for tokenization (text / a+b / text).
    pub fn tokenize(text: &str) -> Vec<String>;            // lowercase words
    pub fn from_source(kind, &DatasetSource, holdout_fraction, seed) -> Result<DatasetContent>;
    pub fn apply(&DatasetContent, &[DatasetOp]) -> Result<DatasetContent>;
    pub fn stats(&DatasetContent) -> DatasetStats;
    pub fn version_id(&DatasetContent) -> VersionId;        // "v_" + 16 hex BLAKE3 of canonical JSONL
    pub fn to_jsonl(&DatasetContent) -> Vec<u8>;            // agent wire format, see API.md
    pub fn from_jsonl(kind, &[u8]) -> Result<DatasetContent>;
    pub mod synth { pub fn semantic_toy(kind, records: u32, seed: u64) -> DatasetContent; }
}
pub mod vocab {
    pub struct Vocab { pub tokens: Vec<String>, pub counts: Vec<u64>, pub labels: Vec<String> }
    // index 0 = "<unk>"; `labels` filled for classifiers
    impl Vocab { pub fn build(&DatasetContent, &VocabParams) -> Vocab;
                 pub fn to_json(&self) -> Vec<u8>; pub fn from_json(&[u8]) -> Result<Vocab>;
                 pub fn id(&self) -> String; /* BLAKE3 hex of to_json */ }
}
pub mod model {
    /// Named f32 tensors, serialized as safetensors.
    pub struct Weights { /* name -> (shape, Vec<f32>) */ }
    impl Weights { pub fn to_safetensors(&self) -> Vec<u8>; pub fn from_safetensors(&[u8]) -> Result<Weights>; }
    pub fn init(&ArchitectureSpec, &Vocab, num_labels: Option<u32>, seed: u64) -> Result<Weights>;
}
pub mod train {
    pub struct InnerJob<'a> { pub spec: &'a ArchitectureSpec, pub recipe: &'a Recipe,
        pub vocab: &'a Vocab, pub data: &'a DatasetContent, pub shard: Shard,
        pub steps: u32, pub batch: u32, pub lr: f64, pub seed: u64 }
    pub struct InnerState { /* AdamW moments + step count, opaque */ }
    pub struct InnerOutcome { pub weights: Weights, pub examples: u64, pub steps: u32,
        pub final_loss: f64, pub state: InnerState }
    /// Runs the inner steps. `on_step` gets each step's point; returning
    /// `false` aborts (Err(Aborted)).
    pub fn run_inner(job: &InnerJob, global: &Weights, state: Option<InnerState>,
                     on_step: &mut dyn FnMut(StepPoint) -> bool) -> Result<InnerOutcome>;
}
pub mod outer {
    pub struct OuterState { /* momentum per tensor */ }
    /// Returns the new global weights and the norm of the averaged pseudo-gradient.
    pub fn step(global: &Weights, results: &[(Weights, f64 /* weight */)],
                opt: &OuterOptimizer, state: &mut OuterState) -> Result<(Weights, f64)>;
}
pub mod eval { pub fn evaluate(spec, recipe, &Vocab, &DatasetContent, &Weights, round: u32) -> Result<EvalReport>; }
pub mod infer { pub fn infer(spec, &Vocab, &DatasetContent, &Weights, &InferOp, round: u32) -> Result<InferResponse>; }
pub mod analyze { pub fn analyze(&AnalyzeRequest) -> Analysis; }
pub mod templates { pub fn all() -> Vec<Template>; }      // word2vec, sentence-encoder, bow-classifier
pub mod calib { pub fn cpu_gflops(budget: Duration) -> f64; }
pub mod schedule { pub fn inner_lr(recipe: &Recipe, round: u32) -> f64; }
```

Determinism: same inputs (weights, state, job) → same outputs, bit for bit,
on the same machine and thread count. Losses: SGNS = −log σ(e·c⁺) − Σ log σ(−e·c⁻)
with negatives from the unigram distribution to the ¾ power; contrastive =
in-batch InfoNCE (symmetric) with temperature; classifier = cross-entropy.

The `semantic_toy` generator writes sentences from fixed templates over
word groups (animals, fruits, colors, countries, vehicles, tools, emotions,
numbers…), so an SGNS model that learns puts each group together; its
`neighbor_accuracy` is the share of each grouped word's 5 nearest neighbors
in the same group (chance ≈ 1/groups).

## Control

`axum` + `tokio`, store in `rusqlite` (bundled) at `<data-dir>/control.db`,
blobs under `<data-dir>/`: `datasets/<vid>.jsonl`, `runs/<id>/vocab.json`,
`runs/<id>/rounds/<r>.safetensors`, `runs/<id>/outer.safetensors`. Keeps every
checkpoint up to 50 per run, then every 5th plus the best and the champion.
Events go to every SSE subscriber through a `tokio::sync::broadcast`.
`--data-dir` (default: the OS data dir + `CavStudio/control`), `--listen`
(default `0.0.0.0:7700`), `--advertise <url>` (repeatable; default = LAN IPv4
addresses). Logs with `tracing`.

## Agent

```text
cav-studio-agent join --server URL --code XXXX-XXXX [--name N] [--labels a,b]
cav-studio-agent run                     # loop: heartbeat, claim, train
cav-studio-agent status | leave
```

With no subcommand and the environment `CAV_STUDIO_SERVER` +
`CAV_STUDIO_CODE` set (the Docker image's case), it joins if it holds no
credentials and then runs — the "image with the agent preinstalled". State in
`--data-dir` (default `~/.local/share/cav-studio/agent`, Docker
`/var/lib/cav-studio-agent`): `credentials.json` (0600), dataset/vocab caches
by id, inner optimizer state per run. Calibration at join: `calib::cpu_gflops`
for 1 s, a 4 MiB download, and the round trip of `GET /v1/status`. System
samples with `sysinfo`. HTTP with `reqwest` (rustls). The agent never
executes code from the control: a work unit is data (spec, recipe, ids).

## Docker

`docker/agent.Dockerfile` (multi-stage: rust → debian-slim, non-root user),
`docker/compose.yml` with services `agent-1`, `agent-2` (each its own volume
and code: `CAV_STUDIO_CODE_1`, `CAV_STUDIO_CODE_2`), reaching the control on
the host at `http://host.docker.internal:7700`. `scripts/e2e-docker.sh` runs
the whole flow headless: control on the host, two codes, two containers, a
dataset, a run, a membership change mid-run, checks.

## App

Compose Multiplatform with a single `jvm("desktop")` target for now
(`app/composeApp`, package `com.bitlakelab.cavstudio`), Material 3, the
graphite brand of CavChat. It starts a local control (binary from
`CAV_STUDIO_CONTROL_BIN`, the app resources, or `rust/target/release`) or
connects to a remote one (URL + token in settings). Screens: Panel, Instances,
Data, Architectures, Runs (+ run detail), Playground, Settings. A *Guided /
Expert* switch hides or shows advanced fields; every form maps 1:1 to a
proto type, and every architecture and recipe can be copied as JSON.

## Conventions

- English in code, docs, commits and PRs; the app's UI strings in Spanish and
  English (default Spanish).
- No mention of AI tools or assistants in commits, PRs, code or docs.
- Branch per change, PR to `main`, squash merge.
- Rust: `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, tests.
- Kotlin: `./gradlew :composeApp:desktopTest` green.
