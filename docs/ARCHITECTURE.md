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

Built on `candle-core` / `candle-nn` 0.11 (CPU; the Metal/CUDA features can be
added later). Public API (the control and the agent use only this; the
proto crate is re-exported as `cav_studio_engine::proto`):

```rust
pub enum Error { Invalid(String) /* for the user */, Aborted, Tensor(..), Safetensors(..), Json(..) }
pub type Result<T> = std::result::Result<T, Error>;

pub mod data {
    pub struct Record { pub value: serde_json::Value, pub holdout: bool }
    pub struct DatasetContent { pub kind: DatasetKind, pub records: Vec<Record>,
                                pub categories: BTreeMap<String, String> }
    pub fn tokenize(text: &str) -> Vec<String>;            // lowercase words (letters, digits, inner ')
    pub fn text_of(value: &Value) -> String;               // text, or a + " " + b
    pub fn from_source(kind, &DatasetSource, holdout_fraction, seed) -> Result<DatasetContent>;
    pub fn apply(&DatasetContent, &[DatasetOp]) -> Result<DatasetContent>;   // keeps categories
    pub fn stats(&DatasetContent) -> DatasetStats;
    pub fn version_id(&DatasetContent) -> VersionId;        // "v_" + 16 hex BLAKE3 of to_jsonl
    pub fn to_jsonl(&DatasetContent) -> Vec<u8>;            // agent wire format; drops categories
    pub fn from_jsonl(kind, &[u8]) -> Result<DatasetContent>; // categories empty
    pub fn preview(&DatasetContent, limit: usize) -> DatasetPreview;
    pub mod synth { pub fn semantic_toy(kind, records: u32, seed: u64) -> DatasetContent;
                    pub fn categories() -> BTreeMap<String, String>;
                    pub const GROUPS: ..; pub const TEMPLATES: ..; }
}
pub mod vocab {
    pub const UNK: &str = "<unk>";
    pub struct Vocab { pub tokens: Vec<String>, pub counts: Vec<u64>, pub labels: Vec<String> }
    impl Vocab { pub fn build(&DatasetContent, &VocabParams) -> Vocab;
                 pub fn to_json(&self) -> Vec<u8>; pub fn from_json(&[u8]) -> Result<Vocab>;
                 pub fn id(&self) -> String; /* BLAKE3 hex of to_json */
                 pub fn len(&self) -> usize; pub fn lookup(&self) -> HashMap<&str, u32>;
                 pub fn encode(&self, &lookup, text) -> Vec<u32>; pub fn label_index(&self, &str) -> Option<usize>; }
}
pub mod model {
    pub const EMBEDDING: &str = "embedding.weight";  pub const CONTEXT: &str = "context.weight";
    pub fn param_name(index: usize, part: &str) -> String;   // "layers.{index}.{part}"
    pub struct Weights { /* name -> (shape, Vec<f32>), sorted by name */ }
    impl Weights { pub fn new() -> Weights; pub fn insert(&mut self, name, shape, data) -> Result<()>;
                   pub fn get(&self, name) -> Option<(&[usize], &[f32])>; pub fn names(&self) -> impl Iterator<Item = &str>;
                   pub fn iter(&self) -> impl Iterator<Item = (&str, &[usize], &[f32])>;
                   pub fn len(&self) -> usize; pub fn param_count(&self) -> u64;
                   pub fn same_shapes(&self, &Weights) -> bool; pub fn all_finite(&self) -> bool;
                   pub fn l2_norm(&self) -> f64;
                   pub fn to_safetensors(&self) -> Vec<u8>; pub fn from_safetensors(&[u8]) -> Result<Weights>; }
    pub fn init(&ArchitectureSpec, &Vocab, num_labels: Option<u32>, seed: u64) -> Result<Weights>;
    /// embeddings.tsv + metadata.tsv (Embedding Projector format) of the embedding table.
    pub fn export_tsv(&Vocab, &Weights, &categories) -> Result<(String, String)>;
}
pub mod train {
    pub fn work_seed(recipe_seed: u64, round: u32, shard: u32) -> u64;   // WorkUnit.seed
    pub struct InnerJob<'a> { pub spec: &'a ArchitectureSpec, pub recipe: &'a Recipe,
        pub vocab: &'a Vocab, pub data: &'a DatasetContent, pub shard: Shard,
        pub steps: u32, pub batch: u32, pub lr: f64, pub seed: u64 }
    pub struct InnerState { /* AdamW moments + step count, opaque */ }
    impl InnerState { pub fn steps(&self) -> u64;
                      pub fn to_bytes(&self) -> Vec<u8>; pub fn from_bytes(&[u8]) -> Result<InnerState>; }
    pub struct InnerOutcome { pub weights: Weights, pub examples: u64, pub steps: u32,
        pub final_loss: f64, pub state: InnerState }
    /// Runs the inner steps. `on_step` gets each step's point; returning
    /// `false` aborts (Err(Aborted)). A non-finite loss is Err(Invalid).
    pub fn run_inner(job: &InnerJob, global: &Weights, state: Option<InnerState>,
                     on_step: &mut dyn FnMut(StepPoint) -> bool) -> Result<InnerOutcome>;
}
pub mod outer {
    pub struct OuterState { /* momentum per tensor + step count */ }   // Default = fresh
    impl OuterState { pub fn new() -> OuterState; pub fn steps(&self) -> u64;
                      pub fn to_bytes(&self) -> Vec<u8>; pub fn from_bytes(&[u8]) -> Result<OuterState>; }
    /// Returns the new global weights and the norm of the averaged pseudo-gradient.
    pub fn step(global: &Weights, results: &[(Weights, f64 /* weight */)],
                opt: &OuterOptimizer, state: &mut OuterState) -> Result<(Weights, f64)>;
}
pub mod eval { pub fn evaluate(spec, recipe, &Vocab, &DatasetContent, &Weights, round: u32) -> Result<EvalReport>; }
pub mod infer { pub fn infer(spec, &Vocab, &DatasetContent, &Weights, &InferOp, round: u32) -> Result<InferResponse>; }
pub mod analyze { pub fn analyze(&AnalyzeRequest) -> Analysis;
                  pub fn spec_errors(&ArchitectureSpec) -> Vec<String>;      // structure only
                  pub fn recipe_errors(Task, &Recipe) -> Vec<String>; }
pub mod templates { pub fn all() -> Vec<Template>; }      // word2vec, sentence-encoder, bow-classifier
pub mod calib { pub fn cpu_gflops(budget: Duration) -> f64; }
pub mod schedule { pub fn inner_lr(recipe: &Recipe, round: u32) -> f64; }   // round is 1-based
```

**Rounds** are 1-based (`1..=recipe.rounds`); checkpoint 0 is the initial
weights. `schedule::inner_lr(recipe, r)`: rounds `1..=warmup_rounds` warm up
linearly (`peak · r / (warmup_rounds + 1)`); then `constant` keeps the peak,
`cosine` goes from the peak to 10 % of it at the last round, and `wsd` keeps
the peak and over the last `D = ⌈rounds · decay_fraction⌉` rounds uses
`peak · (rounds − r + 1) / (D + 1)`. Round 0 gets round 1's value, a round past
the end the last one's.

**Tensor names** (f32, row-major): `embedding.weight` `[vocab, dim]` is the
Embedding of layer 0 (for SGNS the input vectors, the ones exported to
`embeddings.tsv`); `context.weight` `[vocab, dim]` is the SGNS context table;
a Linear at spec index `i` is `layers.{i}.weight` `[out, in]` and
`layers.{i}.bias` `[out]`; a LayerNorm at `i` is `layers.{i}.weight` (gain)
and `layers.{i}.bias` (shift), both `[dim]`. A result upload is valid when
`same_shapes(&global)` and `all_finite()`; `outer::step` checks both.

**State files**: `InnerState::to_bytes` and `OuterState::to_bytes` are
safetensors (`m.<tensor>`/`v.<tensor>` for AdamW, the momentum under the
weight names for the outer state) with the step count in one metadata entry
(`cav-studio/adamw`, `cav-studio/outer`); the same state always gives the
same bytes. An inner state whose tensors do not match the weights (a fork,
another architecture) is replaced by a fresh one.

**Training.** An *example* is one (center, context) pair with its negatives
for SGNS, one pair of texts for the sentence encoder, one labeled text for a
classifier; `examples = steps × batch`. The shard of member `i` of `n` is the
training records `j` (held-out ones skipped, in order) with `j % n = i`.
SGNS draws a token uniformly, rejects it with word2vec's discard probability
(`1 − (√(f/t) + 1)·t/f`), draws a window `1..=window` and one kept word in it
(subsampling is approximated per draw rather than per pass); negatives come
from the unigram distribution to the ¾ power and avoid the positive. Pooled
models walk shuffled passes over the shard (no repeat within a pass) and read
at most 256 tokens per text. The inner optimizer is AdamW (β 0.9 / 0.999,
ε 1e-8, decoupled weight decay on matrices only, not on biases nor LayerNorm).
`final_loss` is the mean loss of the last tenth of the steps (at least one).
Initialization: SGNS input vectors uniform in ±0.5/dim and context vectors 0
(word2vec); pooled models N(0, 1) embeddings, Linear weight and bias uniform in
±1/√in, LayerNorm gain 1 and shift 0. GELU is the exact (erf) form.

Determinism: same inputs (weights, state, job) → same outputs, bit for bit,
on the same machine and thread count (candle's matmul splits work by the
`RAYON_NUM_THREADS` count). Losses: SGNS = −log σ(e·c⁺) − Σ log σ(−e·c⁻)
with negatives from the unigram distribution to the ¾ power; contrastive =
in-batch InfoNCE (symmetric) with temperature; classifier = cross-entropy.

**Evaluation** uses the held-out split (the training split when nothing is
held out). SGNS: mean loss over every (center, context) pair of the held-out
sentences within the window (at most 50,000, no subsampling, negatives from a
fixed seed so rounds compare). Sentence encoder: symmetric InfoNCE over the
held-out pairs in chunks of at most 256. Classifier: cross-entropy and
accuracy. `neighbor_accuracy` (SGNS, and the sentence encoder on each word
encoded alone) when the data has categories: for each categorized word in the
vocabulary, the share of its 5 nearest categorized words (cosine) in its
group; chance ≈ 1 / groups.

**Inference.** SGNS and classifiers use the embedding rows (a text is the mean
of its known words); the sentence encoder encodes the text (a word as a
one-word text). `neighbors`: nearest words, or for the sentence encoder the
nearest held-out texts (at most 5,000); `k = 0` means 10. `similarity`:
cosine. `project`: 2-D PCA by power iteration of the given words or of the
`limit` most frequent (0 means 200), colored by category. `classify`: every
label with its softmax probability, highest first (classifiers only).

**Analysis.** Parameters are exact (`vocab × dim` per embedding table, SGNS
counting its context table as an extra `context_embedding` entry after layer
0; `in × out (+ out)` per Linear; `2 × dim` per LayerNorm). FLOPs per example
≈ 6 × parameters touched: SGNS `(2 + negatives) × dim`; pooled models 16
assumed tokens × dim plus every dense parameter, twice for a pair. Training
memory = 16 B per parameter (weights, gradients, two AdamW moments) plus, with
a recipe, every activation of one `global_batch` (2 × 4 B per value) and the
`batch²` similarity matrix of InfoNCE. `valid` is false for spec errors and
for recipe values that make training impossible (`recipe_errors`); advice
goes to `warnings`.

The `semantic_toy` generator writes sentences from 12 fixed templates over 10
word groups of 12 words (animals, fruits, colors, countries, vehicles, tools,
emotions, numbers, instruments, sports); each sentence is about one group, and
a slot gets a word of another group 5 % of the time. An SGNS model that
learns puts each group together; its `neighbor_accuracy` chance level is
11/119 ≈ 0.09. Measured with the short recipes of the tests (3,000 records,
5 rounds of 25 steps): SGNS neighbor accuracy 1.00 with one or two members,
classifier accuracy 0.97, InfoNCE held-out loss 8.0 → 3.0. The `balanced`
presets (20 × 50 steps) overfit 3,000 records for the encoder and the
classifier; 20,000 records keep them healthy.
`examples/train_toy.rs` runs these rounds in process and prints them.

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
