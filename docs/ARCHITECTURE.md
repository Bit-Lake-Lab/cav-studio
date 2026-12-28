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
   measured in the previous round with `balance = by_speed`, never below 1;
   examples/s over the time of its steps, `WorkResultMeta.train_ms`, so what
   a unit spends before its first step does not count against it),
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
   Which results count, and for how much, is `Recipe.aggregation` (below).
4. **Evaluation** every `eval_every_rounds` by the control on the held-out
   split, then a checkpoint `rounds/<r>.safetensors` (θ after round r) plus
   the outer state, so a control restart resumes the run at the last round.

**Joining a round's results** (`Recipe.aggregation`, engine `aggregate::join`).
Before the outer step each result is checked on its own, and one that cannot
be used is left out without failing the round:

- `shape`: not the model's tensors; `not_finite`: a NaN or an infinity (the
  control also refuses both at upload);
- `too_far`, when `max_distance_ratio > 0`: it moved from θ more than that many
  times the median distance of the round's results (needs three results).

The accepted results are weighted by `weighting` (`examples`, the default, or
`uniform`), with `max_weight` as an optional cap on what one member may weigh
— a member counts its own examples, and the cap bounds what that word is
worth; what is over it is shared among the others in proportion. `rule` joins
them: `mean` (the weighted mean, the default), `median` or `trimmed_mean`
(per coordinate, unweighted). Whatever the rule, what comes out is what the
outer optimizer steps toward, so momentum works the same. Members are taken in
the order of their node ids and sums are f64, so a round's result does not
depend on the order its uploads arrived in.

A round is not started with fewer members than its aggregation can publish
from (`min_nodes`, the `quorum`, `2·trim + 1` for a trimmed mean): their work
would be thrown away. With fewer accepted results than that all the same the
round publishes nothing: θ and the outer state stay as they were, the feed
gets a `round_short` line and the round is run again; three such rounds in a
row fail the run. Each member's `weight`, `drift`
(`‖θᵢ − θ̄‖ / ‖θ̄‖` against the weighted mean of the accepted results) and
`rejected` are in the round record, and `round/max_drift` is a series.

The defaults are what a run did before the block existed. The rules were
checked against a second implementation (`tests/aggregate_oracle.rs`).

With one member and `outer.lr = 1, momentum = 0` this is plain training.
The default outer step is DiLoCo's (lr 0.7, momentum 0.9, Nesterov); language
model recipes use lr 1.0, momentum 0.5, which measured better on this product's
heterogeneous CPU fleets (`defaults.rs` says where).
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

## Contract v2: language models, PyTorch and the template catalog

This section is the contract between the engine, the PyTorch worker, the
control and the app for v2. Where it and older text disagree, this wins.

### Engine API additions

```rust
pub mod tokenizer {
    /// The run's tokenizer ("vocabulary"): `Word` (the v1 `Vocab`), `Char`, `ByteBpe`
    /// or `Pretrained` (§ Pretrained bases).
    pub enum Tokenizer { .. }
    impl Tokenizer {
        pub fn build(&DatasetContent, &TokenizerSpec, &VocabParams, Task) -> Result<Tokenizer>;
        pub fn from_vocab(Vocab) -> Tokenizer;            // a v1 vocabulary as is
        pub fn to_json(&self) -> Vec<u8>; pub fn from_json(&[u8]) -> Result<Tokenizer>;
        pub fn id(&self) -> String;                       // BLAKE3 hex of to_json
        pub fn len(&self) -> usize; pub fn pad_id(&self) -> u32; pub fn eos_id(&self) -> u32;
        pub fn encode(&self, text: &str) -> Vec<u32>; pub fn decode(&self, ids: &[u32]) -> String;
    }
}
pub mod shard {
    /// The member's part of the data, tokenized, for an engine that does not
    /// read the dataset itself (the PyTorch worker). Format below.
    pub fn export(spec: &ArchitectureSpec, recipe: &Recipe, tok: &Tokenizer, data: &DatasetContent,
                  shard: Shard, num_labels: Option<u32>) -> Result<Vec<u8>>;
}
pub mod train {
    /// Mean task loss of the first `batch` examples in the canonical order
    /// (below), no dropout, no training: the parity check with PyTorch.
    pub fn first_batch_loss(job: &InnerJob, weights: &Weights) -> Result<f64>;
}
pub mod analyze { pub fn analyze(&AnalyzeRequest, lang: Lang) -> Analysis; }
pub mod templates { pub fn all(lang: Lang) -> Vec<Template>; }
pub enum Lang { En, Es }   // from Accept-Language
```

`Vocab` stays as the word tokenizer; the functions that took `&Vocab` take
`&Tokenizer` (the control and the agent move with them). `model::init`
initializes every token layer below; the PyTorch worker never initializes,
it always starts from the weights it is given.

### Engines and layers

Both engines train every token-input layer: `Embedding`, `PositionalEmbedding`,
`MeanPool`, `ClsPool`, `Linear`, `Activation`, `LayerNorm`, `Norm`, `Dropout`,
`L2Normalize`, `Attention`, `Mlp`, `Moe`, `Ssm`, `Recurrent`, `Residual`,
`Repeat`, `LmHead`, for the tasks `embedding_sgns`, `embedding_contrastive`,
`classifier` and `causal_lm`. Image and audio layers and tasks are design and
analysis only (`trainable_with` empty) until there are image and audio
datasets.

### Tensor names and math

All tensors are f32, row-major. A layer's *prefix* is its path:
`layers.{i}` at the top level, `layers.{i}.{j}` for layer `j` inside the
`Residual` at `i`, `layers.{i}.{r}.{j}` for layer `j` of repetition `r` of the
`Repeat` at `i` (nesting continues the same way). `embedding.weight` and
`context.weight` keep their v1 names, so schema-1 checkpoints load unchanged.

| Layer | Tensors under its prefix `p` | Math |
|---|---|---|
| `Embedding` | `embedding.weight` `[V, d]` | `x = E[ids]`, `× √d` when `scale_by_sqrt_dim` |
| `PositionalEmbedding` | `p.weight` `[max_len, d]` | `x += P[0..n]` |
| `Linear` | `p.weight` `[out, in]`, `p.bias` `[out]` | `x Wᵀ + b` |
| `LayerNorm`, `Norm{layer}` | `p.weight`, `p.bias` `[d]` | `(x − μ)/√(σ² + eps) · w + b` (eps 1e-5 for `LayerNorm`) |
| `Norm{rms}` | `p.weight` `[d]` | `x / √(mean(x²) + eps) · w` |
| `Attention` | `p.q.weight` `[H·hd, d]`, `p.k.weight`, `p.v.weight` `[KV·hd, d]`, `p.o.weight` `[d, H·hd]`; with `bias`: `p.q.bias`, `p.k.bias`, `p.v.bias`, `p.o.bias`; with `qk_norm`: `p.q_norm.weight`, `p.k_norm.weight` `[hd]` | below |
| `Mlp` | `p.up.weight` `[h, d]`, `p.down.weight` `[d, h]`, gated (`swiglu`, `geglu`, `geglu_exact`): `p.gate.weight` `[h, d]`; with `bias`: `.bias` of each | `down(act(up x))`; gated `down(act(gate x) ⊙ up x)` |
| `Moe` | `p.router.weight` `[E, d]`; `p.experts.{e}.{gate,up,down}.weight`; `p.shared.{s}.{gate,up,down}.weight` (no biases; `gate` only when gated) | below |
| `Ssm` | `p.in_proj.weight` `[2·D, d]`, `p.conv.weight` `[D, 1, k]`, `p.conv.bias` `[D]`, `p.x_proj.weight` `[R + 2N, D]`, `p.dt_proj.weight` `[D, R]`, `p.dt_proj.bias` `[D]`, `p.A_log` `[D, N]`, `p.D` `[D]`, `p.out_proj.weight` `[d, D]`; `D = expand·d`, `R = ⌈d/16⌉` | Mamba-1, below |
| `Recurrent` | `p.weight_ih` `[G·h, in]`, `p.weight_hh` `[G·h, h]`, `p.bias_ih`, `p.bias_hh` `[G·h]`; `G` = 4 (LSTM: gates i, f, g, o) or 3 (GRU: r, z, n) | PyTorch `nn.LSTM` / `nn.GRU`, one layer, zero initial state |
| `LmHead` | `p.weight` `[V, d]`; none when `tie_embeddings` (uses `embedding.weight`) | `logits = x Wᵀ` |
| `MeanPool` | — | mean over the real (non-padding) tokens |
| `ClsPool` | — | the first token's vector |
| `L2Normalize` | — | `x / √(‖x‖² + 1e-12)` (v1) |
| `Dropout` | — | inverted dropout while training, identity otherwise |
| `Activation` | — | `gelu` exact (erf), `silu` = `x·σ(x)`, `relu`, `tanh`, `sigmoid` |

`Mlp` activations: `gelu` exact; `geglu` uses the tanh approximation of GELU
(Gemma) and `geglu_exact` the exact one (ModernBERT); `swiglu` uses SiLU.

**Attention.** `q = x Wqᵀ (+bq)` split into `H` heads of `hd` (default `d/H`),
`k`, `v` into `KV` heads; query head `h` reads key/value head
`h / (H/KV)`. With `qk_norm`, each head of `q` and `k` goes through an RMS norm
over `hd` with its weight (eps 1e-6). RoPE rotates `q` and `k` by position
`t` (from 0) in non-interleaved halves (Hugging Face `rotate_half`):
`inv_freq_i = theta^(−2i/hd)` for `i < hd/2`, `(x₁, x₂) ↦ (x₁ cos − x₂ sin,
x₂ cos + x₁ sin)` with angle `t·inv_freq_i`. Scores `q kᵀ / √hd`; masked
(−∞ before the softmax): future keys when `causal`; keys more than
`window − 1` positions back with `window`; keys more than `window_ahead`
positions ahead when it is given (the local attention of an encoder); padding
keys. A row with no key left sees key 0, so that it stays finite (it is
padding, never read). Softmax in f32,
`out = softmax · v`, heads concatenated, then `Wo (+bo)`.

**Mixture of experts.** `p = softmax(x Wrᵀ)` over `E`; keep the `top_k`
largest, renormalize them to sum 1 (ties go to the lower index);
`y = Σ_top p̂_e · expert_e(x) + Σ_s shared_s(x)`, each expert an `Mlp` without
bias of the layer's `hidden` and `activation`. Training adds the Switch
load-balancing loss `0.01 · E · Σ_e f_e · P̄_e` (`f_e` the share of the
batch's token–slot assignments routed to `e`, `P̄_e` the mean router
probability), summed over Moe layers; the loss *reported* is the task loss
alone.

**Ssm (Mamba-1).** `[u, z] = in_proj(x)` (each `D` wide); `u` goes through
a causal depthwise conv (`k` taps, `k − 1` zeros of left padding, bias) and
SiLU; `[δ_raw, B, C] = x_proj(u)` (`R`, `N`, `N`); `δ = softplus(dt_proj(δ_raw))`;
`A = −exp(A_log)`; per channel `c` and step `t`:
`h_t = exp(δ_t,c · A_c) ⊙ h_{t−1} + δ_t,c · u_t,c · B_t`,
`y_t,c = h_t · C_t + D_c · u_t,c`; then `y ⊙ SiLU(z)` and `out_proj`.
Init (native): `A_log[c, n] = ln(n + 1)`, `D = 1`, `dt_proj.bias` such that
`softplus(bias)` is log-uniform in `[0.001, 0.1]`.

**Residual** adds its input to its layers' output. **Repeat** runs its layers
`count` times with their own weights per repetition.

**Losses.** `causal_lm`: mean cross-entropy over the predicted tokens (every
target of a window for text; for pairs only the answer `b` and the `eos` after
it). `embedding_sgns`, `embedding_contrastive`, `classifier`: as v1. The
inner optimizer of both engines: AdamW as v1, plus global gradient-norm
clipping at `recipe.grad_clip` (0 = off). The PyTorch worker may compute in
bf16/fp16 (`recipe.precision`) but keeps f32 master weights and returns f32.

**Initialization** of the new layers (native `model::init`, seeded): `Linear`
and the projections of `Attention`/`Mlp`/`Moe`/`Ssm`/`LmHead`
N(0, 0.02), with the output projections (`o`, `down`, `out_proj`) scaled by
`1/√(2·L)` where `L` is the number of `Residual` blocks; embeddings and
positions N(0, 0.02) in `causal_lm` (N(0, 1) as v1 otherwise); norm weights 1,
biases 0; `Recurrent` uniform in `±1/√h` (PyTorch's default). v1 layers in v1
tasks keep their v1 initialization.

### Tokenizers

`word`: the v1 vocabulary. `char`: characters seen at least `min_count`
times, plus `<unk>`. `byte_bpe`: ids `0` = `<pad>`, `1` = `<eos>`, `2..=257` =
the 256 bytes, then merges learned on the training split in frequency order
(ties by lower pair ids) until `vocab_size`; text is pre-split so a piece is
an optional leading space plus a run of letters/digits, or a single other
character, and merges never cross pieces. A merge needs a pair seen at least
twice, so on a small vocabulary of words the tokenizer stops below
`vocab_size` once every word is one token (the sample stories: ≈ 1,050 ids in
English, ≈ 1,170 in Spanish for 4,096 asked). Every tokenizer has a `pad` and
an `eos` id: `word`/`char` put `<pad>` = 1 and `<eos>` = 2 after `<unk>` = 0
when the task is `causal_lm`; for the other tasks they have no specials and
`pad_id` = `eos_id` = 0 (`<unk>`), so v1 vocabularies are unchanged. `decode`
skips the specials; `char` decodes `<unk>` as U+FFFD.

### Data for language models

A text record is a document. The token stream of a shard is its documents
in order, each followed by `eos`. An example is a window of `seq_len + 1`
consecutive tokens starting at a uniformly drawn position (input = first
`seq_len`, target = last `seq_len`). Pairs records are prompt/answer: the
example is `a` + `eos` + `b` + `eos`, truncated or padded with `pad` to
`seq_len + 1`, loss on `b`'s tokens and its `eos`. The *canonical order*
(for `first_batch_loss`): non-overlapping windows from position 0
(`0, seq_len, 2·seq_len…`) for text; records in order for pairs, labeled and
contrastive data.

### Shard file

`shard::export` writes a safetensors file:

| Tensor | Type | Shape | Meaning |
|---|---|---|---|
| `tokens` | I32 | `[T]` | token ids of every record of the shard, concatenated (for pairs: the `a` sides) |
| `offsets` | I64 | `[R + 1]` | record `r` is `tokens[offsets[r]..offsets[r+1]]` |
| `b_tokens`, `b_offsets` | I32, I64 | | pairs: the `b` sides |
| `labels` | I64 | `[R]` | labeled data: label index |
| `counts` | I64 | `[V]` | SGNS: token counts (negatives, subsampling) |

with the metadata entry `cav-studio/shard` = JSON
`{"task", "vocab_size", "pad_id", "eos_id", "seq_len", "num_labels", "records", "max_tokens"}`
(`max_tokens`: per text for pooled models: 256 as v1, or `input.max_len` with a
pretrained tokenizer). Text for causal_lm is
not split into windows in the file: the worker draws them.

### Pretrained bases

`pretrained::import(dir, name)` reads a model folder in Hugging Face format
and gives the same model in CavStudio's terms: an `ArchitectureSpec` per task
it can start, the weights under the tensor names above (f32) and the
tokenizer. Nothing of the model's repository is executed: weights come from
`safetensors` (one file or shards) or from `pytorch_model.bin`, whose pickle
is read as data by candle. What a config asks for and the layers cannot
express (scaled RoPE, an unknown activation, a `model_type` outside the list
in [API.md](API.md) § Pretrained bases) is an error, never an approximation.

- *Encoders.* BERT, RoBERTa, XLM-RoBERTa and CamemBERT: learned positions and
  post-norm blocks; ModernBERT (and mmBERT): RoPE with one θ for global and
  one for local layers, local attention as `window` + `window_ahead`,
  `geglu_exact`. The classification head is mapped with its labels when the
  checkpoint has one; the pooling is the model's (`ClsPool` or `MeanPool`,
  from sentence-transformers' `1_Pooling/config.json` when there is one).
- *Decoders.* Llama, Mistral, Qwen2 and Qwen3, with tied or own `LmHead`.
- *Tokenizer.* `tokenizer.json`, run by the `tokenizers` crate; pooled models
  wrap each text in the model's special tokens, which survive the cut to
  `max_len`. The run's `vocab.json` holds that file and the run's labels.

`pretrained::warm_start` makes the first weights of a run from a base or from
another run. The *body* (every layer before the pooling layer or the `LmHead`)
is copied; the *head* (the rest) is copied when the task is the same and the
shapes fit, its last `Linear` only when both have the same labels (its rows
reordered as the run sorts them), and initialized otherwise. Checkpoint 0 is
the result: an untouched classifier evaluates as it did where it came from.

`tests/pretrained.rs` compares token ids and outputs with `transformers` on a
tiny random model of each family (`tests/fixtures/pretrained/make.py`), and
`torch_parity` the losses of both engines on them. On a fine-tuned
mmBERT-small (141M parameters) class probabilities differ from
`transformers`' by less than 1e-6; importing it takes about a second.

Evaluation on the control is the slow part of a run of a large encoder
(≈ 2,300 tokens/s for mmBERT-small on 18 cores). A held-out split of more than
131,072 tokens is therefore sampled for pretrained encoders: records evenly
spaced over it, the same every round. `eval_every_rounds` spaces evaluations
further. Models with their own tokenizer are evaluated on the whole split.

### PyTorch worker

A Python package in `torch/cav_studio_torch/` run as
`python -m cav_studio_torch <command>`; the agent finds Python in
`CAV_STUDIO_PYTHON`, else `<data-dir>/torch-venv/bin/python`, else `python3`,
and treats PyTorch as present when `probe` succeeds. Commands:

- `probe` → one JSON line, an `EngineInfo` (`kind: "pytorch"`, torch version,
  devices: `cuda:N`/ROCm, `mps`, `xpu:N`, `cpu`, each with its throughput from
  a short matmul).
- `train --job job.json` → trains a work unit in a fresh process (tests and
  debugging; the agent uses `serve`). `job.json`:
  `{"spec", "recipe", "steps", "batch", "lr", "seed", "device", "num_labels",
  "shard", "weights_in", "state_in", "weights_out", "state_out", "threads"}`
  (paths; `state_in` may be null). Prints JSON lines:
  `{"type":"step","step","loss","lr","examples_per_sec","tokens_per_sec","t"}`
  per step, then `{"type":"done","examples","steps","final_loss","tokens"}`;
  on failure `{"type":"error","message"}` and exit code 2 for invalid input,
  1 otherwise.
- `serve [--idle-exit-secs N]` → the long-lived worker: trains the units it
  reads on stdin, one at a time, in one process, so importing PyTorch,
  starting the device and its first kernels are paid once rather than per
  unit (seconds; on a Mac's GPU more than a short unit's steps). One JSON
  object per line on stdin: `{"type":"train","id","job"}` (`job`: the path of
  a `job.json` as above, or the object itself) and `{"type":"cancel","id"}`.
  On stdout `{"type":"ready","torch","pid"}` once its modules are loaded, then
  for each unit the lines `train` prints and, last,
  `{"type":"end","id","status","code"}`: `status` `done`, `error` or
  `cancelled`; `code` the exit code `train` would have had (0, 2, 1; 130
  when cancelled). A cancel is checked before each step and before the
  outputs are written; a cancelled unit writes nothing. After code 2 the
  worker takes the next unit; after code 1 (a bug, the device failing, out
  of memory) it exits. It exits too when stdin closes (a running unit is
  cancelled first) and after `--idle-exit-secs` without a unit. Nothing
  outlives a unit but the imported modules, the device and PyTorch's memory
  pool: each unit reads its shard, builds its model, loads its weights,
  seeds its generators and sets its threads (the default when the job has
  none) as `train` does, so it trains the same weights as in a fresh
  process — bit for bit on the CPU; MPS does not repeat itself bit for bit
  even between two fresh processes (its backward kernels add in no fixed
  order), so there the two agree to float noise. Building the model (empty
  tensors) and reading the shard take milliseconds and are not cached.
- `loss --job job.json` → `{"type":"loss","value"}`: `first_batch_loss` of the
  weights, for the parity tests.

The worker's inner state (`state_out`) is its own file (optimizer state); the
agent keeps it per run like the native `InnerState` and drops it when the
engine of the next unit differs.

Besides those lines the worker may print `{"type":"start","device",
"precision","torch"}` before the first step and `{"type":"warning",
"message"}` (e.g. bf16 asked on a device without it: it trains in fp32 and
says so); `done` also carries `device` and `precision`, and `probe` gives each
device `tflops_fp32` and `tflops_bf16` next to `tflops` (fp32). Readers ignore
line types and fields they do not know. The shard metadata may carry
`unk_id` (default 0: the id SGNS drops from the corpus and never draws as a
negative).

Inside the worker: the model is built from the spec with the tensor names
above and loaded from `weights_in` (a missing, extra, mis-shaped or non-f32
tensor is exit 2, never initialized); AdamW (β 0.9/0.999, ε 1e-8, decoupled
decay on tensors of rank ≥ 2 as native), global gradient-norm clipping at
`recipe.grad_clip`, constant `lr`; precision `fp32`, or `bf16`/`fp16` as
autocast over f32 master weights (fp16 with a gradient scaler, CUDA only;
bf16 on MPS when the device supports it). Exit 130 when interrupted. Its
tests (`torch/tests`, pytest) cover the names and shapes of every layer, the
math of RoPE, RMSNorm, GQA, MoE routing and the Mamba scan against reference
implementations, AdamW's decay groups, shard reading, the protocol and exit
codes, training on CPU and (when present) MPS, and `serve`: units in a row in
one process against the same units in fresh processes (two rounds of a
decoder, then a classifier with dropout), cancels, bad input, exits. On the
Rust side, `cav-studio-agent/tests/torch_worker.rs` drives fake workers
(lines, exit codes, stopping, probing, shards, a worker reused, cancelled,
replaced after it exited or crashed, killed at shutdown), `torch_real.rs`
runs units of every task through the agent on the real worker (all of them
in one `serve` process) and on the native engine, and
`torch_parity.rs` compares the worker's `loss` with `first_batch_loss` for
every template both engines train, at the initial and at natively trained
weights, on the CPU and the first accelerator, within 1e-4 relative. Both
run when `CAV_STUDIO_PYTHON` names a Python with PyTorch and are skipped
otherwise.

### Template catalog

`templates::all(lang)` lists, in this order, families and at least these
templates (ids stable, titles and descriptions in English and Spanish, params
at `reference_vocab`):

- `embedding`: `word2vec`, `sentence-encoder` (v1), `minilm-encoder`
  (attention encoder for sentence embeddings).
- `classifier`: `bow-classifier` (v1), `transformer-classifier`,
  `lstm-classifier`.
- `llm` (dense decoders, each in a size that trains on a laptop, the
  architecture of the family it names): `gpt2-tiny` (learned positions,
  LayerNorm, GELU MLP, MHA, tied), `llama-tiny` (RMSNorm, RoPE, GQA,
  SwiGLU), `qwen3-tiny` (+ qk-norm), `mistral-tiny` (+ sliding window),
  `gemma-tiny` (GeGLU, √d embedding scale, tied), `phi-tiny`, `olmo2-tiny`,
  `smollm-small` (≈ 30M, deeper and narrower), `char-lm` (character tokenizer),
  `lstm-lm`.
- `moe`: `mixtral-tiny` (8 experts, top 2), `deepseek-moe-tiny` (fine-grained
  experts + shared), `qwen-moe-tiny`.
- `ssm`: `mamba-tiny`, `jamba-tiny` (Mamba blocks with one attention block
  every few, plus MoE).
- `encoder`: `bert-tiny`.
- `vision` (design only): `mlp-mnist`, `lenet5`, `resnet18`, `vgg11`,
  `mobilenet-like`, `vit-tiny`.
- `audio` (design only): `wav2vec2-ctc-tiny` (conv front end + encoder +
  CTC head), `audio-cnn`.
- `diffusion` (design only): `ddpm-unet`, `dit-tiny`.

Every trainable template has presets that run a demo in minutes on a CPU and
better ones for a GPU (`quick`, `balanced`, `quality`).

### Native engine v2 (as built)

**Layers.** f32 on the CPU (candle). The softmax of attention and of the
losses is computed with the row maximum detached (candle's fused softmax has
no backward). Masks are additive −∞; a row whose keys are all padding keeps
key 0 visible so it stays finite (it is never read). RoPE angles are f32. MoE
routes with `index_select`/`index_add` per expert; its load-balancing loss
counts the real (non-padding) positions only. The Mamba scan and the LSTM/GRU
recurrences run step by step; the per-step slices are cut in two levels
(blocks of ≈ √L steps, then steps) because the gradient of a slice is padded
to the size of its source. Gradient clipping is PyTorch's
`clip_grad_norm_`: scale `clip / (‖g‖ + 1e-6)` when below 1, over every
trainable tensor of the member. Unit tests check attention with RoPE and
windows, GQA with qk-norm, RMSNorm, LayerNorm, SwiGLU/GeGLU/GELU, MoE routing
and its ties, a Mamba scan and LSTM/GRU steps against hand computations, and
autograd against finite differences through every token layer.

**Language-model data.** Text windows are drawn per step (uniform start in
`0..=len − seq_len − 1` of the shard's stream); a stream shorter than a window
gives one shorter window. Pairs are walked in shuffled passes. The loss of a
batch is the summed masked cross-entropy over the count of loss tokens of the
batch (0 for a batch without any). `InnerOutcome.tokens` = steps × batch ×
`seq_len`. Evaluation reads non-overlapping windows from position 0 of the
held-out stream (pairs: every held-out pair) up to 65,536 predicted tokens;
`perplexity` = exp(held-out loss). `infer`: `generate` reads `eos` + prompt
for a model trained on text and prompt + `eos` for one trained on pairs (the
dataset kind of the run), keeps the last `min(max_positions, 2,048)` tokens,
never samples `pad`, stops at `eos` or `max_tokens` (0 → 64, at most 4,096);
temperature 0 is greedy (ties to the lower id), otherwise top-k (0 = all) at
that temperature from the seed. `perplexity` scores `eos` + text + `eos` in
windows of `max_positions` (512 without one).

**Analysis.** `params` are exact (the tensors above; image and audio layers:
`Conv2d` `out · in · k² (+ out)`, `Conv1d` `out · in · k (+ out)`, `BatchNorm`
`2c`, `PatchEmbed` `d · c · p² + d`, the U-Net below). `active_params` leaves out the `E − top_k` routed
experts a token does not use. `flops_per_example`: SGNS and the pooled models
as v1; `causal_lm` per token `6 · active + Σ_attention 12 · min(window, seq) ·
width`; image, audio and diffusion `6 ×` the multiply-adds of one example.
`seq` is `recipe.lm.seq_len`, else the positions of the model, else 256.
Memory: 16 B per parameter plus, with a recipe, `global_batch` × the
activations of one example × 8 B (plus `batch²` × 8 B for InfoNCE).
`kv_cache_bytes_per_token` = Σ attention `2 · KV · hd` × 2 B (f16).
`suggested_tokens` = 20 × params. The DDPM U-Net (`UNet2d`, base channels
`c₀`, levels `L`, `blocks` per level, attention at the listed levels, time
embedding `4c₀`) counts: a time MLP `c₀ → 4c₀ → 4c₀`; a 3×3 input conv; per
level and block a residual block (two GroupNorms, two 3×3 convs, the time
projection, a 1×1 shortcut when the channels change) and, at attention
levels, a self-attention block (`4c² + 4c` plus a GroupNorm); a stride-2 3×3
conv between levels; a middle of two residual blocks around one attention;
the mirrored up path on concatenated skips (`2c → c`) with 3×3 convs after
nearest upsampling; a GroupNorm and a 3×3 output conv. Multiply-adds are each
conv's `positions × in × out × k²` plus `2 · positions² · c` per attention.

**Templates.** Approximations of the families named: `phi-tiny` runs
attention and MLP in sequence inside one pre-norm block (Phi runs them in
parallel); `olmo2-tiny` normalizes q and k per head (OLMo 2 normalizes the whole
projections); `gemma-tiny` uses RMSNorm with a plain
weight (Gemma's is `1 + w`); `resnet18` and `mobilenet-like` keep the stage
shapes but their shortcuts are plain `Residual`s where the shapes allow;
`dit-tiny` uses LayerNorm without adaLN conditioning; `lstm-classifier`
mean-pools the LSTM outputs; `wav2vec2-ctc-tiny` has a LayerNorm after the
conv front end. Classifier params are counted at 2 labels.

`quick` presets of the language models (`lm_presets`): byte BPE of 4,096
(`char` for `char-lm`), `seq_len` 128, 12 rounds × 40 inner steps × batch 16
(≈ 983k training tokens), inner lr 0.003 with 1 warmup round, gradient clip
1.0; `lstm-lm`, which has no normalization layer, takes 3 × the learning rate
of every preset. `balanced`: `seq_len` 256, lr 0.002; `quality`: `seq_len` 512, batch 128,
lr 0.001 (other values from the defaults of the task).

**Measured** (Apple M5 Pro, 18 cores, release, one member,
`examples/train_lm.rs`, `quick` preset on `samples/llm/stories`): `llama-tiny`
(≈ 1.1M params at the stories' vocabulary) goes from perplexity 1,215 to 1.4
on the Spanish held-out stories in 12 rounds and 70 s, at ≈ 15–17k tokens/s,
and greedy continuations are grammatical stories. Tokens/s of the other
language-model templates on the same data: `qwen3-tiny` ≈ 13k,
`mistral-tiny` ≈ 14k, `gpt2-tiny`/`olmo2-tiny`/`gemma-tiny`/`mixtral-tiny`
≈ 9–12k, `deepseek-moe-tiny` ≈ 9k, `qwen-moe-tiny`/`phi-tiny`/`lstm-lm`
≈ 4.5–6k, `mamba-tiny` ≈ 3.7k; all but `lstm-lm` reach a held-out perplexity
below 4 within 2 rounds; `lstm-lm` is the slow one (perplexity ≈ 50 after 6
rounds: two stacked LSTMs leave the unigram plateau late). In the tests a 2-block llama-style decoder goes from perplexity ≈ 380
to 1.4 on a repetitive corpus in 8 rounds and greedily completes the shared
opening, and SFT on 8 pairs reproduces every answer.

## Control

`axum` + `tokio`, store in `rusqlite` (bundled) at `<data-dir>/control.db`,
blobs under `<data-dir>/`: `datasets/<vid>.jsonl`, `runs/<id>/vocab.json`,
`runs/<id>/rounds/<r>.safetensors`, `runs/<id>/outer.safetensors`. Keeps every
checkpoint up to 50 per run, then every 5th plus the best and the champion.
Checkpoints of 100 MB or more are also kept within about 10 GiB per run: the
oldest go first, never the best, the champion or the latest. Pretrained bases
live in `bases/<id>/` (`base.json`, `weights.safetensors`, `vocab.json`); a run
copies what it needs when it is created, so deleting a base breaks none.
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

```text
cav-studio-agent setup-torch [--cuda|--rocm|--cpu] [--index-url URL] [--python 3.12]
cav-studio-agent engines                 # print what this machine can train with
```

**Engines.** The agent always lists the native engine (`candle …`, device
`cpu` with the CPU's name, memory and `cpu_gflops`/1000 TFLOPS) and, when
`python -m cav_studio_torch probe` succeeds, the `pytorch` engine it reports.
It probes at join (`EnrollRequest.engines`, `Calibration.accelerator_tflops`
= the fastest non-CPU device), at every `run` start and on `recalibrate`, and
sends `POST /v1/agent/engines` when the engines or their devices changed. The
worker package is embedded in the binary (`include_str!` of
`torch/cav_studio_torch/*.py`) and written to `<data-dir>/torch-worker/`,
which goes on the worker's `PYTHONPATH`: the worker always matches the agent,
and only Python and PyTorch come from the machine.

**PyTorch units.** A unit with `engine: pytorch` runs in
`<data-dir>/torch-work/<work id>/` (removed afterwards): the agent writes the
shard (`shard.safetensors`, the engine's `shard::export`), the global weights,
the optimizer state of the previous round and `job.json` (`device` = the
unit's, else the first accelerator of the probe, else `cpu`; `threads` =
`CAV_STUDIO_TORCH_THREADS`, else `RAYON_NUM_THREADS`), sends it to the
worker and turns its step lines into the same step points, metric batches
and lease renewals as native units. The shard is cut again only when what it
is cut from changes (dataset version, vocabulary, task, shard, labels,
recipe): the rounds of a run that give a node the same shard reuse it.

The worker is one `serve` process per agent, started on the first PyTorch
unit and kept for the next ones; it is started again when it has exited (a
crash, code 1, five minutes without a unit) — a unit sent to a kept worker
that turns out to have exited goes to a fresh one, once — and killed when
the agent stops. When the control says stop or the lease is lost the agent
sends a cancel and waits for the unit's `end` (the step it is in: twice its
longest step, 3 to 30 s); a worker that does not answer in time is killed,
and the next unit starts another. Code 2 fails the unit with the worker's
message (meant for the user); any other failure says the worker failed,
with its last error. The weights it writes must have the global weights' names and
shapes and be finite before they are uploaded; `WorkResultMeta` carries
`engine`, `device` and, for language models, `tokens` (= examples ×
`seq_len`).

**Speed.** For every unit, on either engine, the agent times the step
points as they arrive: each comes when its step ends, so the time from the
first to the last covers every step but the first, the one that carries the
start-up (a fresh worker's device warm-up, kernels for new shapes).
`WorkResultMeta.train_ms` is that pace × the steps (a one-step unit: the
step's own time); `duration_ms` stays the whole unit, start-up included. The
control divides by `train_ms` when it is there (`RoundMember.examples_per_sec`,
`tokens_per_sec`, the speeds `by_speed` splits by), else by `duration_ms`
(agents before it). Optimizer state is kept per run and engine
(`state/<run>.bin`, `state/<run>.pytorch.bin`); a unit on the other engine
deletes it.

**`setup-torch`** makes `<data-dir>/torch-venv` with `uv` (which fetches
Python 3.12 when needed) or `python3 -m venv` + `pip`, installs PyTorch from
its index (`--cuda`: `download.pytorch.org/whl/cu132`; `--rocm`:
`…/whl/rocm7.2`; `--cpu`: `…/whl/cpu`; no flag: MPS on macOS from PyPI,
CUDA when `nvidia-smi` exists, ROCm with `/opt/rocm`, else CPU; `--index-url`
for another, e.g. `cu126` for an older driver) plus `numpy` and
`safetensors`, writes the worker, probes it and reports the engines to the
control when the agent has joined.

## Docker

`docker/agent.Dockerfile` (multi-stage: rust → debian-slim, non-root user),
`docker/compose.yml` with services `agent-1`, `agent-2` (each its own volume
and code: `CAV_STUDIO_CODE_1`, `CAV_STUDIO_CODE_2`), reaching the control on
the host at `http://host.docker.internal:7700`. `scripts/e2e-docker.sh` runs
the whole flow headless: control on the host, two codes, two containers, a
dataset, a run, a membership change mid-run, checks. The build context of
every agent image is the repository root (the agent embeds
`torch/cav_studio_torch`); each Dockerfile has its own
`<name>.Dockerfile.dockerignore` that sends only `rust/` and the worker.

`docker/agent-torch.Dockerfile` is the same agent on `python:3.12-slim` with
PyTorch's CPU wheels (`download.pytorch.org/whl/cpu`) in `/opt/torch-venv`
and `CAV_STUDIO_PYTHON` pointing at it (about 1.4 GB). Compose profile
`torch` adds the service `agent-torch` (code `CAV_STUDIO_CODE_3`).
`docker/agent-cuda.Dockerfile` puts the CUDA wheels (`cu132`) on NVIDIA's
`nvidia/cuda:13.2.1-base-ubuntu24.04` (the wheels carry their CUDA
libraries; the host's driver comes through the NVIDIA Container Toolkit);
build arguments `CUDA_BASE` and `TORCH_INDEX` select CUDA 12 for older
drivers. Compose profile `gpu` adds `agent-gpu` (code `CAV_STUDIO_CODE_4`)
with an NVIDIA device reservation. `agent-1` and `agent-2` are unchanged and
start without a profile. `scripts/e2e-torch.sh` runs a native container, an
`agent-torch` container and, with `CAV_STUDIO_PYTHON` set, an agent on the
host (MPS on a Mac) on a small `causal_lm` run over
`samples/llm/stories/en` with engine `auto`, then a short `pytorch` run on
`agent-torch`, and checks the engines in the rounds, the loss and the
perplexity.

## App

Compose Multiplatform with a single `jvm("desktop")` target for now
(`app/composeApp`, package `com.bitlakelab.cavstudio`), Material 3, the
graphite brand of CavChat. It starts a local control (binary from
`CAV_STUDIO_CONTROL_BIN`, the app resources, or `rust/target/release`) or
connects to a remote one (URL + token in settings). Screens: Panel, Instances,
Data, Architectures, Runs (+ run detail), Playground, Settings. A *Guided /
Expert* switch hides or shows advanced fields; every form maps 1:1 to a
proto type, and every architecture and recipe can be copied as JSON.

v2 rules for anything that can grow (nodes, codes, labels, datasets,
versions, records, architectures, templates, runs, rounds, checkpoints,
activity): the app never loads a whole list. Lists are paged from the API
with a search field and filters; a choice among them is never a dropdown but a
*picker*: a field that opens a modal with a search bar, filter chips and
pages, showing the current choice. Dropdowns remain only for short closed
sets (an enum of a few values). Charts read `/series` (bounded points) and
append SSE points. Form rows align every control on one baseline and height
(a dropdown, a picker field and a text field side by side line up).

## Conventions

- English in code, docs, commits and PRs; the app's UI strings in Spanish and
  English (default Spanish).
- No mention of AI tools or assistants in commits, PRs, code or docs.
- Branch per change, PR to `main`, squash merge.
- Rust: `cargo fmt`, `cargo clippy --all-targets -- -D warnings`, tests.
- Kotlin: `./gradlew :composeApp:desktopTest` green.
