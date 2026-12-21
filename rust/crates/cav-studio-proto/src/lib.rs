//! Types shared by the CavStudio control plane, its agents and the desktop app.
//!
//! This crate is the contract. Every JSON body of `docs/API.md` is one of
//! these types, serialized with serde in `snake_case`; the Kotlin app mirrors
//! them. Change a type here and in `docs/API.md` in the same commit.
//!
//! Units: times are Unix milliseconds (`i64`), sizes are bytes (`u64`).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub mod defaults;

/// Version of this contract. The control answers it in `GET /v1/status`; an
/// agent or app with another major refuses to talk.
pub const API_VERSION: &str = "1.0";

/// Default port of the control plane.
pub const DEFAULT_PORT: u16 = 7700;

pub type NodeId = String;
pub type RunId = String;
pub type DatasetId = String;
/// A dataset version is named by its content: `v_` + 16 hex of BLAKE3.
pub type VersionId = String;
pub type ArchitectureId = String;
pub type WorkId = String;

// ───────────────────────────── status ─────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Status {
    pub api_version: String,
    pub control_version: String,
    pub started_at: i64,
    /// Addresses agents can use to reach this control (LAN IPs with port).
    pub server_urls: Vec<String>,
    pub nodes_online: u32,
    pub runs_active: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ApiError {
    /// Stable machine code, e.g. `not_found`, `invalid`, `conflict`, `unauthorized`.
    pub code: String,
    pub message: String,
}

// ───────────────────────────── nodes ─────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Gpu {
    pub name: String,
    pub vendor: String,
    pub mem_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Hardware {
    pub os: String,
    pub arch: String,
    pub hostname: String,
    pub cpus: u32,
    pub mem_total_bytes: u64,
    pub gpus: Vec<Gpu>,
    /// True when the agent detects it runs inside a container.
    pub container: bool,
}

/// What the agent measured about itself when it joined (and on `recalibrate`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Calibration {
    /// Sustained f32 matrix-multiply throughput of the training engine.
    pub cpu_gflops: f64,
    /// Download speed from the control, megabits per second.
    pub download_mbps: Option<f64>,
    /// Round trip to the control.
    pub latency_ms: Option<f64>,
    pub measured_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SystemSample {
    pub cpu_pct: f32,
    pub mem_used_bytes: u64,
    pub mem_total_bytes: u64,
    pub load1: Option<f32>,
    pub t: i64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum NodeState {
    /// Heartbeating, no work.
    Online,
    /// Heartbeating, holds a work unit.
    Busy,
    /// Finishes its current work unit and takes no more.
    Draining,
    /// No heartbeat for 3 heartbeat periods.
    Offline,
    /// Token revoked; the agent must stop.
    Revoked,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NodeWork {
    pub run_id: RunId,
    pub round: u32,
    pub work_id: WorkId,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Node {
    pub id: NodeId,
    pub name: String,
    pub labels: Vec<String>,
    pub state: NodeState,
    pub hardware: Hardware,
    pub calibration: Option<Calibration>,
    pub agent_version: String,
    pub enrolled_at: i64,
    pub last_seen: i64,
    pub system: Option<SystemSample>,
    pub work: Option<NodeWork>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct UpdateNode {
    pub name: Option<String>,
    pub labels: Option<Vec<String>>,
    /// `true` drains the node, `false` puts a draining node back to work.
    pub drain: Option<bool>,
}

// ─────────────────────────── enrollment ───────────────────────────

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct CreateEnrollCode {
    #[serde(default)]
    pub labels: Vec<String>,
    /// Default 600 s, at most 7 days.
    pub ttl_secs: Option<u64>,
    /// How many agents may join with this code. Default 1 (single use).
    pub max_uses: Option<u32>,
}

/// An enrollment code: 8 characters from `BCDFGHJKLMNPQRSTVWXZ`, shown as
/// `XXXX-XXXX` (RFC 8628 §6.1 style: no vowels, no digits). Only its hash is
/// stored; the clear code is returned once, at creation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EnrollCode {
    /// The clear code on creation; afterwards the first 4 characters + `-****`.
    pub code: String,
    pub labels: Vec<String>,
    pub created_at: i64,
    pub expires_at: i64,
    pub max_uses: u32,
    pub uses: u32,
    pub used_by: Vec<NodeId>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EnrollCodeCreated {
    pub enroll: EnrollCode,
    pub server_urls: Vec<String>,
    /// `cav-studio-agent join --server <url> --code <code>`
    pub join_command: String,
    /// `docker run -d -e CAV_STUDIO_SERVER=<url> -e CAV_STUDIO_CODE=<code> cav-studio-agent`
    pub docker_command: String,
}

// ─────────────────────────── architectures ───────────────────────────

/// What the model learns, and therefore its loss and its data.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    /// Word embeddings by skip-gram with negative sampling (word2vec). Data: text.
    EmbeddingSgns,
    /// Sentence embeddings trained with in-batch InfoNCE. Data: pairs.
    EmbeddingContrastive,
    /// Text classification with cross-entropy. Data: labeled.
    Classifier,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    Relu,
    Gelu,
    Tanh,
}

/// One block of the visual editor. Layers run in order.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Layer {
    /// Token embedding table `vocab × dim`. Always first.
    Embedding {
        dim: u32,
    },
    /// Mean over the tokens of a sequence: `[n, dim] → [dim]`.
    MeanPool,
    /// `out = 0` in the last layer of a classifier means "number of labels".
    Linear {
        out: u32,
        #[serde(default = "yes")]
        bias: bool,
    },
    Activation {
        function: Activation,
    },
    LayerNorm,
    /// Active only while training.
    Dropout {
        p: f32,
    },
    L2Normalize,
}

fn yes() -> bool {
    true
}

/// An architecture as the editor draws it and the engine builds it.
///
/// Rules (checked by `POST /v1/architectures/analyze` and by the engine):
/// - `embedding_sgns`: exactly `[Embedding]`; the context table is implicit
///   and has the same shape.
/// - `embedding_contrastive`: `Embedding, MeanPool`, then any of
///   `Linear | Activation | LayerNorm | Dropout`, optionally ending in `L2Normalize`.
/// - `classifier`: `Embedding, MeanPool`, then hidden blocks, ending in `Linear`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArchitectureSpec {
    /// Always 1 for now.
    pub schema: u32,
    pub name: String,
    pub task: Task,
    pub layers: Vec<Layer>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Architecture {
    pub id: ArchitectureId,
    pub name: String,
    pub spec: ArchitectureSpec,
    pub created_at: i64,
    /// `template:<id>`, `user`, `import`, or `fork:<architecture id>`.
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateArchitecture {
    pub name: String,
    pub spec: ArchitectureSpec,
    pub source: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Template {
    pub id: String,
    pub title: String,
    pub description: String,
    pub spec: ArchitectureSpec,
    pub dataset_kind: DatasetKind,
    /// The recipe presets that fit this template: `quick`, `balanced`, `quality`.
    pub presets: BTreeMap<String, Recipe>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AnalyzeRequest {
    pub spec: ArchitectureSpec,
    pub vocab_size: u32,
    /// Needed for a classifier whose last `Linear` has `out = 0`.
    pub num_labels: Option<u32>,
    pub recipe: Option<Recipe>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LayerAnalysis {
    pub index: u32,
    pub kind: String,
    pub params: u64,
    /// Human-readable output shape per example, e.g. `[seq, 64]`, `[64]`.
    pub output_shape: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Analysis {
    pub valid: bool,
    /// Reasons the spec cannot be built. Empty when `valid`.
    pub errors: Vec<String>,
    pub params: u64,
    pub layers: Vec<LayerAnalysis>,
    /// Forward + backward ≈ 6 × params touched per example.
    pub flops_per_example: u64,
    /// Weights + gradients + AdamW moments (16 B/param in f32 + 2 moments), plus
    /// activations of one batch when `recipe` is given.
    pub train_memory_bytes: u64,
    /// Advice that does not prevent training ("dim 2048 for a vocabulary of 500").
    pub warnings: Vec<String>,
}

// ───────────────────────────── datasets ─────────────────────────────

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DatasetKind {
    /// Records `{"text": "..."}`.
    Text,
    /// Records `{"a": "...", "b": "..."}`: `b` is a positive of `a`.
    Pairs,
    /// Records `{"text": "...", "label": "..."}`.
    Labeled,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DatasetSource {
    /// One record per non-empty line (text datasets).
    Text { text: String },
    /// One JSON record per line, in the shape of the kind.
    Jsonl { jsonl: String },
    /// A built-in generator. `semantic_toy` writes sentences whose words come
    /// from known groups (animals, colors, …) so the embeddings can be scored;
    /// it produces text, pairs or labeled records according to the kind.
    Synthetic {
        generator: String,
        records: u32,
        seed: u64,
    },
}

/// A transformation that makes a new version (a "permutation") of a dataset.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DatasetOp {
    /// Keep each record with probability `fraction`.
    Subsample {
        fraction: f64,
        seed: u64,
    },
    Shuffle {
        seed: u64,
    },
    /// Keep (or with `exclude`, drop) records whose text contains `contains`
    /// or matches `regex`.
    Filter {
        contains: Option<String>,
        regex: Option<String>,
        #[serde(default)]
        exclude: bool,
    },
    /// Drop exact duplicate records.
    Dedup,
    Lowercase,
    /// Re-draw the held-out split. Every version has one; the first is 10 %.
    Holdout {
        fraction: f64,
        seed: u64,
    },
    /// Add `copies` noisy copies of each training record: each word dropped with probability `p`.
    WordDropout {
        p: f64,
        copies: u32,
        seed: u64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DatasetStats {
    pub records: u64,
    pub train_records: u64,
    pub holdout_records: u64,
    pub tokens: u64,
    /// Distinct words.
    pub distinct_words: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DatasetVersion {
    pub id: VersionId,
    pub dataset_id: DatasetId,
    pub parent: Option<VersionId>,
    /// `v1`, `v2`… or the name given.
    pub label: String,
    pub ops: Vec<DatasetOp>,
    pub stats: DatasetStats,
    pub holdout_fraction: f64,
    /// True when word → group labels exist (synthetic data): enables the
    /// neighbor-accuracy score and colored projections.
    pub has_categories: bool,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Dataset {
    pub id: DatasetId,
    pub name: String,
    pub kind: DatasetKind,
    pub created_at: i64,
    pub versions: Vec<DatasetVersion>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateDataset {
    pub name: String,
    pub kind: DatasetKind,
    pub source: DatasetSource,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateVersion {
    pub from: VersionId,
    pub ops: Vec<DatasetOp>,
    pub label: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DatasetPreview {
    pub version: VersionId,
    /// First records, each marked with its split.
    pub records: Vec<PreviewRecord>,
    /// Up to 50 word → group pairs when the version has categories.
    pub categories: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PreviewRecord {
    pub record: serde_json::Value,
    pub holdout: bool,
}

// ───────────────────────────── recipes ─────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Schedule {
    Constant,
    /// Cosine from the peak to 10 % of it over all rounds.
    Cosine,
    /// Warmup–stable–decay: linear decay to 0 over the last `decay_fraction` of rounds.
    Wsd {
        decay_fraction: f64,
    },
}

/// The outer optimizer of DiLoCo, applied by the control to the average of
/// the workers' pseudo-gradients (global − local).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OuterOptimizer {
    pub lr: f64,
    pub momentum: f64,
    pub nesterov: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SgnsParams {
    pub window: u32,
    pub negatives: u32,
    /// Frequent-word subsampling threshold (word2vec's `t`), 0 to disable.
    pub subsample_t: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ContrastiveParams {
    pub temperature: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VocabParams {
    pub min_count: u32,
    pub max_size: u32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Balance {
    /// Every member gets the same share of the global batch.
    Equal,
    /// Shares follow each member's measured examples/s of the previous round.
    BySpeed,
}

/// How to train. Every field has a default in [`defaults`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Recipe {
    pub seed: u64,
    /// Outer steps (synchronizations).
    pub rounds: u32,
    /// Local steps each member takes per round (DiLoCo's H).
    pub inner_steps: u32,
    /// Examples per inner step across all members. Kept constant when members
    /// change: each member's batch is its share of it.
    pub global_batch: u32,
    pub inner_lr: f64,
    pub weight_decay: f64,
    pub schedule: Schedule,
    pub warmup_rounds: u32,
    pub outer: OuterOptimizer,
    pub sgns: Option<SgnsParams>,
    pub contrastive: Option<ContrastiveParams>,
    pub vocab: VocabParams,
    pub eval_every_rounds: u32,
    /// A round closes when every member reported or this time passed (quorum
    /// of whoever reported, at least one).
    pub round_timeout_secs: u32,
    /// The run waits for this many members before a round starts.
    pub min_nodes: u32,
    pub balance: Balance,
}

// ───────────────────────────── runs ─────────────────────────────

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RunState {
    Queued,
    Running,
    Paused,
    Completed,
    Failed,
    Stopped,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ArchitectureRef {
    Saved { id: ArchitectureId },
    Template { id: String },
    Inline { spec: ArchitectureSpec },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct NodeSelection {
    /// Explicit members. Empty with `auto` = every online node not busy.
    #[serde(default)]
    pub ids: Vec<NodeId>,
    #[serde(default)]
    pub auto: bool,
    pub max: Option<u32>,
}

/// A run forked from another run's checkpoint: a branch.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ParentRef {
    pub run_id: RunId,
    pub round: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateRun {
    pub name: String,
    pub dataset_version: VersionId,
    pub architecture: ArchitectureRef,
    pub recipe: Recipe,
    #[serde(default)]
    pub nodes: NodeSelection,
    pub parent: Option<ParentRef>,
    /// What the experiment is meant to show, kept with its result.
    pub hypothesis: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Pending {
    Join,
    Leave,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Member {
    pub node_id: NodeId,
    pub joined_round: u32,
    pub left_round: Option<u32>,
    /// A change asked for that takes effect at the next round boundary.
    pub pending: Option<Pending>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EvalReport {
    pub round: u32,
    pub holdout_loss: f64,
    /// Embeddings with categories: share of each word's 5 nearest neighbors in its group.
    pub neighbor_accuracy: Option<f64>,
    /// Classifiers: held-out accuracy.
    pub accuracy: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Run {
    pub id: RunId,
    pub name: String,
    pub state: RunState,
    pub created_at: i64,
    pub started_at: Option<i64>,
    pub finished_at: Option<i64>,
    pub dataset_version: VersionId,
    pub architecture: ArchitectureSpec,
    pub architecture_id: Option<ArchitectureId>,
    pub recipe: Recipe,
    pub members: Vec<Member>,
    /// Rounds completed.
    pub round: u32,
    pub parent: Option<ParentRef>,
    pub hypothesis: Option<String>,
    /// Round promoted as champion of this run, if any.
    pub champion: Option<u32>,
    pub best: Option<EvalReport>,
    pub last_eval: Option<EvalReport>,
    pub vocab_size: Option<u32>,
    pub params: Option<u64>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct MembershipChange {
    #[serde(default)]
    pub add: Vec<NodeId>,
    #[serde(default)]
    pub remove: Vec<NodeId>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MemberOutcome {
    Done,
    Failed,
    Timeout,
    /// Left the run during the round; its result was not used.
    Dropped,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RoundMember {
    pub node_id: NodeId,
    pub outcome: MemberOutcome,
    pub examples: u64,
    pub steps: u32,
    pub batch: u32,
    pub final_loss: Option<f64>,
    pub duration_ms: u64,
    pub upload_bytes: u64,
    pub examples_per_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RoundRecord {
    pub round: u32,
    pub started_at: i64,
    pub ended_at: i64,
    pub members: Vec<RoundMember>,
    /// Mean of the members' final losses weighted by examples.
    pub train_loss: Option<f64>,
    pub eval: Option<EvalReport>,
    /// L2 norm of the averaged pseudo-gradient.
    pub outer_update_norm: f64,
    pub inner_lr: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Checkpoint {
    pub round: u32,
    pub created_at: i64,
    pub bytes: u64,
    pub eval: Option<EvalReport>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Promote {
    /// Defaults to the best evaluated round.
    pub round: Option<u32>,
}

/// One value of one series. `node_id = None` is a run-wide value (eval, round).
///
/// Names: `train/loss`, `train/lr`, `train/examples_per_sec` (per node, per
/// step); `round/train_loss`, `round/duration_ms`, `eval/holdout_loss`,
/// `eval/neighbor_accuracy`, `eval/accuracy` (run-wide, per round);
/// `sys/cpu_pct`, `sys/mem_used_bytes` (per node, while it works on the run).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MetricPoint {
    pub seq: u64,
    pub run_id: RunId,
    pub node_id: Option<NodeId>,
    pub round: u32,
    /// Global step: `(round − 1) × inner_steps + local step` (rounds start at 1).
    pub step: u64,
    pub name: String,
    pub value: f64,
    pub t: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MetricsPage {
    pub points: Vec<MetricPoint>,
    /// Pass as `since` to get only newer points.
    pub next_seq: u64,
}

// ───────────────────────────── inference ─────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum InferOp {
    /// Nearest words (SGNS) or nearest held-out texts (contrastive) by cosine.
    Neighbors { query: String, k: u32 },
    /// Cosine similarity of two words or texts.
    Similarity { a: String, b: String },
    /// 2-D PCA projection of the `limit` most frequent words (or `words`).
    Project {
        words: Option<Vec<String>>,
        limit: u32,
    },
    /// Classifier: label probabilities of a text.
    Classify { text: String },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InferRequest {
    /// Defaults to the champion, else the latest checkpoint.
    pub round: Option<u32>,
    #[serde(flatten)]
    pub op: InferOp,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Scored {
    pub item: String,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Point2 {
    pub item: String,
    pub x: f64,
    pub y: f64,
    pub category: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum InferResponse {
    Neighbors { round: u32, items: Vec<Scored> },
    Similarity { round: u32, score: f64 },
    Project { round: u32, points: Vec<Point2> },
    Classify { round: u32, labels: Vec<Scored> },
}

// ───────────────────────────── events ─────────────────────────────

/// Server-sent events of `GET /v1/events`: the SSE `event:` is the `type`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    NodeUpdated {
        node: Node,
    },
    NodeRemoved {
        node_id: NodeId,
    },
    RunUpdated {
        run: Run,
    },
    RoundCompleted {
        run_id: RunId,
        round: RoundRecord,
    },
    /// New metric points, batched (at most every 500 ms).
    Metrics {
        points: Vec<MetricPoint>,
    },
    EnrollCodeUsed {
        code: String,
        node_id: NodeId,
    },
}

// ─────────────────────────── agent protocol ───────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EnrollRequest {
    pub code: String,
    pub name: String,
    pub hardware: Hardware,
    pub calibration: Option<Calibration>,
    pub agent_version: String,
    /// Labels given at join (`--labels`), added to the code's labels.
    #[serde(default)]
    pub labels: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EnrollResponse {
    pub node_id: NodeId,
    /// Bearer token of this node; only its hash is kept by the control.
    pub token: String,
    pub heartbeat_secs: u32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AgentState {
    Idle,
    Working,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Heartbeat {
    pub state: AgentState,
    pub system: SystemSample,
    pub work_id: Option<WorkId>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "command", rename_all = "snake_case")]
pub enum AgentCommand {
    Drain,
    Undrain,
    /// Stop this work unit now; do not upload its result.
    Abort {
        work_id: WorkId,
    },
    Recalibrate,
    /// The token is revoked: delete credentials and exit.
    Revoked,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HeartbeatResponse {
    pub commands: Vec<AgentCommand>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Shard {
    pub index: u32,
    pub count: u32,
}

/// One member's part of one round.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorkUnit {
    pub id: WorkId,
    pub run_id: RunId,
    pub round: u32,
    pub lease_secs: u32,
    pub architecture: ArchitectureSpec,
    pub recipe: Recipe,
    pub dataset_version: VersionId,
    /// BLAKE3 hex of the run's vocabulary JSON (cache key).
    pub vocab_id: String,
    pub shard: Shard,
    pub steps: u32,
    /// This member's batch: its share of `recipe.global_batch`.
    pub batch: u32,
    /// Inner learning rate for this round, schedule applied.
    pub lr: f64,
    /// Seed of this member's sampler for this round.
    pub seed: u64,
    pub global_step_base: u64,
    /// Number of labels (classifier) — fixed by the control at run start.
    pub num_labels: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StepPoint {
    /// Local step within the work unit, from 1.
    pub step: u32,
    pub loss: f64,
    pub lr: f64,
    pub examples_per_sec: f64,
    pub t: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorkMetrics {
    pub points: Vec<StepPoint>,
    pub system: Option<SystemSample>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorkLeaseResponse {
    /// False when the run was paused or stopped, the member removed, or the
    /// round closed: stop and do not upload.
    pub keep_going: bool,
}

/// Sent in the `X-Cav-Result` header (JSON) with the safetensors body of
/// `PUT /v1/agent/work/{id}/result`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorkResultMeta {
    pub examples: u64,
    pub steps: u32,
    pub final_loss: f64,
    pub duration_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorkFailure {
    pub error: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_are_tagged_by_type() {
        let spec = ArchitectureSpec {
            schema: 1,
            name: "enc".into(),
            task: Task::EmbeddingContrastive,
            layers: vec![
                Layer::Embedding { dim: 64 },
                Layer::MeanPool,
                Layer::Linear {
                    out: 64,
                    bias: true,
                },
                Layer::Activation {
                    function: Activation::Gelu,
                },
                Layer::L2Normalize,
            ],
        };
        let json = serde_json::to_value(&spec).unwrap();
        assert_eq!(json["task"], "embedding_contrastive");
        assert_eq!(json["layers"][0]["type"], "embedding");
        assert_eq!(json["layers"][3]["function"], "gelu");
        let back: ArchitectureSpec = serde_json::from_value(json).unwrap();
        assert_eq!(back, spec);
    }

    #[test]
    fn linear_bias_defaults_to_true() {
        let l: Layer = serde_json::from_str(r#"{"type":"linear","out":8}"#).unwrap();
        assert_eq!(l, Layer::Linear { out: 8, bias: true });
    }

    #[test]
    fn infer_request_is_flat() {
        let r: InferRequest =
            serde_json::from_str(r#"{"op":"neighbors","query":"cat","k":5}"#).unwrap();
        assert_eq!(r.round, None);
        assert_eq!(
            r.op,
            InferOp::Neighbors {
                query: "cat".into(),
                k: 5
            }
        );
    }

    #[test]
    fn events_carry_their_type() {
        let e = Event::NodeRemoved {
            node_id: "n_1".into(),
        };
        assert_eq!(serde_json::to_value(&e).unwrap()["type"], "node_removed");
    }

    #[test]
    fn presets_parse() {
        for (_, r) in defaults::presets(Task::EmbeddingSgns) {
            let json = serde_json::to_string(&r).unwrap();
            let back: Recipe = serde_json::from_str(&json).unwrap();
            assert_eq!(back, r);
        }
    }
}
