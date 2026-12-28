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
pub const API_VERSION: &str = "2.0";

/// Default port of the control plane.
pub const DEFAULT_PORT: u16 = 7700;

pub type NodeId = String;
pub type RunId = String;
pub type DatasetId = String;
/// A dataset version is named by its content: `v_` + 16 hex of BLAKE3.
pub type VersionId = String;
pub type ArchitectureId = String;
/// `ba_` + random.
pub type BaseId = String;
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

/// One page of a list. Every list endpoint answers a `Page` and takes
/// `?limit=` (default 50, at most 500), `?cursor=` (the `next_cursor` of the
/// previous page, opaque) and `?q=` (search), plus its own filters (API.md).
/// Lists are never returned whole: they may hold billions of rows.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Page<T> {
    pub items: Vec<T>,
    /// `None` on the last page.
    pub next_cursor: Option<String>,
    /// Total matching rows when the control can count them cheaply, else `None`.
    pub total: Option<u64>,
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

/// A training engine an agent can run.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum EngineKind {
    /// The Rust engine (candle, CPU). Every agent has it.
    Native,
    /// PyTorch in a worker process the agent drives (CUDA, ROCm, MPS or CPU).
    Pytorch,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum DeviceKind {
    Cpu,
    /// NVIDIA through CUDA.
    Cuda,
    /// AMD through ROCm (PyTorch exposes it as `cuda`).
    Rocm,
    /// Apple GPU through Metal Performance Shaders.
    Mps,
    /// Intel GPU.
    Xpu,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Device {
    pub kind: DeviceKind,
    /// `cuda:0`, `mps`, `cpu`…: what the engine is told to use.
    pub id: String,
    pub name: String,
    pub mem_bytes: Option<u64>,
    /// Measured dense matmul throughput in the engine's training precision.
    pub tflops: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EngineInfo {
    pub kind: EngineKind,
    /// e.g. `candle 0.11.1`, `torch 2.15.0+cu128`.
    pub version: String,
    pub devices: Vec<Device>,
}

/// What the agent measured about itself when it joined (and on `recalibrate`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Calibration {
    /// Sustained f32 matrix-multiply throughput of the training engine.
    pub cpu_gflops: f64,
    /// Best accelerator throughput (TFLOPS) among the engines' devices, if any.
    #[serde(default)]
    pub accelerator_tflops: Option<f64>,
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
    /// Engines the agent can run. `native` is always there.
    #[serde(default)]
    pub engines: Vec<EngineInfo>,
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
    /// Next-token prediction (a language model). Data: text (pretraining, every
    /// token predicted) or pairs (fine-tuning: `a` is the prompt, `b` the answer,
    /// only `b`'s tokens are predicted).
    CausalLm,
    /// Image classification. Design and analysis only for now (no image data yet).
    ImageClassifier,
    /// Diffusion image generation. Design and analysis only for now.
    ImageDiffusion,
    /// Speech recognition. Design and analysis only for now.
    SpeechToText,
}

/// Activation of an `Activation` block.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Activation {
    Relu,
    /// Exact GELU (erf), as PyTorch's default.
    Gelu,
    Tanh,
    Silu,
    Sigmoid,
}

/// Activation of an `Mlp` / `Moe` feed-forward.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MlpActivation {
    /// `down(gelu(up(x)))`, exact GELU.
    Gelu,
    /// `down(relu(up(x)))`.
    Relu,
    /// `down(silu(up(x)))`.
    Silu,
    /// Gated: `down(silu(gate(x)) * up(x))` (Llama, Qwen, Mistral).
    Swiglu,
    /// Gated: `down(gelu_tanh(gate(x)) * up(x))` (Gemma).
    Geglu,
    /// Gated: `down(gelu(gate(x)) * up(x))`, exact GELU (ModernBERT).
    GegluExact,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum NormKind {
    /// `(x − mean) / sqrt(var + eps) · weight + bias`.
    Layer,
    /// `x / sqrt(mean(x²) + eps) · weight`.
    Rms,
}

/// Rotary positions (non-interleaved halves, as Hugging Face's Llama).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Rope {
    pub theta: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RnnCell {
    Lstm,
    Gru,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PoolKind {
    Max,
    Avg,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Norm2dKind {
    Batch,
    Group,
}

/// One block of the visual editor. Layers run in order; `Residual` and
/// `Repeat` hold layers of their own (the editor draws them as groups).
///
/// Tensor names and the exact math of every block are in
/// `docs/ARCHITECTURE.md` § "Tensor names and math": the native engine and
/// the PyTorch worker implement the same thing.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Layer {
    /// Token embedding table `vocab × dim`. Always first for token inputs.
    Embedding {
        dim: u32,
        /// Multiply the embeddings by √dim (Gemma).
        #[serde(default)]
        scale_by_sqrt_dim: bool,
    },
    /// Learned absolute positions `max_len × dim`, added to the stream (GPT-2).
    PositionalEmbedding {
        max_len: u32,
    },
    /// Mean over the tokens (or positions) of a sequence: `[n, dim] → [dim]`.
    MeanPool,
    /// The vector of the first token (`[CLS]`, `<s>`), placed like `MeanPool`.
    ClsPool,
    /// `out = 0` in the last layer of a classifier means "number of labels".
    Linear {
        out: u32,
        #[serde(default = "yes")]
        bias: bool,
    },
    Activation {
        function: Activation,
    },
    /// Same as `Norm { kind: layer }` (kept from schema 1).
    LayerNorm,
    Norm {
        kind: NormKind,
        #[serde(default = "eps")]
        eps: f32,
    },
    /// Active only while training.
    Dropout {
        p: f32,
    },
    L2Normalize,
    /// Multi-head self-attention over the sequence, `[n, dim] → [n, dim]`.
    Attention {
        heads: u32,
        /// Key/value heads (grouped-query attention); `= heads` for MHA, 1 for MQA.
        kv_heads: u32,
        /// Defaults to `dim / heads`.
        #[serde(default)]
        head_dim: Option<u32>,
        /// Causal mask (decoders). `false` for encoders.
        #[serde(default = "yes")]
        causal: bool,
        /// Rotary positions; `None` with a `PositionalEmbedding` or none at all.
        #[serde(default)]
        rope: Option<Rope>,
        /// RMS norm of each query and key head before attention (Qwen 3, OLMo 2).
        #[serde(default)]
        qk_norm: bool,
        #[serde(default)]
        bias: bool,
        /// Sliding-window attention: each token sees the last `window` tokens
        /// (itself included).
        #[serde(default)]
        window: Option<u32>,
        /// Encoders only: each token sees at most this many tokens after
        /// itself (`None`: all of them).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window_ahead: Option<u32>,
    },
    /// Position-wise feed-forward, `[n, dim] → [n, dim]`.
    Mlp {
        hidden: u32,
        activation: MlpActivation,
        #[serde(default)]
        bias: bool,
    },
    /// Mixture of experts: a router picks `top_k` of `experts` feed-forwards per
    /// token (softmax, then the top-k weights renormalized to sum 1);
    /// `shared_experts` run for every token (DeepSeek style).
    Moe {
        experts: u32,
        top_k: u32,
        hidden: u32,
        activation: MlpActivation,
        #[serde(default)]
        shared_experts: u32,
    },
    /// A recurrent layer over the sequence, `[n, in] → [n, hidden]`
    /// (unidirectional, so it is causal), PyTorch's equations and gate order.
    Recurrent {
        cell: RnnCell,
        hidden: u32,
    },
    /// Mamba (selective state space) mixer, `[n, dim] → [n, dim]`.
    Ssm {
        /// State size N (16 in Mamba).
        state: u32,
        /// Depthwise causal convolution width (4).
        conv: u32,
        /// Inner width = `expand × dim` (2).
        expand: u32,
    },
    /// `x + f(x)` where `f` is `layers` in order (pre-norm blocks put a `Norm` first).
    Residual {
        layers: Vec<Layer>,
    },
    /// `layers`, `count` times, each repetition with its own weights.
    Repeat {
        count: u32,
        layers: Vec<Layer>,
    },
    /// Logits over the vocabulary. Last layer of a `causal_lm`.
    LmHead {
        /// Reuse `embedding.weight` (no tensor of its own).
        #[serde(default)]
        tie_embeddings: bool,
    },
    // — vision and audio (analysis and design; training comes with image/audio data) —
    /// Image → patch tokens `[(H/patch)·(W/patch), dim]` (ViT, DiT).
    PatchEmbed {
        patch: u32,
        dim: u32,
    },
    Conv2d {
        out: u32,
        kernel: u32,
        #[serde(default = "one_u32")]
        stride: u32,
        /// `None` = "same" padding (`kernel / 2`).
        #[serde(default)]
        padding: Option<u32>,
        #[serde(default = "yes")]
        bias: bool,
    },
    Conv1d {
        out: u32,
        kernel: u32,
        #[serde(default = "one_u32")]
        stride: u32,
        #[serde(default)]
        padding: Option<u32>,
        #[serde(default = "yes")]
        bias: bool,
    },
    Norm2d {
        kind: Norm2dKind,
        /// Group count for `group`.
        #[serde(default)]
        groups: Option<u32>,
    },
    Pool2d {
        kind: PoolKind,
        kernel: u32,
        #[serde(default)]
        stride: Option<u32>,
    },
    /// Mean over all spatial positions: `[C, H, W] → [C]`.
    GlobalPool,
    Flatten,
    Upsample {
        factor: u32,
    },
    /// A whole U-Net (encoder–decoder with skip connections), as one block:
    /// `levels` resolutions from `channels` doubling per level,
    /// `blocks_per_level` residual conv blocks each, attention at the levels listed.
    UNet {
        channels: u32,
        levels: u32,
        blocks_per_level: u32,
        #[serde(default)]
        attention_levels: Vec<u32>,
    },
}

fn yes() -> bool {
    true
}

fn one_u32() -> u32 {
    1
}

fn eps() -> f32 {
    1e-5
}

/// What goes into the first layer.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InputSpec {
    /// Token ids; `max_len` bounds positions (attention, positional embeddings).
    Tokens { max_len: u32 },
    Image {
        channels: u32,
        height: u32,
        width: u32,
    },
    /// Log-mel spectrogram.
    Audio { mels: u32, frames: u32 },
}

/// An architecture as the editor draws it and the engines build it.
///
/// Rules (checked by `POST /v1/architectures/analyze` and by the engines):
/// - `embedding_sgns`: exactly `[Embedding]`; the context table is implicit.
/// - `embedding_contrastive`: `Embedding`, optional token mixers
///   (`PositionalEmbedding`, `Residual`, `Repeat`, `Attention` non-causal, `Mlp`,
///   `Norm`, `Recurrent`, `Dropout`), `MeanPool` or `ClsPool`, then `Linear | Activation | Norm | LayerNorm | Dropout`,
///   optionally ending in `L2Normalize`.
/// - `classifier`: like the encoder above, ending in `Linear`.
/// - `causal_lm`: `Embedding`, optional `PositionalEmbedding`, any of
///   `Residual | Repeat | Norm | LayerNorm | Attention (causal) | Mlp | Moe |
///   Ssm | Recurrent | Linear | Activation | Dropout`, ending in `LmHead`
///   (tied only when the width there is the embedding's `dim`).
/// - The layers of a `Residual` must give back the width they get.
/// - `image_*`, `speech_to_text`: need an `Image` / `Audio` input; analysis only.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArchitectureSpec {
    /// 1 (flat blocks) or 2 (nested blocks, inputs, transformer layers).
    pub schema: u32,
    pub name: String,
    pub task: Task,
    #[serde(default)]
    pub input: Option<InputSpec>,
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
    /// Total parameters at the vocabulary of the analysis (`params_vocab`).
    #[serde(default)]
    pub params: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateArchitecture {
    pub name: String,
    pub spec: ArchitectureSpec,
    pub source: Option<String>,
}

// ───────────────────────────── pretrained bases ─────────────────────────────

/// Where a base is imported from.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BaseSource {
    /// A model folder in Hugging Face format on the control's machine:
    /// `config.json`, `tokenizer.json` and `model.safetensors` (or its shards
    /// and `model.safetensors.index.json`).
    Path { path: String },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CreateBase {
    pub name: String,
    pub source: BaseSource,
}

/// A pretrained model runs can start from: weights and tokenizer converted to
/// CavStudio's formats.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PretrainedBase {
    pub id: BaseId,
    pub name: String,
    pub created_at: i64,
    pub source: BaseSource,
    /// `model_type` of its `config.json`: `modernbert`, `xlm-roberta`, `llama`…
    pub model_type: String,
    /// Its architecture for every task it can start, the one it was trained
    /// for first.
    pub specs: Vec<ArchitectureSpec>,
    pub vocab_size: u32,
    /// Parameters of the imported weights.
    pub params: u64,
    /// Most tokens it reads per text.
    pub max_len: u32,
    /// Size of the converted weights.
    pub bytes: u64,
    /// Labels of its classification head, when it has one.
    #[serde(default)]
    pub labels: Vec<String>,
}

/// A base as a run remembers it (the base may be deleted later).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BaseRef {
    pub id: BaseId,
    pub name: String,
}

/// Families of the template catalog (a filter of `GET /v1/templates`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum TemplateFamily {
    Embedding,
    Classifier,
    /// Dense decoder language models (GPT, Llama, Qwen, Mistral, Gemma…).
    Llm,
    /// Mixture-of-experts language models.
    Moe,
    /// State-space and hybrid language models (Mamba, Jamba-style).
    Ssm,
    /// Bidirectional encoders (BERT-style).
    Encoder,
    Vision,
    Audio,
    Diffusion,
}

/// A ready-made architecture with its recipes. Titles and descriptions come in
/// the language of the request's `Accept-Language` (`es` or `en`, default `en`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Template {
    pub id: String,
    pub title: String,
    pub description: String,
    pub family: TemplateFamily,
    /// Short facts for chips and search: `rope`, `gqa`, `swiglu`, `tied`, `≈15M`…
    pub tags: Vec<String>,
    /// Parameters at the template's reference vocabulary (`reference_vocab`).
    pub params: u64,
    pub reference_vocab: u32,
    /// Engines that can train it today; empty = design and analysis only.
    pub trainable_with: Vec<EngineKind>,
    pub spec: ArchitectureSpec,
    /// The data it trains on; `None` for design-only templates.
    pub dataset_kind: Option<DatasetKind>,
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
    /// Position in the tree, e.g. `2`, `2.r0.1` (layer 2, repetition 0, inner layer 1).
    #[serde(default)]
    pub path: String,
    /// Nesting depth (0 = top level). Repetitions after the first are summarized
    /// in their `Repeat` row, not listed one by one.
    #[serde(default)]
    pub depth: u32,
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
    /// Parameters a token actually uses (differs from `params` with experts).
    #[serde(default)]
    pub active_params: u64,
    pub layers: Vec<LayerAnalysis>,
    /// Forward + backward ≈ 6 × active params per example (per token for
    /// `causal_lm`), plus attention's `12 · layers · seq · dim` term.
    pub flops_per_example: u64,
    /// Weights + gradients + AdamW moments (16 B/param in f32), plus
    /// activations of one batch when `recipe` is given.
    pub train_memory_bytes: u64,
    /// `causal_lm`: KV cache per token at inference, f16.
    #[serde(default)]
    pub kv_cache_bytes_per_token: Option<u64>,
    /// `causal_lm`: compute-optimal training tokens (≈ 20 × params, Chinchilla).
    #[serde(default)]
    pub suggested_tokens: Option<u64>,
    /// Engines that can train this spec; empty = design and analysis only.
    #[serde(default)]
    pub trainable_with: Vec<EngineKind>,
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

/// How plain text becomes records.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TextSplit {
    /// One record per non-empty line.
    #[default]
    Lines,
    /// One record per block separated by blank lines (prose, LLM pretraining).
    Paragraphs,
    /// One record per file.
    Document,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SourceFile {
    pub name: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DatasetSource {
    /// Text split into records by `split` (text datasets).
    Text {
        text: String,
        #[serde(default)]
        split: TextSplit,
    },
    /// Several text files (`.txt`, `.md`), each split by `split`; `.jsonl`
    /// files are read as records of the kind.
    Files {
        files: Vec<SourceFile>,
        #[serde(default)]
        split: TextSplit,
    },
    /// A file or a directory (recursively: `.txt`, `.md`, `.jsonl`) on the
    /// control's machine. For a local control: no upload, any size.
    Path {
        path: String,
        #[serde(default)]
        split: TextSplit,
    },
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
    /// Re-draw the held-out split, whole groups when the records have a
    /// `group` or a `query`. Every version has one; the first is 10 %, or
    /// the records its source marks.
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
    /// Versions are listed by `GET /v1/datasets/{id}/versions` (paged).
    pub version_count: u32,
    pub latest: Option<DatasetVersion>,
    pub first: Option<DatasetVersion>,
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
    /// One page of records (`?split=all|train|holdout&q=&cursor=&limit=`),
    /// each marked with its split and its index in the version.
    pub records: Vec<PreviewRecord>,
    pub next_cursor: Option<String>,
    /// Records matching the filter, when cheap to count.
    pub total: Option<u64>,
    /// Up to 50 word → group pairs when the version has categories.
    pub categories: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PreviewRecord {
    pub index: u64,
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

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TokenizerKind {
    /// Lowercased words (`vocab.min_count`, `vocab.max_size`). Embeddings and classifiers.
    #[default]
    Word,
    /// Characters seen at least `vocab.min_count` times.
    Char,
    /// Byte-level BPE trained on the training split up to `vocab_size`
    /// (256 byte tokens + merges + specials). Language models.
    ByteBpe,
    /// The tokenizer of a pretrained base, which comes with its weights. Set by
    /// the control for runs started from a base (or from a run that has one).
    Pretrained,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TokenizerSpec {
    pub kind: TokenizerKind,
    /// Target size for `byte_bpe`; ignored by the others.
    pub vocab_size: u32,
}

impl Default for TokenizerSpec {
    fn default() -> Self {
        TokenizerSpec {
            kind: TokenizerKind::Word,
            vocab_size: 4096,
        }
    }
}

/// Which engine trains. `auto`: per member, PyTorch when it has a GPU
/// (CUDA/ROCm/MPS) and the task is supported there, else native. Members of
/// one run may use different engines: they share tensor names and math.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EngineChoice {
    #[default]
    Auto,
    Native,
    Pytorch,
}

/// Training precision of the PyTorch engine (native always computes f32).
/// Weights travel and are averaged in f32 whatever the precision.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    #[default]
    Fp32,
    /// bf16 autocast (CUDA with bf16, MPS); falls back to fp32 elsewhere.
    Bf16,
    /// fp16 autocast with loss scaling (CUDA).
    Fp16,
}

/// Language-model training.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LmParams {
    /// Tokens per training window (an example is one window).
    pub seq_len: u32,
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
    #[serde(default)]
    pub tokenizer: TokenizerSpec,
    #[serde(default)]
    pub engine: EngineChoice,
    #[serde(default)]
    pub precision: Precision,
    /// Global gradient-norm clip of the inner optimizer; 0 disables it.
    #[serde(default = "one")]
    pub grad_clip: f64,
    /// Required for `causal_lm`.
    #[serde(default)]
    pub lm: Option<LmParams>,
    /// How a round's results are checked and joined before the outer step.
    #[serde(default)]
    pub aggregation: Aggregation,
    /// What the best round is chosen by.
    #[serde(default)]
    pub selection: Selection,
}

fn one() -> f64 {
    1.0
}

// ───────────────────────────── selection ─────────────────────────────

/// The figure of an evaluation that rounds are compared by.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BestBy {
    /// Neighbor accuracy, else accuracy, else the held-out loss; the
    /// held-out loss alone for language models.
    #[default]
    Auto,
    Loss,
    /// Classifiers.
    Accuracy,
    /// Classifiers: F1 of `positive`, or the mean F1 of the labels.
    F1,
    /// Classifiers that rank: needs `positive`, and records with a `query`
    /// or a `group`.
    TopK,
}

/// How the best round of a run is chosen, and what a classifier is measured
/// for besides its accuracy, which says little when one label is rare.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Selection {
    #[serde(default)]
    pub best_by: BestBy,
    /// Classifiers: the label that is looked for. With it `EvalReport.f1` is
    /// that label's, and `EvalReport.top_k` is measured.
    #[serde(default)]
    pub positive: Option<String>,
    /// How many records of a list are taken in `EvalReport.top_k`.
    #[serde(default = "five")]
    pub top_k: u32,
}

fn five() -> u32 {
    5
}

impl Default for Selection {
    fn default() -> Self {
        Selection {
            best_by: BestBy::Auto,
            positive: None,
            top_k: five(),
        }
    }
}

// ───────────────────────────── aggregation ─────────────────────────────

/// What each member's result weighs in the average of a round.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Weighting {
    /// By the examples the member trained on in the round (equal when
    /// nobody counted any).
    #[default]
    Examples,
    /// Every accepted member weighs the same.
    Uniform,
}

/// How the accepted results become the one the outer optimizer steps toward.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CombineRule {
    /// The weighted mean.
    #[default]
    Mean,
    /// The median of each coordinate. Ignores the weights. Holds while fewer
    /// than half the results are bad.
    Median,
    /// The mean of each coordinate without its `trim` largest and `trim`
    /// smallest values. Ignores the weights. Needs more than `2·trim` results.
    TrimmedMean { trim: u32 },
}

/// How a round's results are checked and joined before the outer step. The
/// default is what a run did before this existed: every finite result of
/// the right shape, weighted by its examples, averaged.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Aggregation {
    #[serde(default)]
    pub weighting: Weighting,
    /// The most one member may weigh, in (0, 1]; what is over it is shared
    /// among the others in proportion. A member reports its own count of
    /// examples: this bounds what that word is worth. `None`: no bound.
    #[serde(default)]
    pub max_weight: Option<f64>,
    #[serde(default)]
    pub rule: CombineRule,
    /// Accepted results a round needs to change the model. With fewer the
    /// round publishes nothing and the model stays as it was.
    #[serde(default = "one_u32")]
    pub quorum: u32,
    /// A result that moved from the round's start more than this many times
    /// the median distance of the round's results is left out. 0 turns the
    /// check off; it needs at least three results to say anything.
    #[serde(default)]
    pub max_distance_ratio: f64,
}

impl Default for Aggregation {
    fn default() -> Self {
        Aggregation {
            weighting: Weighting::Examples,
            max_weight: None,
            rule: CombineRule::Mean,
            quorum: 1,
            max_distance_ratio: 0.0,
        }
    }
}

/// Why a member's result was left out of a round.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Rejection {
    /// Not the model's tensors, or not their shapes.
    Shape,
    /// A value that is not finite.
    NotFinite,
    /// It moved too far from the round's start (`max_distance_ratio`).
    TooFar,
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
    Saved {
        id: ArchitectureId,
    },
    Template {
        id: String,
    },
    Inline {
        spec: ArchitectureSpec,
    },
    /// A pretrained base (`/v1/bases`): its architecture with the head of
    /// `task`, its weights and its tokenizer.
    Pretrained {
        id: BaseId,
        /// Defaults to the base's first spec's task.
        #[serde(default)]
        task: Option<Task>,
        /// Tokens read per text. Defaults to 512 (or the base's limit if
        /// lower) for encoders and to the base's limit for language models.
        #[serde(default)]
        max_len: Option<u32>,
    },
    /// The architecture of the parent run; with `task` (and
    /// `parent.reset_head`), its body with the head of another task.
    Parent {
        #[serde(default)]
        task: Option<Task>,
    },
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
    /// Keeps the parent's body (everything before the pooling layer) and its
    /// tokenizer, and starts a new head for this run's task and labels. False:
    /// the run continues the parent's task with all of its weights.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reset_head: bool,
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
    /// Classifiers: F1 of `Selection.positive`, or the mean F1 of the labels.
    #[serde(default)]
    pub f1: Option<f64>,
    /// Classifiers with `Selection.positive`: records are ranked by that
    /// label's probability within their `query` (else `group`); the share of
    /// the lists with a positive that have all of them in the first `top_k`.
    #[serde(default)]
    pub top_k: Option<f64>,
    /// Language models: exp(held-out loss per token).
    #[serde(default)]
    pub perplexity: Option<f64>,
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
    /// The pretrained base it started from, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<BaseRef>,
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
    /// How long the unit took on the node, start-up included
    /// (`WorkResultMeta.duration_ms`).
    pub duration_ms: u64,
    pub upload_bytes: u64,
    /// Examples over the steps' time (`train_ms`), else over `duration_ms`.
    pub examples_per_sec: f64,
    #[serde(default = "native")]
    pub engine: EngineKind,
    /// The device id the engine used (`cpu`, `cuda:0`, `mps`).
    #[serde(default)]
    pub device: Option<String>,
    /// Language models: tokens per second.
    #[serde(default)]
    pub tokens_per_sec: Option<f64>,
    /// Its share of the round's average; 0 when its result was left out.
    /// `None` for a member without a result, and in rounds recorded before
    /// this existed.
    #[serde(default)]
    pub weight: Option<f64>,
    /// `‖θₖ − θ̄‖ / ‖θ̄‖`: how far its result was from the weighted mean of
    /// the accepted ones.
    #[serde(default)]
    pub drift: Option<f64>,
    /// Why its result was left out of the average, when it was.
    #[serde(default)]
    pub rejected: Option<Rejection>,
    /// How long its steps took (`WorkResultMeta.train_ms`), when the agent said.
    #[serde(default)]
    pub train_ms: Option<u64>,
}

fn native() -> EngineKind {
    EngineKind::Native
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
/// `eval/neighbor_accuracy`, `eval/accuracy`, `eval/perplexity`,
/// `round/outer_update_norm` (run-wide, per round); `train/tokens_per_sec`
/// (per node, language models);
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

/// One point of a series as charts draw it. When the series was downsampled,
/// a point stands for a bucket of steps: `value` is its mean, `min`/`max` its
/// extremes (charts draw the band), `step` its last step.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SeriesPoint {
    pub step: u64,
    pub value: f64,
    pub min: f64,
    pub max: f64,
}

/// `GET /v1/runs/{id}/series?names=a,b&node=<id>|all|run&max_points=&from_step=&to_step=`:
/// at most `max_points` points per series, whatever the run's length.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Series {
    pub name: String,
    pub node_id: Option<NodeId>,
    pub points: Vec<SeriesPoint>,
    /// Raw points in the range.
    pub total_points: u64,
    pub downsampled: bool,
    /// Highest metric `seq` included: append SSE points newer than it.
    pub last_seq: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SeriesSet {
    pub series: Vec<Series>,
}

/// A line of the activity feed (`GET /v1/activity`, paged, newest first).
/// The app writes the sentence from `kind` and the fields, in its language.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ActivityItem {
    pub seq: u64,
    pub t: i64,
    /// `node_enrolled`, `node_state`, `node_revoked`, `run_created`,
    /// `run_state`, `round_completed`, `member_joined`, `member_left`,
    /// `promoted`, `dataset_created`, `version_created`.
    pub kind: String,
    pub run_id: Option<RunId>,
    pub node_id: Option<NodeId>,
    /// Display names at the time, so the feed reads without lookups.
    pub run_name: Option<String>,
    pub node_name: Option<String>,
    /// Kind-specific values (`round`, `state`, `duration_ms`, `holdout_loss`…).
    pub data: serde_json::Value,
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
    /// Language model: continue `prompt` (sampling with `temperature` and
    /// `top_k`; temperature 0 = greedy).
    Generate {
        prompt: String,
        max_tokens: u32,
        temperature: f64,
        top_k: u32,
        #[serde(default)]
        seed: u64,
    },
    /// Language model: perplexity of a text.
    Perplexity { text: String },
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
    Neighbors {
        round: u32,
        items: Vec<Scored>,
    },
    Similarity {
        round: u32,
        score: f64,
    },
    Project {
        round: u32,
        points: Vec<Point2>,
    },
    Classify {
        round: u32,
        labels: Vec<Scored>,
    },
    Generate {
        round: u32,
        text: String,
        tokens: u32,
        tokens_per_sec: f64,
    },
    Perplexity {
        round: u32,
        value: f64,
        tokens: u32,
    },
}

// ───────────────────────────── events ─────────────────────────────

/// Server-sent events of `GET /v1/events`: the SSE `event:` is the `type`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)] // a wire type, built once per event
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
    /// A new line of the activity feed.
    Activity {
        item: ActivityItem,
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
    #[serde(default)]
    pub engines: Vec<EngineInfo>,
}

/// `POST /v1/agent/engines`: the engines changed (e.g. after `setup-torch`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AgentEngines {
    pub engines: Vec<EngineInfo>,
    pub calibration: Option<Calibration>,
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
    /// The engine this member trains with for this unit.
    #[serde(default = "native")]
    pub engine: EngineKind,
    /// Device id for the engine (`cuda:0`, `mps`, `cpu`).
    #[serde(default)]
    pub device: Option<String>,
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
    /// How long the agent spent training the unit, start-up included.
    pub duration_ms: u64,
    #[serde(default = "native")]
    pub engine: EngineKind,
    #[serde(default)]
    pub device: Option<String>,
    /// Language models: tokens trained on (`examples × seq_len`).
    #[serde(default)]
    pub tokens: Option<u64>,
    /// How long the steps took (ms), without what the unit spent before its
    /// first step (inputs, starting the engine, the first step's device
    /// warm-up): its pace × its steps. The control's speeds divide by it
    /// (`duration_ms` when absent: agents before it).
    #[serde(default)]
    pub train_ms: Option<u64>,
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
            input: None,
            layers: vec![
                Layer::Embedding {
                    dim: 64,
                    scale_by_sqrt_dim: false,
                },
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
    fn a_schema_1_spec_still_parses() {
        let spec: ArchitectureSpec = serde_json::from_str(
            r#"{"schema":1,"name":"w","task":"embedding_sgns","layers":[{"type":"embedding","dim":32}]}"#,
        )
        .unwrap();
        assert_eq!(spec.input, None);
        assert_eq!(
            spec.layers[0],
            Layer::Embedding {
                dim: 32,
                scale_by_sqrt_dim: false
            }
        );
    }

    #[test]
    fn a_decoder_round_trips() {
        let spec = ArchitectureSpec {
            schema: 2,
            name: "tiny llama".into(),
            task: Task::CausalLm,
            input: Some(InputSpec::Tokens { max_len: 256 }),
            layers: vec![
                Layer::Embedding {
                    dim: 128,
                    scale_by_sqrt_dim: false,
                },
                Layer::Repeat {
                    count: 4,
                    layers: vec![
                        Layer::Residual {
                            layers: vec![
                                Layer::Norm {
                                    kind: NormKind::Rms,
                                    eps: 1e-5,
                                },
                                Layer::Attention {
                                    heads: 4,
                                    kv_heads: 2,
                                    head_dim: None,
                                    causal: true,
                                    rope: Some(Rope { theta: 10000.0 }),
                                    qk_norm: false,
                                    bias: false,
                                    window: None,
                                    window_ahead: None,
                                },
                            ],
                        },
                        Layer::Residual {
                            layers: vec![
                                Layer::Norm {
                                    kind: NormKind::Rms,
                                    eps: 1e-5,
                                },
                                Layer::Mlp {
                                    hidden: 384,
                                    activation: MlpActivation::Swiglu,
                                    bias: false,
                                },
                            ],
                        },
                    ],
                },
                Layer::Norm {
                    kind: NormKind::Rms,
                    eps: 1e-5,
                },
                Layer::LmHead {
                    tie_embeddings: true,
                },
            ],
        };
        let json = serde_json::to_value(&spec).unwrap();
        assert_eq!(json["input"]["type"], "tokens");
        assert_eq!(json["layers"][1]["type"], "repeat");
        assert_eq!(
            json["layers"][1]["layers"][0]["layers"][1]["type"],
            "attention"
        );
        let back: ArchitectureSpec = serde_json::from_value(json).unwrap();
        assert_eq!(back, spec);
    }

    #[test]
    fn an_old_recipe_gets_the_new_defaults() {
        let mut v = serde_json::to_value(defaults::recipe(Task::Classifier)).unwrap();
        for k in ["tokenizer", "engine", "precision", "grad_clip", "lm"] {
            v.as_object_mut().unwrap().remove(k);
        }
        let r: Recipe = serde_json::from_value(v).unwrap();
        assert_eq!(r.engine, EngineChoice::Auto);
        assert_eq!(r.tokenizer.kind, TokenizerKind::Word);
        assert_eq!(r.grad_clip, 1.0);
        assert!(r.lm.is_none());
    }

    #[test]
    fn pages_serialize_flat() {
        let p = Page {
            items: vec![1, 2],
            next_cursor: Some("c".into()),
            total: None,
        };
        let v = serde_json::to_value(&p).unwrap();
        assert_eq!(v["items"][1], 2);
        assert_eq!(v["next_cursor"], "c");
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
