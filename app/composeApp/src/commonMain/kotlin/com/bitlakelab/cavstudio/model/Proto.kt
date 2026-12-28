package com.bitlakelab.cavstudio.model

import kotlinx.serialization.EncodeDefault
import kotlinx.serialization.KSerializer
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.descriptors.buildClassSerialDescriptor
import kotlinx.serialization.encoding.Decoder
import kotlinx.serialization.encoding.Encoder
import kotlinx.serialization.json.JsonClassDiscriminator
import kotlinx.serialization.json.JsonDecoder
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonEncoder
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

/*
 * The control plane's contract, mirrored from rust/crates/cav-studio-proto (the source of truth).
 * JSON property names are snake_case through [StudioJson]'s naming strategy; tagged enums use the
 * same tag names as serde. Rust u32 → Int, u64 / i64 → Long, f32 → Float, f64 → Double.
 */

const val API_MAJOR = "2"
const val DEFAULT_PORT = 7700

typealias NodeId = String
typealias RunId = String
typealias DatasetId = String
typealias VersionId = String
typealias ArchitectureId = String
typealias WorkId = String

// ───────────────────────────── status ─────────────────────────────

@Serializable
data class Status(
    val apiVersion: String,
    val controlVersion: String,
    val startedAt: Long,
    val serverUrls: List<String> = emptyList(),
    val nodesOnline: Int,
    val runsActive: Int,
)

@Serializable
data class ApiError(val code: String, val message: String)

/**
 * One page of a list. Every list endpoint answers a page and takes `limit` (default 50, at most
 * 500), `cursor` (the previous page's [nextCursor], opaque) and `q`, plus its own filters. Lists
 * are never returned whole: they may hold billions of rows.
 */
@Serializable
data class Page<T>(
    val items: List<T> = emptyList(),
    /** `null` on the last page. */
    val nextCursor: String? = null,
    /** Matching rows when the control can count them cheaply, else `null`. */
    val total: Long? = null,
)

// ───────────────────────────── nodes ─────────────────────────────

@Serializable
data class Gpu(val name: String, val vendor: String, val memBytes: Long? = null)

@Serializable
data class Hardware(
    val os: String,
    val arch: String,
    val hostname: String,
    val cpus: Int,
    val memTotalBytes: Long,
    val gpus: List<Gpu> = emptyList(),
    val container: Boolean = false,
)

/** A training engine an agent can run. */
@Serializable
enum class EngineKind {
    /** The Rust engine (candle, CPU). Every agent has it. */
    @SerialName("native") Native,

    /** PyTorch in a worker process the agent drives (CUDA, ROCm, MPS or CPU). */
    @SerialName("pytorch") Pytorch,
}

@Serializable
enum class DeviceKind {
    @SerialName("cpu") Cpu,
    @SerialName("cuda") Cuda,
    @SerialName("rocm") Rocm,
    @SerialName("mps") Mps,
    @SerialName("xpu") Xpu,
}

@Serializable
data class Device(
    val kind: DeviceKind,
    /** `cuda:0`, `mps`, `cpu`…: what the engine is told to use. */
    val id: String,
    val name: String,
    val memBytes: Long? = null,
    /** Measured dense matmul throughput in the engine's training precision. */
    val tflops: Double? = null,
)

@Serializable
data class EngineInfo(
    val kind: EngineKind,
    /** e.g. `candle 0.11.1`, `torch 2.15.0+cu128`. */
    val version: String,
    val devices: List<Device> = emptyList(),
)

@Serializable
data class Calibration(
    val cpuGflops: Double,
    /** Best accelerator throughput (TFLOPS) among the engines' devices, if any. */
    val acceleratorTflops: Double? = null,
    val downloadMbps: Double? = null,
    val latencyMs: Double? = null,
    val measuredAt: Long,
)

@Serializable
data class SystemSample(
    val cpuPct: Float,
    val memUsedBytes: Long,
    val memTotalBytes: Long,
    val load1: Float? = null,
    val t: Long,
)

@Serializable
enum class NodeState {
    @SerialName("online") Online,
    @SerialName("busy") Busy,
    @SerialName("draining") Draining,
    @SerialName("offline") Offline,
    @SerialName("revoked") Revoked,
}

@Serializable
data class NodeWork(val runId: RunId, val round: Int, val workId: WorkId)

@Serializable
data class Node(
    val id: NodeId,
    val name: String,
    val labels: List<String> = emptyList(),
    val state: NodeState,
    val hardware: Hardware,
    val calibration: Calibration? = null,
    val agentVersion: String,
    val enrolledAt: Long,
    val lastSeen: Long,
    val system: SystemSample? = null,
    val work: NodeWork? = null,
    /** Engines the agent can run. `native` is always there. */
    val engines: List<EngineInfo> = emptyList(),
)

@Serializable
data class UpdateNode(
    val name: String? = null,
    val labels: List<String>? = null,
    val drain: Boolean? = null,
)

// ─────────────────────────── enrollment ───────────────────────────

@Serializable
data class CreateEnrollCode(
    val labels: List<String> = emptyList(),
    val ttlSecs: Long? = null,
    val maxUses: Int? = null,
)

@Serializable
data class EnrollCode(
    val code: String,
    val labels: List<String> = emptyList(),
    val createdAt: Long,
    val expiresAt: Long,
    val maxUses: Int,
    val uses: Int,
    val usedBy: List<NodeId> = emptyList(),
) {
    /** The first 4 characters, which name the code in `DELETE /v1/enroll-codes/{prefix}`. */
    val prefix: String get() = code.take(4)
}

@Serializable
data class EnrollCodeCreated(
    val enroll: EnrollCode,
    val serverUrls: List<String> = emptyList(),
    val joinCommand: String,
    val dockerCommand: String,
)

// ─────────────────────────── architectures ───────────────────────────

@Serializable
enum class Task {
    @SerialName("embedding_sgns") EmbeddingSgns,
    @SerialName("embedding_contrastive") EmbeddingContrastive,
    @SerialName("classifier") Classifier,

    /** Next-token prediction: a language model. Data: text (or pairs to fine-tune). */
    @SerialName("causal_lm") CausalLm,

    /** Design and analysis only for now (no image data yet). */
    @SerialName("image_classifier") ImageClassifier,
    @SerialName("image_diffusion") ImageDiffusion,
    @SerialName("speech_to_text") SpeechToText;

    /** Tasks the engines can train today; the others are design and analysis only. */
    val trainable: Boolean get() = this == EmbeddingSgns || this == EmbeddingContrastive || this == Classifier || this == CausalLm

    companion object {
        val trainableTasks: List<Task> get() = entries.filter { it.trainable }
    }
}

/** Activation of an `activation` block. */
@Serializable
enum class ActivationFunction {
    @SerialName("relu") Relu,
    @SerialName("gelu") Gelu,
    @SerialName("tanh") Tanh,
    @SerialName("silu") Silu,
    @SerialName("sigmoid") Sigmoid,
}

/** Activation of an `mlp` / `moe` feed-forward; `swiglu`, `geglu` and `geglu_exact` are gated. */
@Serializable
enum class MlpActivation {
    @SerialName("gelu") Gelu,
    @SerialName("relu") Relu,
    @SerialName("silu") Silu,
    @SerialName("swiglu") Swiglu,
    @SerialName("geglu") Geglu,

    /** GeGLU with the exact (erf) GELU, as ModernBERT was trained. */
    @SerialName("geglu_exact") GegluExact,
}

@Serializable
enum class NormKind {
    @SerialName("layer") Layer,
    @SerialName("rms") Rms,
}

/** Rotary positions. */
@Serializable
data class Rope(val theta: Float)

@Serializable
enum class RnnCell {
    @SerialName("lstm") Lstm,
    @SerialName("gru") Gru,
}

@Serializable
enum class PoolKind {
    @SerialName("max") Max,
    @SerialName("avg") Avg,
}

@Serializable
enum class Norm2dKind {
    @SerialName("batch") Batch,
    @SerialName("group") Group,
}

/** One block of the visual editor. [Residual] and [Repeat] hold blocks of their own. */
@Serializable
@JsonClassDiscriminator("type")
sealed interface Layer {
    @Serializable @SerialName("embedding")
    data class Embedding(val dim: Int, val scaleBySqrtDim: Boolean = false) : Layer

    @Serializable @SerialName("positional_embedding")
    data class PositionalEmbedding(val maxLen: Int) : Layer

    @Serializable @SerialName("mean_pool")
    data object MeanPool : Layer

    /** The first token's vector: how BERT-style classifiers read the sequence. */
    @Serializable @SerialName("cls_pool")
    data object ClsPool : Layer

    /** `out = 0` in the last layer of a classifier means "number of labels". */
    @Serializable @SerialName("linear")
    data class Linear(val out: Int, val bias: Boolean = true) : Layer

    @Serializable @SerialName("activation")
    data class Activation(val function: ActivationFunction) : Layer

    @Serializable @SerialName("layer_norm")
    data object LayerNorm : Layer

    @Serializable @SerialName("norm")
    data class Norm(val kind: NormKind, val eps: Float = 1e-5f) : Layer

    @Serializable @SerialName("dropout")
    data class Dropout(val p: Float) : Layer

    @Serializable @SerialName("l2_normalize")
    data object L2Normalize : Layer

    @Serializable @SerialName("attention")
    data class Attention(
        val heads: Int,
        val kvHeads: Int,
        val headDim: Int? = null,
        val causal: Boolean = true,
        val rope: Rope? = null,
        val qkNorm: Boolean = false,
        val bias: Boolean = false,
        val window: Int? = null,
        /** Tokens seen after the own one inside [window] (an encoder's local attention); left out when null. */
        @EncodeDefault(EncodeDefault.Mode.NEVER) val windowAhead: Int? = null,
    ) : Layer

    @Serializable @SerialName("mlp")
    data class Mlp(val hidden: Int, val activation: MlpActivation, val bias: Boolean = false) : Layer

    @Serializable @SerialName("moe")
    data class Moe(val experts: Int, val topK: Int, val hidden: Int, val activation: MlpActivation, val sharedExperts: Int = 0) : Layer

    @Serializable @SerialName("recurrent")
    data class Recurrent(val cell: RnnCell, val hidden: Int) : Layer

    @Serializable @SerialName("ssm")
    data class Ssm(val state: Int, val conv: Int, val expand: Int) : Layer

    /** `x + f(x)`, `f` being [layers] in order. */
    @Serializable @SerialName("residual")
    data class Residual(val layers: List<Layer>) : Layer

    /** [layers], [count] times, each repetition with its own weights. */
    @Serializable @SerialName("repeat")
    data class Repeat(val count: Int, val layers: List<Layer>) : Layer

    @Serializable @SerialName("lm_head")
    data class LmHead(val tieEmbeddings: Boolean = false) : Layer

    @Serializable @SerialName("patch_embed")
    data class PatchEmbed(val patch: Int, val dim: Int) : Layer

    @Serializable @SerialName("conv2d")
    data class Conv2d(val out: Int, val kernel: Int, val stride: Int = 1, val padding: Int? = null, val bias: Boolean = true) : Layer

    @Serializable @SerialName("conv1d")
    data class Conv1d(val out: Int, val kernel: Int, val stride: Int = 1, val padding: Int? = null, val bias: Boolean = true) : Layer

    @Serializable @SerialName("norm2d")
    data class Norm2d(val kind: Norm2dKind, val groups: Int? = null) : Layer

    @Serializable @SerialName("pool2d")
    data class Pool2d(val kind: PoolKind, val kernel: Int, val stride: Int? = null) : Layer

    @Serializable @SerialName("global_pool")
    data object GlobalPool : Layer

    @Serializable @SerialName("flatten")
    data object Flatten : Layer

    @Serializable @SerialName("upsample")
    data class Upsample(val factor: Int) : Layer

    @Serializable @SerialName("u_net")
    data class UNet(val channels: Int, val levels: Int, val blocksPerLevel: Int, val attentionLevels: List<Int> = emptyList()) : Layer
}

/** The blocks a group holds; empty for plain blocks. */
val Layer.children: List<Layer>
    get() = when (this) {
        is Layer.Residual -> layers
        is Layer.Repeat -> layers
        else -> emptyList()
    }

val Layer.isGroup: Boolean get() = this is Layer.Residual || this is Layer.Repeat

/** What goes into the first layer. */
@Serializable
@JsonClassDiscriminator("type")
sealed interface InputSpec {
    @Serializable @SerialName("tokens")
    data class Tokens(val maxLen: Int) : InputSpec

    @Serializable @SerialName("image")
    data class Image(val channels: Int, val height: Int, val width: Int) : InputSpec

    /** Log-mel spectrogram. */
    @Serializable @SerialName("audio")
    data class Audio(val mels: Int, val frames: Int) : InputSpec
}

@Serializable
data class ArchitectureSpec(
    /** 1 (flat blocks) or 2 (nested blocks, inputs, transformer layers). */
    val schema: Int = 1,
    val name: String,
    val task: Task,
    val input: InputSpec? = null,
    val layers: List<Layer>,
)

@Serializable
data class Architecture(
    val id: ArchitectureId,
    val name: String,
    val spec: ArchitectureSpec,
    val createdAt: Long,
    /** `template:<id>`, `user`, `import`, or `fork:<architecture id>`. */
    val source: String,
    /** Total parameters at the vocabulary of the analysis. */
    val params: Long? = null,
)

@Serializable
data class CreateArchitecture(val name: String, val spec: ArchitectureSpec, val source: String? = null)

// ───────────────────────────── pretrained bases ─────────────────────────────

/** Where the control reads a pretrained model from. */
@Serializable
@JsonClassDiscriminator("type")
sealed interface BaseSource {
    /** A folder of the control's machine in Hugging Face format (config, tokenizer and weights). */
    @Serializable @SerialName("path")
    data class Path(val path: String) : BaseSource
}

@Serializable
data class CreateBase(val name: String, val source: BaseSource)

/** A pretrained model runs can start from. */
@Serializable
data class PretrainedBase(
    val id: String,
    val name: String,
    val createdAt: Long,
    val source: BaseSource,
    /** `modernbert`, `xlm-roberta`, `llama`… */
    val modelType: String,
    /** Its architecture for every task it can start, its own first. */
    val specs: List<ArchitectureSpec>,
    val vocabSize: Int,
    val params: Long,
    /** Most tokens it reads per text. */
    val maxLen: Int,
    val bytes: Long,
    /** Labels of its classification head, when it has one. */
    val labels: List<String> = emptyList(),
)

/** A base as a run remembers it. */
@Serializable
data class BaseRef(val id: String, val name: String)

/** Families of the template catalog. */
@Serializable
enum class TemplateFamily {
    @SerialName("embedding") Embedding,
    @SerialName("classifier") Classifier,
    @SerialName("llm") Llm,
    @SerialName("moe") Moe,
    @SerialName("ssm") Ssm,
    @SerialName("encoder") Encoder,
    @SerialName("vision") Vision,
    @SerialName("audio") Audio,
    @SerialName("diffusion") Diffusion,
}

/** A ready-made architecture with its recipes, in the language of the request. */
@Serializable
data class Template(
    val id: String,
    val title: String,
    val description: String,
    val family: TemplateFamily,
    /** Short facts for chips and search: `rope`, `gqa`, `swiglu`, `tied`, `≈15M`… */
    val tags: List<String> = emptyList(),
    /** Parameters at [referenceVocab]. */
    val params: Long,
    val referenceVocab: Int,
    /** Engines that can train it today; empty = design and analysis only. */
    val trainableWith: List<EngineKind> = emptyList(),
    val spec: ArchitectureSpec,
    /** The data it trains on; `null` for design-only templates. */
    val datasetKind: DatasetKind? = null,
    val presets: Map<String, Recipe> = emptyMap(),
)

@Serializable
data class AnalyzeRequest(
    val spec: ArchitectureSpec,
    val vocabSize: Int,
    val numLabels: Int? = null,
    val recipe: Recipe? = null,
)

@Serializable
data class LayerAnalysis(
    val index: Int,
    /** Position in the tree, e.g. `2`, `2.r0.1` (layer 2, repetition 0, inner layer 1). */
    val path: String = "",
    /** Nesting depth (0 = top level). */
    val depth: Int = 0,
    val kind: String,
    val params: Long,
    val outputShape: String,
)

@Serializable
data class Analysis(
    val valid: Boolean,
    val errors: List<String> = emptyList(),
    val params: Long,
    /** Parameters a token actually uses (differs from [params] with experts). */
    val activeParams: Long = 0,
    val layers: List<LayerAnalysis> = emptyList(),
    val flopsPerExample: Long,
    val trainMemoryBytes: Long,
    /** `causal_lm`: KV cache per token at inference, f16. */
    val kvCacheBytesPerToken: Long? = null,
    /** `causal_lm`: compute-optimal training tokens (≈ 20 × params). */
    val suggestedTokens: Long? = null,
    /** Engines that can train this spec; empty = design and analysis only. */
    val trainableWith: List<EngineKind> = emptyList(),
    val warnings: List<String> = emptyList(),
)

// ───────────────────────────── datasets ─────────────────────────────

@Serializable
enum class DatasetKind {
    @SerialName("text") Text,
    @SerialName("pairs") Pairs,
    @SerialName("labeled") Labeled,
}

/** How plain text becomes records. */
@Serializable
enum class TextSplit {
    /** One record per non-empty line. */
    @SerialName("lines") Lines,

    /** One record per block separated by blank lines (prose, LLM pretraining). */
    @SerialName("paragraphs") Paragraphs,

    /** One record per file. */
    @SerialName("document") Document,
}

@Serializable
data class SourceFile(val name: String, val text: String)

@Serializable
@JsonClassDiscriminator("type")
sealed interface DatasetSource {
    @Serializable @SerialName("text")
    data class Text(val text: String, val split: TextSplit = TextSplit.Lines) : DatasetSource

    /** Several files (`.txt`, `.md` split by [split]; `.jsonl` read as records). */
    @Serializable @SerialName("files")
    data class Files(val files: List<SourceFile>, val split: TextSplit = TextSplit.Lines) : DatasetSource

    /** A file or directory on the control's machine (a local control: no upload, any size). */
    @Serializable @SerialName("path")
    data class Path(val path: String, val split: TextSplit = TextSplit.Lines) : DatasetSource

    @Serializable @SerialName("jsonl")
    data class Jsonl(val jsonl: String) : DatasetSource

    @Serializable @SerialName("synthetic")
    data class Synthetic(val generator: String, val records: Int, val seed: Long) : DatasetSource
}

/** A transformation that makes a new version (a "permutation") of a dataset. */
@Serializable
@JsonClassDiscriminator("op")
sealed interface DatasetOp {
    @Serializable @SerialName("subsample")
    data class Subsample(val fraction: Double, val seed: Long) : DatasetOp

    @Serializable @SerialName("shuffle")
    data class Shuffle(val seed: Long) : DatasetOp

    @Serializable @SerialName("filter")
    data class Filter(val contains: String? = null, val regex: String? = null, val exclude: Boolean = false) : DatasetOp

    @Serializable @SerialName("dedup")
    data object Dedup : DatasetOp

    @Serializable @SerialName("lowercase")
    data object Lowercase : DatasetOp

    @Serializable @SerialName("holdout")
    data class Holdout(val fraction: Double, val seed: Long) : DatasetOp

    @Serializable @SerialName("word_dropout")
    data class WordDropout(val p: Double, val copies: Int, val seed: Long) : DatasetOp
}

@Serializable
data class DatasetStats(
    val records: Long,
    val trainRecords: Long,
    val holdoutRecords: Long,
    val tokens: Long,
    val distinctWords: Long,
    val bytes: Long,
)

@Serializable
data class DatasetVersion(
    val id: VersionId,
    val datasetId: DatasetId,
    val parent: VersionId? = null,
    val label: String,
    val ops: List<DatasetOp> = emptyList(),
    val stats: DatasetStats,
    val holdoutFraction: Double,
    val hasCategories: Boolean = false,
    val createdAt: Long,
)

@Serializable
data class Dataset(
    val id: DatasetId,
    val name: String,
    val kind: DatasetKind,
    val createdAt: Long,
    /** Versions are listed by `GET /v1/datasets/{id}/versions` (paged). */
    val versionCount: Int = 0,
    val latest: DatasetVersion? = null,
    val first: DatasetVersion? = null,
)

@Serializable
data class CreateDataset(val name: String, val kind: DatasetKind, val source: DatasetSource)

@Serializable
data class CreateVersion(val from: VersionId, val ops: List<DatasetOp>, val label: String? = null)

@Serializable
data class DatasetPreview(
    val version: VersionId,
    /** One page of records, each with its split and its index in the version. */
    val records: List<PreviewRecord> = emptyList(),
    val nextCursor: String? = null,
    val total: Long? = null,
    val categories: Map<String, String> = emptyMap(),
)

@Serializable
data class PreviewRecord(val index: Long = 0, val record: JsonElement, val holdout: Boolean)

// ───────────────────────────── recipes ─────────────────────────────

@Serializable
@JsonClassDiscriminator("kind")
sealed interface Schedule {
    @Serializable @SerialName("constant")
    data object Constant : Schedule

    /** Cosine from the peak to 10 % of it over all rounds. */
    @Serializable @SerialName("cosine")
    data object Cosine : Schedule

    /** Warmup–stable–decay: linear decay to 0 over the last `decayFraction` of rounds. */
    @Serializable @SerialName("wsd")
    data class Wsd(val decayFraction: Double) : Schedule
}

@Serializable
data class OuterOptimizer(val lr: Double, val momentum: Double, val nesterov: Boolean)

@Serializable
data class SgnsParams(val window: Int, val negatives: Int, val subsampleT: Double)

@Serializable
data class ContrastiveParams(val temperature: Double)

@Serializable
data class VocabParams(val minCount: Int, val maxSize: Int)

@Serializable
enum class TokenizerKind {
    /** Lowercased words. Embeddings and classifiers. */
    @SerialName("word") Word,
    @SerialName("char") Char,

    /** Byte-level BPE trained on the training split up to `vocab_size`. Language models. */
    @SerialName("byte_bpe") ByteBpe,

    /** The tokenizer of a pretrained base, which comes with its weights. Set by the control. */
    @SerialName("pretrained") Pretrained,
}

@Serializable
data class TokenizerSpec(val kind: TokenizerKind = TokenizerKind.Word, val vocabSize: Int = 4096)

/** Which engine trains: `auto` picks PyTorch per member when it has a GPU, else native. */
@Serializable
enum class EngineChoice {
    @SerialName("auto") Auto,
    @SerialName("native") Native,
    @SerialName("pytorch") Pytorch,
}

/** Training precision of the PyTorch engine (native always computes f32). */
@Serializable
enum class Precision {
    @SerialName("fp32") Fp32,
    @SerialName("bf16") Bf16,
    @SerialName("fp16") Fp16,
}

@Serializable
data class LmParams(val seqLen: Int)

@Serializable
enum class Balance {
    @SerialName("equal") Equal,
    @SerialName("by_speed") BySpeed,
}

@Serializable
data class Recipe(
    val seed: Long,
    val rounds: Int,
    val innerSteps: Int,
    val globalBatch: Int,
    val innerLr: Double,
    val weightDecay: Double,
    val schedule: Schedule,
    val warmupRounds: Int,
    val outer: OuterOptimizer,
    val sgns: SgnsParams? = null,
    val contrastive: ContrastiveParams? = null,
    val vocab: VocabParams,
    val evalEveryRounds: Int,
    val roundTimeoutSecs: Int,
    val minNodes: Int,
    val balance: Balance,
    val tokenizer: TokenizerSpec = TokenizerSpec(),
    val engine: EngineChoice = EngineChoice.Auto,
    val precision: Precision = Precision.Fp32,
    /** Global gradient-norm clip of the inner optimizer; 0 disables it. */
    val gradClip: Double = 1.0,
    /** Required for `causal_lm`. */
    val lm: LmParams? = null,
    /** How a round's results are checked and joined before the outer step. */
    val aggregation: Aggregation = Aggregation(),
    /** What the best round is chosen by. */
    val selection: Selection = Selection(),
)

/** The figure of an evaluation that rounds are compared by. */
@Serializable
enum class BestBy {
    /** Neighbor accuracy, else accuracy, else the held-out loss; only the loss for language models. */
    @SerialName("auto") Auto,
    @SerialName("loss") Loss,

    /** This one and those below: classifiers only. */
    @SerialName("accuracy") Accuracy,
    @SerialName("f1") F1,

    /** Needs [Selection.positive], and records with a `query` or a `group`. */
    @SerialName("top_k") TopK,
}

/** How the best round is chosen, and what a classifier is measured for besides its accuracy. */
@Serializable
data class Selection(
    val bestBy: BestBy = BestBy.Auto,
    /** The label that is looked for: `f1` is that label's, and `top_k` is measured. */
    val positive: String? = null,
    /** How many records of a list are taken in [EvalReport.topK]. */
    val topK: Int = 5,
)

// ───────────────────────────── aggregation ─────────────────────────────

/** What each member's result weighs in the average of a round. */
@Serializable
enum class Weighting {
    /** By the examples the member trained on in the round. */
    @SerialName("examples") Examples,

    /** Every accepted member weighs the same. */
    @SerialName("uniform") Uniform,
}

/** How the accepted results become the one the outer optimizer steps toward. */
@Serializable
@JsonClassDiscriminator("kind")
sealed interface CombineRule {
    /** The weighted mean. */
    @Serializable @SerialName("mean")
    data object Mean : CombineRule

    /** The median of each coordinate (ignores the weights). */
    @Serializable @SerialName("median")
    data object Median : CombineRule

    /** The mean of each coordinate without its [trim] largest and [trim] smallest values. */
    @Serializable @SerialName("trimmed_mean")
    data class TrimmedMean(val trim: Int) : CombineRule
}

/**
 * How a round's results are checked and joined. The default is what a run did before it existed:
 * every finite result of the right shape, weighted by its examples, averaged.
 */
@Serializable
data class Aggregation(
    val weighting: Weighting = Weighting.Examples,
    /** The most one member may weigh, in (0, 1]; `null`: no bound. */
    val maxWeight: Double? = null,
    val rule: CombineRule = CombineRule.Mean,
    /** Accepted results a round needs to change the model. */
    val quorum: Int = 1,
    /** A result farther from the round's start than this many times the median distance is left out; 0 = off. */
    val maxDistanceRatio: Double = 0.0,
) {
    val isDefault: Boolean get() = this == Aggregation()
}

/** Why a member's result was left out of a round. */
@Serializable
enum class Rejection {
    /** Not the model's tensors, or not their shapes. */
    @SerialName("shape") Shape,

    /** A value that is not finite. */
    @SerialName("not_finite") NotFinite,

    /** It moved too far from the round's start (`max_distance_ratio`). */
    @SerialName("too_far") TooFar,
}

// ───────────────────────────── runs ─────────────────────────────

@Serializable
enum class RunState {
    @SerialName("queued") Queued,
    @SerialName("running") Running,
    @SerialName("paused") Paused,
    @SerialName("completed") Completed,
    @SerialName("failed") Failed,
    @SerialName("stopped") Stopped;

    val active: Boolean get() = this == Queued || this == Running || this == Paused
}

@Serializable
@JsonClassDiscriminator("type")
sealed interface ArchitectureRef {
    @Serializable @SerialName("saved")
    data class Saved(val id: ArchitectureId) : ArchitectureRef

    @Serializable @SerialName("template")
    data class Template(val id: String) : ArchitectureRef

    @Serializable @SerialName("inline")
    data class Inline(val spec: ArchitectureSpec) : ArchitectureRef

    /** A pretrained base with the head of [task] (by default, its own), reading up to [maxLen] tokens. */
    @Serializable @SerialName("pretrained")
    data class Pretrained(val id: String, val task: Task? = null, val maxLen: Int? = null) : ArchitectureRef

    /** The parent run's architecture, with the head of [task] when it is another one. */
    @Serializable @SerialName("parent")
    data class Parent(val task: Task? = null) : ArchitectureRef
}

@Serializable
data class NodeSelection(
    val ids: List<NodeId> = emptyList(),
    val auto: Boolean = false,
    val max: Int? = null,
)

@Serializable
data class ParentRef(
    val runId: RunId,
    val round: Int,
    /** Keep the body and start the output layers anew: for another task or other labels. */
    @EncodeDefault(EncodeDefault.Mode.NEVER) val resetHead: Boolean = false,
)

@Serializable
data class CreateRun(
    val name: String,
    val datasetVersion: VersionId,
    val architecture: ArchitectureRef,
    val recipe: Recipe,
    val nodes: NodeSelection = NodeSelection(),
    val parent: ParentRef? = null,
    val hypothesis: String? = null,
)

@Serializable
enum class Pending {
    @SerialName("join") Join,
    @SerialName("leave") Leave,
}

@Serializable
data class Member(
    val nodeId: NodeId,
    val joinedRound: Int,
    val leftRound: Int? = null,
    val pending: Pending? = null,
)

@Serializable
data class EvalReport(
    val round: Int,
    val holdoutLoss: Double,
    val neighborAccuracy: Double? = null,
    val accuracy: Double? = null,
    /** Classifiers: F1 of the label looked for, or the mean F1 of the labels. */
    val f1: Double? = null,
    /** Classifiers that rank: share of the lists with all their positives in the first [Selection.topK]. */
    val topK: Double? = null,
    /** Language models: exp(held-out loss per token). */
    val perplexity: Double? = null,
)

@Serializable
data class Run(
    val id: RunId,
    val name: String,
    val state: RunState,
    val createdAt: Long,
    val startedAt: Long? = null,
    val finishedAt: Long? = null,
    val datasetVersion: VersionId,
    val architecture: ArchitectureSpec,
    val architectureId: ArchitectureId? = null,
    val recipe: Recipe,
    val members: List<Member> = emptyList(),
    /** Rounds completed. */
    val round: Int,
    val parent: ParentRef? = null,
    val hypothesis: String? = null,
    val champion: Int? = null,
    val best: EvalReport? = null,
    val lastEval: EvalReport? = null,
    val vocabSize: Int? = null,
    val params: Long? = null,
    val error: String? = null,
    /** The pretrained base it started from, if any (it may be gone by now). */
    val base: BaseRef? = null,
)

@Serializable
data class MembershipChange(
    val add: List<NodeId> = emptyList(),
    val remove: List<NodeId> = emptyList(),
)

@Serializable
enum class MemberOutcome {
    @SerialName("done") Done,
    @SerialName("failed") Failed,
    @SerialName("timeout") Timeout,
    @SerialName("dropped") Dropped,
}

@Serializable
data class RoundMember(
    val nodeId: NodeId,
    val outcome: MemberOutcome,
    val examples: Long,
    val steps: Int,
    val batch: Int,
    val finalLoss: Double? = null,
    val durationMs: Long,
    val uploadBytes: Long,
    val examplesPerSec: Double,
    val engine: EngineKind = EngineKind.Native,
    /** The device id the engine used (`cpu`, `cuda:0`, `mps`). */
    val device: String? = null,
    /** Language models: tokens per second. */
    val tokensPerSec: Double? = null,
    /** Its share of the round's average; 0 when its result was left out, `null` without a result. */
    val weight: Double? = null,
    /** `‖θₖ − θ̄‖ / ‖θ̄‖`: how far its result was from the weighted mean of the accepted ones. */
    val drift: Double? = null,
    /** Why its result was left out of the average, when it was. */
    val rejected: Rejection? = null,
    /** How long its steps took (ms), without the unit's start-up; the speeds divide by it when present. */
    val trainMs: Long? = null,
)

@Serializable
data class RoundRecord(
    val round: Int,
    val startedAt: Long,
    val endedAt: Long,
    val members: List<RoundMember> = emptyList(),
    val trainLoss: Double? = null,
    val eval: EvalReport? = null,
    val outerUpdateNorm: Double,
    val innerLr: Double,
)

@Serializable
data class Checkpoint(
    val round: Int,
    val createdAt: Long,
    val bytes: Long,
    val eval: EvalReport? = null,
)

@Serializable
data class Promote(val round: Int? = null)

/** One value of one series. `nodeId = null` is a run-wide value (eval, round). */
@Serializable
data class MetricPoint(
    val seq: Long,
    val runId: RunId,
    val nodeId: NodeId? = null,
    val round: Int,
    /** Global step: `(round − 1) × inner_steps + local step` (rounds start at 1). */
    val step: Long,
    val name: String,
    val value: Double,
    val t: Long,
)

@Serializable
data class MetricsPage(val points: List<MetricPoint> = emptyList(), val nextSeq: Long)

/**
 * One point of a series as charts draw it. Downsampled, a point stands for a bucket of steps:
 * [value] is its mean, [min]/[max] its extremes, [step] its last step.
 */
@Serializable
data class SeriesPoint(val step: Long, val value: Double, val min: Double, val max: Double)

/** `GET /v1/runs/{id}/series`: at most `max_points` per series, whatever the run's length. */
@Serializable
data class Series(
    val name: String,
    val nodeId: NodeId? = null,
    val points: List<SeriesPoint> = emptyList(),
    /** Raw points in the range. */
    val totalPoints: Long = 0,
    val downsampled: Boolean = false,
    /** Highest metric `seq` included: append SSE points newer than it. */
    val lastSeq: Long = 0,
)

@Serializable
data class SeriesSet(val series: List<Series> = emptyList())

/** A line of the activity feed (`GET /v1/activity`, newest first); the app writes the sentence. */
@Serializable
data class ActivityItem(
    val seq: Long,
    val t: Long,
    /**
     * `node_enrolled`, `node_state`, `node_revoked`, `run_created`, `run_state`, `round_completed`,
     * `round_short`, `member_joined`, `member_left`, `promoted`, `dataset_created`, `version_created`.
     */
    val kind: String,
    val runId: RunId? = null,
    val nodeId: NodeId? = null,
    val runName: String? = null,
    val nodeName: String? = null,
    /** Kind-specific values (`round`, `state`, `duration_ms`, `holdout_loss`…). */
    val data: JsonElement = JsonNull,
)

object MetricNames {
    const val TRAIN_LOSS = "train/loss"
    const val TRAIN_LR = "train/lr"
    const val TRAIN_EXAMPLES_PER_SEC = "train/examples_per_sec"
    const val ROUND_TRAIN_LOSS = "round/train_loss"
    const val ROUND_DURATION_MS = "round/duration_ms"
    const val ROUND_OUTER_UPDATE_NORM = "round/outer_update_norm"
    const val EVAL_HOLDOUT_LOSS = "eval/holdout_loss"
    const val EVAL_NEIGHBOR_ACCURACY = "eval/neighbor_accuracy"
    const val EVAL_ACCURACY = "eval/accuracy"
    const val EVAL_F1 = "eval/f1"
    const val EVAL_TOP_K = "eval/top_k"
    const val EVAL_PERPLEXITY = "eval/perplexity"
    const val TRAIN_TOKENS_PER_SEC = "train/tokens_per_sec"
    const val SYS_CPU_PCT = "sys/cpu_pct"
    const val SYS_MEM_USED_BYTES = "sys/mem_used_bytes"
}

// ───────────────────────────── inference ─────────────────────────────

@Serializable
@JsonClassDiscriminator("op")
sealed interface InferOp {
    @Serializable @SerialName("neighbors")
    data class Neighbors(val query: String, val k: Int) : InferOp

    @Serializable @SerialName("similarity")
    data class Similarity(val a: String, val b: String) : InferOp

    @Serializable @SerialName("project")
    data class Project(val words: List<String>? = null, val limit: Int) : InferOp

    @Serializable @SerialName("classify")
    data class Classify(val text: String) : InferOp

    /** Language model: continue [prompt]; temperature 0 = greedy. */
    @Serializable @SerialName("generate")
    data class Generate(val prompt: String, val maxTokens: Int, val temperature: Double, val topK: Int, val seed: Long = 0) : InferOp

    /** Language model: perplexity of a text. */
    @Serializable @SerialName("perplexity")
    data class Perplexity(val text: String) : InferOp
}

/** `{"round": …, "op": …, <op fields>}`: the op is flattened into the request (serde `flatten`). */
@Serializable(with = InferRequestSerializer::class)
data class InferRequest(val round: Int? = null, val op: InferOp)

object InferRequestSerializer : KSerializer<InferRequest> {
    override val descriptor: SerialDescriptor = buildClassSerialDescriptor("InferRequest")

    override fun serialize(encoder: Encoder, value: InferRequest) {
        val json = (encoder as JsonEncoder).json
        val op = json.encodeToJsonElement(InferOp.serializer(), value.op).jsonObject
        val round: JsonElement = value.round?.let { JsonPrimitive(it) } ?: JsonNull
        encoder.encodeJsonElement(JsonObject(mapOf("round" to round) + op))
    }

    override fun deserialize(decoder: Decoder): InferRequest {
        val input = decoder as JsonDecoder
        val obj = input.decodeJsonElement().jsonObject
        val round = obj["round"]?.takeUnless { it is JsonNull }?.jsonPrimitive?.int
        val op = input.json.decodeFromJsonElement(InferOp.serializer(), JsonObject(obj - "round"))
        return InferRequest(round, op)
    }
}

@Serializable
data class Scored(val item: String, val score: Double)

@Serializable
data class Point2(val item: String, val x: Double, val y: Double, val category: String? = null)

@Serializable
@JsonClassDiscriminator("op")
sealed interface InferResponse {
    val round: Int

    @Serializable @SerialName("neighbors")
    data class Neighbors(override val round: Int, val items: List<Scored>) : InferResponse

    @Serializable @SerialName("similarity")
    data class Similarity(override val round: Int, val score: Double) : InferResponse

    @Serializable @SerialName("project")
    data class Project(override val round: Int, val points: List<Point2>) : InferResponse

    @Serializable @SerialName("classify")
    data class Classify(override val round: Int, val labels: List<Scored>) : InferResponse

    @Serializable @SerialName("generate")
    data class Generate(override val round: Int, val text: String, val tokens: Int, val tokensPerSec: Double) : InferResponse

    @Serializable @SerialName("perplexity")
    data class Perplexity(override val round: Int, val value: Double, val tokens: Int) : InferResponse
}

// ───────────────────────────── events ─────────────────────────────

/** Server-sent events of `GET /v1/events`: the SSE `event:` is the `type`. */
@Serializable
@JsonClassDiscriminator("type")
sealed interface Event {
    @Serializable @SerialName("node_updated")
    data class NodeUpdated(val node: Node) : Event

    @Serializable @SerialName("node_removed")
    data class NodeRemoved(val nodeId: NodeId) : Event

    @Serializable @SerialName("run_updated")
    data class RunUpdated(val run: Run) : Event

    @Serializable @SerialName("round_completed")
    data class RoundCompleted(val runId: RunId, val round: RoundRecord) : Event

    @Serializable @SerialName("metrics")
    data class Metrics(val points: List<MetricPoint>) : Event

    @Serializable @SerialName("enroll_code_used")
    data class EnrollCodeUsed(val code: String, val nodeId: NodeId) : Event

    /** A new line of the activity feed. */
    @Serializable @SerialName("activity")
    data class Activity(val item: ActivityItem) : Event
}

// ─────────────────────────── agent protocol ───────────────────────────
// The app does not speak it; mirrored so the contract stays complete and checked.

@Serializable
data class EnrollRequest(
    val code: String,
    val name: String,
    val hardware: Hardware,
    val calibration: Calibration? = null,
    /** Labels given at join (`--labels`), added to the code's labels. */
    val labels: List<String> = emptyList(),
    val agentVersion: String,
    val engines: List<EngineInfo> = emptyList(),
)

/** `POST /v1/agent/engines`: the engines changed. */
@Serializable
data class AgentEngines(val engines: List<EngineInfo> = emptyList(), val calibration: Calibration? = null)

@Serializable
data class EnrollResponse(val nodeId: NodeId, val token: String, val heartbeatSecs: Int)

@Serializable
enum class AgentState {
    @SerialName("idle") Idle,
    @SerialName("working") Working,
}

@Serializable
data class Heartbeat(val state: AgentState, val system: SystemSample, val workId: WorkId? = null)

@Serializable
@JsonClassDiscriminator("command")
sealed interface AgentCommand {
    @Serializable @SerialName("drain")
    data object Drain : AgentCommand

    @Serializable @SerialName("undrain")
    data object Undrain : AgentCommand

    @Serializable @SerialName("abort")
    data class Abort(val workId: WorkId) : AgentCommand

    @Serializable @SerialName("recalibrate")
    data object Recalibrate : AgentCommand

    @Serializable @SerialName("revoked")
    data object Revoked : AgentCommand
}

@Serializable
data class HeartbeatResponse(val commands: List<AgentCommand> = emptyList())

@Serializable
data class Shard(val index: Int, val count: Int)

@Serializable
data class WorkUnit(
    val id: WorkId,
    val runId: RunId,
    val round: Int,
    val leaseSecs: Int,
    val architecture: ArchitectureSpec,
    val recipe: Recipe,
    val datasetVersion: VersionId,
    val vocabId: String,
    val shard: Shard,
    val steps: Int,
    val batch: Int,
    val lr: Double,
    val seed: Long,
    val globalStepBase: Long,
    val numLabels: Int? = null,
    val engine: EngineKind = EngineKind.Native,
    val device: String? = null,
)

@Serializable
data class StepPoint(val step: Int, val loss: Double, val lr: Double, val examplesPerSec: Double, val t: Long)

@Serializable
data class WorkMetrics(val points: List<StepPoint> = emptyList(), val system: SystemSample? = null)

@Serializable
data class WorkLeaseResponse(val keepGoing: Boolean)

@Serializable
data class WorkResultMeta(
    val examples: Long,
    val steps: Int,
    val finalLoss: Double,
    val durationMs: Long,
    val engine: EngineKind = EngineKind.Native,
    val device: String? = null,
    /** Language models: tokens trained on. */
    val tokens: Long? = null,
    /** How long the steps took (ms), without what came before the first one. */
    val trainMs: Long? = null,
)

@Serializable
data class WorkFailure(val error: String)
