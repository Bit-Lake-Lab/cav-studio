package com.bitlakelab.cavstudio.testing

import com.bitlakelab.cavstudio.model.BaseSource
import com.bitlakelab.cavstudio.model.PretrainedBase
import com.bitlakelab.cavstudio.model.ActivationFunction
import com.bitlakelab.cavstudio.model.ActivityItem
import com.bitlakelab.cavstudio.model.Architecture
import com.bitlakelab.cavstudio.model.ArchitectureSpec
import com.bitlakelab.cavstudio.model.Calibration
import com.bitlakelab.cavstudio.model.Checkpoint
import com.bitlakelab.cavstudio.model.Dataset
import com.bitlakelab.cavstudio.model.DatasetKind
import com.bitlakelab.cavstudio.model.DatasetOp
import com.bitlakelab.cavstudio.model.DatasetPreview
import com.bitlakelab.cavstudio.model.DatasetStats
import com.bitlakelab.cavstudio.model.DatasetVersion
import com.bitlakelab.cavstudio.model.Device
import com.bitlakelab.cavstudio.model.DeviceKind
import com.bitlakelab.cavstudio.model.EngineInfo
import com.bitlakelab.cavstudio.model.EngineKind
import com.bitlakelab.cavstudio.model.EvalReport
import com.bitlakelab.cavstudio.model.Gpu
import com.bitlakelab.cavstudio.model.Hardware
import com.bitlakelab.cavstudio.model.InputSpec
import com.bitlakelab.cavstudio.model.Layer
import com.bitlakelab.cavstudio.model.LmParams
import com.bitlakelab.cavstudio.model.Member
import com.bitlakelab.cavstudio.model.MemberOutcome
import com.bitlakelab.cavstudio.model.MetricNames
import com.bitlakelab.cavstudio.model.MetricPoint
import com.bitlakelab.cavstudio.model.MlpActivation
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.NodeWork
import com.bitlakelab.cavstudio.model.Norm2dKind
import com.bitlakelab.cavstudio.model.NormKind
import com.bitlakelab.cavstudio.model.ParentRef
import com.bitlakelab.cavstudio.model.Pending
import com.bitlakelab.cavstudio.model.PoolKind
import com.bitlakelab.cavstudio.model.Precision
import com.bitlakelab.cavstudio.model.PreviewRecord
import com.bitlakelab.cavstudio.model.Recipes
import com.bitlakelab.cavstudio.model.Rope
import com.bitlakelab.cavstudio.model.RoundMember
import com.bitlakelab.cavstudio.model.RoundRecord
import com.bitlakelab.cavstudio.model.Run
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.model.Status
import com.bitlakelab.cavstudio.model.SystemSample
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.model.Template
import com.bitlakelab.cavstudio.model.TemplateFamily
import com.bitlakelab.cavstudio.model.TokenizerKind
import com.bitlakelab.cavstudio.model.TokenizerSpec
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.sin

/** A believable fleet, catalog and runs for tests and screenshots. Deterministic. */
object Samples {
    const val T0 = 1_766_300_000_000L
    const val GiB = 1L shl 30

    /** "Now" in the samples: just after round 12 of the running run ended. */
    val NOW = T0 + 12 * ROUND_MS + 4_000

    private const val ROUND_MS: Long = 14_000

    fun hardware(host: String, os: String, arch: String, cpus: Int, memGiB: Long, gpus: List<Gpu> = emptyList(), container: Boolean = false) =
        Hardware(os, arch, host, cpus, memGiB * GiB, gpus, container)

    fun system(cpu: Float, memUsedGiB: Double, memTotalGiB: Long, t: Long = NOW) =
        SystemSample(cpu, (memUsedGiB * GiB).toLong(), memTotalGiB * GiB, 1.2f, t)

    private fun native(cpus: Int) = EngineInfo(EngineKind.Native, "0.2.0", listOf(Device(DeviceKind.Cpu, "cpu", "CPU · $cpus cores")))
    private fun pytorch(vararg devices: Device) = EngineInfo(EngineKind.Pytorch, "2.9.1", listOf(Device(DeviceKind.Cpu, "cpu", "CPU")) + devices)

    val rtx = Device(DeviceKind.Cuda, "cuda:0", "NVIDIA GeForce RTX 3060", 12 * GiB, 12.7)
    val m4 = Device(DeviceKind.Mps, "mps", "Apple M4 GPU", 16 * GiB, 4.3)

    val nodes: List<Node> = listOf(
        Node(
            "n_mbp", "mbp-estudio", listOf("local"), NodeState.Busy,
            hardware("mbp.local", "macos", "aarch64", 10, 32), Calibration(182.4, null, null, 0.4, T0),
            "0.2.0", T0 - 3_600_000, NOW - 1_000, system(71f, 18.2, 32), NodeWork("r_embed", 12, "w_123"),
            engines = listOf(native(10)),
        ),
        Node(
            "n_dock1", "docker-a", listOf("docker", "lab"), NodeState.Busy,
            hardware("2f6c1d0e9a1b", "linux", "x86_64", 4, 8, container = true), Calibration(61.8, null, 941.0, 1.2, T0),
            "0.2.0", T0 - 1_800_000, NOW - 2_000, system(88f, 3.1, 8), NodeWork("r_embed", 12, "w_124"),
            engines = listOf(native(4)),
        ),
        Node(
            "n_dock2", "docker-b", listOf("docker", "lab"), NodeState.Busy,
            hardware("7a1e4b2c3d4f", "linux", "x86_64", 4, 8, container = true), Calibration(37.5, null, 902.0, 1.4, T0),
            "0.2.0", T0 - 1_790_000, NOW - 1_500, system(97f, 3.4, 8), NodeWork("r_embed", 12, "w_125"),
            engines = listOf(native(4)),
        ),
        Node(
            "n_gpu", "lab-rtx3060", listOf("gpu", "lab", "pytorch"), NodeState.Busy,
            hardware("rtx-box", "linux", "x86_64", 16, 64, listOf(Gpu("NVIDIA GeForce RTX 3060", "nvidia", 12 * GiB))),
            Calibration(412.0, 12.7, 880.0, 2.1, T0), "0.2.0", T0 - 900_000, NOW - 3_000, system(34f, 21.0, 64), NodeWork("r_lm", 6, "w_201"),
            engines = listOf(native(16), pytorch(rtx)),
        ),
        Node(
            "n_mini", "mac-mini", listOf("lab"), NodeState.Busy,
            hardware("mini.local", "macos", "aarch64", 10, 16, listOf(Gpu("Apple M4", "apple", 16 * GiB))),
            Calibration(160.0, 4.3, 640.0, 0.9, T0), "0.2.0", T0 - 800_000, NOW - 2_000, system(58f, 9.5, 16), NodeWork("r_lm", 6, "w_202"),
            engines = listOf(native(10), pytorch(m4)),
        ),
        Node(
            "n_nuc", "nuc-salon", emptyList(), NodeState.Busy,
            hardware("nuc", "linux", "x86_64", 8, 32), Calibration(96.0, null, 410.0, 3.0, T0),
            "0.2.0", T0 - 700_000, NOW - 2_500, system(92f, 7.1, 32), NodeWork("r_lm", 6, "w_203"),
            engines = listOf(native(8)),
        ),
        Node(
            "n_old", "portatil-viejo", emptyList(), NodeState.Offline,
            hardware("old", "windows", "x86_64", 4, 8), Calibration(22.0, null, 95.0, 8.5, T0 - 86_400_000),
            "0.1.0", T0 - 86_400_000 * 3, T0 - 7_200_000,
        ),
    )

    /** [count] more nodes (`n_0000`…), for paging and bounds. */
    fun manyNodes(count: Int): List<Node> = (0 until count).map { i ->
        Node(
            "n_%04d".format(i), "worker-%04d".format(i), listOf(if (i % 3 == 0) "rack-a" else "rack-b"),
            if (i % 7 == 0) NodeState.Offline else NodeState.Online,
            hardware("w$i", "linux", "x86_64", 8, 16, container = i % 2 == 0), Calibration(50.0 + i % 40, null, null, 1.0, T0),
            "0.2.0", T0 - i * 1_000L, NOW - i * 10L, engines = listOf(native(8)),
        )
    }

    /** Ten minutes of samples every 5 s per node: a wave, busier for busy nodes. */
    val systemHistory: Map<String, List<SystemSample>> = nodes.filter { it.state != NodeState.Offline }.associate { n ->
        val base = when (n.state) { NodeState.Busy -> 70.0; else -> 5.0 }
        n.id to (0 until 120).map { i ->
            val wave = if (n.state == NodeState.Busy) 20 * sin(i / 6.0 + n.id.length) else 2 * sin(i / 4.0)
            SystemSample((base + wave + (i % 5)).coerceIn(0.0, 100.0).toFloat(), n.hardware.memTotalBytes / 3 + i * 1_000_000L, n.hardware.memTotalBytes, 1f, NOW - (120 - i) * 5_000L)
        }
    }

    // ───────────── catalog ─────────────

    val specSgns = ArchitectureSpec(name = "word2vec", task = Task.EmbeddingSgns, layers = listOf(Layer.Embedding(64)))
    val specEncoder = ArchitectureSpec(
        name = "sentence-encoder", task = Task.EmbeddingContrastive,
        layers = listOf(Layer.Embedding(64), Layer.MeanPool, Layer.Linear(64), Layer.Activation(ActivationFunction.Gelu), Layer.LayerNorm, Layer.L2Normalize),
    )
    val specClassifier = ArchitectureSpec(
        name = "classifier", task = Task.Classifier,
        layers = listOf(Layer.Embedding(64), Layer.MeanPool, Layer.Linear(64), Layer.Activation(ActivationFunction.Relu), Layer.Dropout(0.1f), Layer.Linear(0)),
    )

    private val rms = Layer.Norm(NormKind.Rms)

    /** A Llama-style decoder: a `Repeat` of two pre-norm `Residual` blocks. */
    val specLlama = ArchitectureSpec(
        schema = 2, name = "llama-tiny", task = Task.CausalLm, input = InputSpec.Tokens(256),
        layers = listOf(
            Layer.Embedding(256),
            Layer.Repeat(
                4,
                listOf(
                    Layer.Residual(listOf(rms, Layer.Attention(heads = 8, kvHeads = 2, rope = Rope(10000f)))),
                    Layer.Residual(listOf(rms, Layer.Mlp(688, MlpActivation.Swiglu))),
                ),
            ),
            rms,
            Layer.LmHead(tieEmbeddings = true),
        ),
    )

    val specMoe = ArchitectureSpec(
        schema = 2, name = "mixtral-tiny", task = Task.CausalLm, input = InputSpec.Tokens(256),
        layers = listOf(
            Layer.Embedding(256),
            Layer.Repeat(
                4,
                listOf(
                    Layer.Residual(listOf(rms, Layer.Attention(heads = 8, kvHeads = 2, rope = Rope(10000f), window = 128))),
                    Layer.Residual(listOf(rms, Layer.Moe(8, 2, 344, MlpActivation.Swiglu))),
                ),
            ),
            rms,
            Layer.LmHead(),
        ),
    )

    val specMamba = ArchitectureSpec(
        schema = 2, name = "mamba-tiny", task = Task.CausalLm, input = InputSpec.Tokens(512),
        layers = listOf(Layer.Embedding(256), Layer.Repeat(6, listOf(Layer.Residual(listOf(rms, Layer.Ssm(16, 4, 2))))), rms, Layer.LmHead(tieEmbeddings = true)),
    )

    val specVision = ArchitectureSpec(
        schema = 2, name = "lenet5", task = Task.ImageClassifier, input = InputSpec.Image(1, 28, 28),
        layers = listOf(
            Layer.Conv2d(6, 5, padding = 2), Layer.Activation(ActivationFunction.Relu), Layer.Pool2d(PoolKind.Max, 2),
            Layer.Conv2d(16, 5), Layer.Activation(ActivationFunction.Relu), Layer.Pool2d(PoolKind.Max, 2),
            Layer.Flatten, Layer.Linear(120), Layer.Activation(ActivationFunction.Relu), Layer.Linear(84), Layer.Activation(ActivationFunction.Relu), Layer.Linear(0),
        ),
    )

    val specAudio = ArchitectureSpec(
        schema = 2, name = "audio-cnn", task = Task.SpeechToText, input = InputSpec.Audio(80, 300),
        layers = listOf(Layer.Conv1d(128, 3), Layer.Activation(ActivationFunction.Gelu), Layer.Conv1d(128, 3, stride = 2), Layer.Activation(ActivationFunction.Gelu), Layer.Linear(0)),
    )

    val specDiffusion = ArchitectureSpec(
        schema = 2, name = "ddpm-unet", task = Task.ImageDiffusion, input = InputSpec.Image(3, 32, 32),
        layers = listOf(Layer.UNet(64, 3, 2, listOf(1)), Layer.Norm2d(Norm2dKind.Group, 8)),
    )

    private fun design(id: String, title: String, description: String, family: TemplateFamily, tags: List<String>, params: Long, spec: ArchitectureSpec, trainable: List<EngineKind> = emptyList()) =
        Template(id, title, description, family, tags, params, 4096, trainable, spec, null)

    val templates = listOf(
        Template(
            "word2vec", "Word embeddings (word2vec)", "Skip-gram with negative sampling: one vector per word, close words end up close.",
            TemplateFamily.Embedding, listOf("sgns", "≈52k"), 52_736, 412, listOf(EngineKind.Native), specSgns, DatasetKind.Text, Recipes.presets(Task.EmbeddingSgns),
        ),
        Template(
            "sentence-encoder", "Sentence encoder", "Mean of word vectors and a projection, trained with in-batch contrastive loss on pairs.",
            TemplateFamily.Encoder, listOf("contrastive"), 30_784, 412, listOf(EngineKind.Native), specEncoder, DatasetKind.Pairs, Recipes.presets(Task.EmbeddingContrastive),
        ),
        Template(
            "classifier", "Text classifier", "Bag of embeddings and an MLP head; one output per label.",
            TemplateFamily.Classifier, listOf("mlp"), 30_660, 412, listOf(EngineKind.Native), specClassifier, DatasetKind.Labeled, Recipes.presets(Task.Classifier),
        ),
        Template(
            "llama-tiny", "Llama (tiny)", "Pre-norm decoder with RoPE, grouped-query attention and SwiGLU; embeddings tied to the head.",
            TemplateFamily.Llm, listOf("rope", "gqa", "swiglu", "tied", "≈3M"), 3_412_224, 4096, listOf(EngineKind.Native, EngineKind.Pytorch), specLlama, DatasetKind.Text,
            Recipes.presets(Task.CausalLm),
        ),
        design("mixtral-tiny", "Mixtral (tiny)", "Sparse mixture of experts: 8 SwiGLU experts, 2 active per token, sliding-window attention.", TemplateFamily.Moe, listOf("moe", "8×2", "swa"), 9_120_000, specMoe, listOf(EngineKind.Pytorch)),
        design("mamba-tiny", "Mamba (tiny)", "Selective state-space blocks instead of attention: linear in the sequence length.", TemplateFamily.Ssm, listOf("ssm"), 2_600_000, specMamba),
        design("lenet5", "LeNet-5", "The classic convolutional network for 28×28 digits.", TemplateFamily.Vision, listOf("cnn"), 61_706, specVision),
        design("audio-cnn", "Audio CNN", "1-D convolutions over log-mel frames.", TemplateFamily.Audio, listOf("mel"), 98_000, specAudio),
        design("ddpm-unet", "DDPM U-Net", "A small U-Net that predicts the noise of a diffusion step.", TemplateFamily.Diffusion, listOf("unet"), 8_900_000, specDiffusion),
    )

    val architectures = listOf(
        Architecture("a_w128", "word2vec 128", specSgns.copy(name = "word2vec 128", layers = listOf(Layer.Embedding(128))), T0 - 600_000, "template", 105_472),
        Architecture("a_enc", "encoder deep", specEncoder.copy(name = "encoder deep"), T0 - 300_000, "user", 30_784),
        Architecture("a_llama", "llama 4×256", specLlama, T0 - 200_000, "template", 3_412_224),
    )

    val bases = listOf(
        PretrainedBase(
            "ba_mm", "mmBERT small", T0 - 250_000, BaseSource.Path("/models/mmbert"), "modernbert",
            listOf(Task.Classifier, Task.EmbeddingContrastive).map { specEncoder.copy(name = "mmBERT small", task = it) },
            256_000, 140_659_970, 8_192, 562_662_880, listOf("drop", "keep"),
        ),
    )

    private fun stats(records: Long, holdout: Double = 0.1, words: Long = 412) = DatasetStats(
        records, (records * (1 - holdout)).toLong(), (records * holdout).toLong(), records * 9, words, records * 52,
    )

    val toyV1 = DatasetVersion("v_toy1", "d_toy", null, "v1", emptyList(), stats(4_000), 0.1, true, T0 - 900_000)
    val toyV2 = DatasetVersion("v_toy2", "d_toy", "v_toy1", "clean", listOf(DatasetOp.Lowercase, DatasetOp.Dedup), stats(3_874), 0.1, true, T0 - 800_000)
    val toyV3 = DatasetVersion("v_toy3", "d_toy", "v_toy2", "noisy x2", listOf(DatasetOp.WordDropout(0.1, 2, 7)), stats(11_622), 0.1, true, T0 - 700_000)
    val toyV4 = DatasetVersion("v_toy4", "d_toy", "v_toy1", "half", listOf(DatasetOp.Subsample(0.5, 3), DatasetOp.Holdout(0.2, 5)), stats(2_011, 0.2), 0.2, true, T0 - 600_000)
    val pairsV1 = DatasetVersion("v_pairs1", "d_pairs", null, "v1", emptyList(), stats(1_200, words = 2_310), 0.1, false, T0 - 500_000)
    val storiesV1 = DatasetVersion("v_story1", "d_story", null, "v1", emptyList(), stats(21_480, 0.05, 8_912), 0.05, false, T0 - 400_000)

    val versions: Map<String, List<DatasetVersion>> = mapOf(
        "d_toy" to listOf(toyV1, toyV2, toyV3, toyV4),
        "d_pairs" to listOf(pairsV1),
        "d_story" to listOf(storiesV1),
    )

    val datasets = listOf(
        Dataset("d_story", "tinystories 21k", DatasetKind.Text, T0 - 400_000, 1, storiesV1, storiesV1),
        Dataset("d_pairs", "FAQ pairs", DatasetKind.Pairs, T0 - 500_000, 1, pairsV1, pairsV1),
        Dataset("d_toy", "semantic_toy 4k", DatasetKind.Text, T0 - 900_000, 4, toyV4, toyV1),
    )

    private val words = mapOf(
        "animals" to listOf("cat", "dog", "horse", "cow", "sheep", "tiger"),
        "colors" to listOf("red", "blue", "green", "yellow", "purple", "white"),
        "countries" to listOf("spain", "france", "cuba", "japan", "chile", "peru"),
        "food" to listOf("bread", "rice", "apple", "cheese", "soup", "beans"),
    )
    val categories: Map<String, String> = words.flatMap { (c, ws) -> ws.map { it to c } }.toMap()

    /** Every record of a version, as the control numbers them: 300 of them, one in seven held out. */
    fun records(version: String): List<PreviewRecord> = (0 until 300).map { i ->
        if (version == "v_pairs1") {
            PreviewRecord(i.toLong(), buildJsonObject { put("a", "how do I reset it $i"); put("b", "steps to reset the device $i") }, i % 7 == 3)
        } else {
            val cat = words.keys.elementAt(i % 4)
            val ws = words.getValue(cat)
            PreviewRecord(i.toLong(), buildJsonObject { put("text", "the ${ws[i % 6]} and the ${ws[(i + 2) % 6]} like the ${ws[(i + 4) % 6]}") }, i % 7 == 3)
        }
    }

    fun preview(version: String, split: String = "all", q: String = "", cursor: String? = null, limit: Int = 20): DatasetPreview {
        val all = records(version).filter {
            (split == "all" || (split == "holdout") == it.holdout) && (q.isBlank() || it.record.toString().contains(q, ignoreCase = true))
        }
        val start = cursor?.toIntOrNull() ?: 0
        val page = all.drop(start).take(limit)
        return DatasetPreview(version, page, (start + page.size).takeIf { it < all.size }?.toString(), all.size.toLong(), if (version == "v_pairs1") emptyMap() else categories)
    }

    // ───────────── runs ─────────────

    val recipe = Recipes.default(Task.EmbeddingSgns)
    private val members = listOf("n_mbp", "n_dock1", "n_dock2")

    private fun trainLoss(round: Double) = 1.32 + 2.9 * exp(-round / 4.5)
    private fun holdout(round: Int) = 1.47 + 2.95 * exp(-round / 5.0)
    private fun neighbor(round: Int) = 0.16 + 0.58 * (1 - exp(-round / 4.0))

    fun eval(round: Int) = EvalReport(round, holdout(round), neighbor(round), null)

    /** The running run's 12 finished rounds (numbered from 1); docker-b straggles in rounds 8 and 12, docker-a times out in round 6. */
    val rounds: List<RoundRecord> = (1..12).map { r ->
        val start = T0 + (r - 1) * ROUND_MS
        val durations = mapOf("n_mbp" to 8_200L + r * 30, "n_dock1" to 10_400L + (r % 3) * 300, "n_dock2" to if (r == 8 || r == 12) 17_900L else 11_900L)
        val roundEnd = start + durations.values.max() + 300
        RoundRecord(
            round = r, startedAt = start, endedAt = roundEnd,
            members = members.map { id ->
                val outcome = if (r == 6 && id == "n_dock1") MemberOutcome.Timeout else MemberOutcome.Done
                val batch = when (id) { "n_mbp" -> 86; "n_dock1" -> 85; else -> 85 }
                RoundMember(
                    id, outcome, examples = batch * 50L, steps = 50, batch = batch,
                    finalLoss = if (outcome == MemberOutcome.Done) trainLoss(r.toDouble()) + (id.length % 3) * 0.02 else null,
                    durationMs = durations.getValue(id), uploadBytes = 105_472,
                    examplesPerSec = batch * 50 / (durations.getValue(id) / 1000.0),
                    engine = EngineKind.Native, device = "cpu",
                )
            },
            trainLoss = trainLoss(r.toDouble()), eval = eval(r), outerUpdateNorm = 0.9 * exp(-(r - 1) / 6.0) + 0.05,
            innerLr = if (r <= 2) 0.01 * r / 3.0 else 0.01,
        )
    }

    /** Checkpoint 0 holds the initial weights, checkpoint r the weights after round r. */
    val checkpoints: List<Checkpoint> = listOf(Checkpoint(0, T0, 105_472 + 1_024, null)) +
        rounds.map { Checkpoint(it.round, it.endedAt, 105_472 + 1_024, it.eval) }

    val running = Run(
        id = "r_embed", name = "word2vec semantic_toy", state = RunState.Running, createdAt = T0 - 60_000, startedAt = T0,
        datasetVersion = "v_toy2", architecture = specSgns, architectureId = null, recipe = recipe,
        members = members.map { Member(it, 1) } + Member("n_old", 13, pending = Pending.Join),
        round = 12, hypothesis = "64-d vectors group the four categories after ~15 rounds",
        champion = 10, best = eval(12), lastEval = eval(12), vocabSize = 412, params = 52_736,
    )

    // ── the language model: llama-tiny on PyTorch (CUDA and MPS) and the native engine ──

    private const val LM_ROUND_MS: Long = 42_000
    private val lmMembers = listOf("n_gpu", "n_mini", "n_nuc")
    private val lmEngines = mapOf(
        "n_gpu" to (EngineKind.Pytorch to "cuda:0"),
        "n_mini" to (EngineKind.Pytorch to "mps"),
        "n_nuc" to (EngineKind.Native to "cpu"),
    )
    private val lmTokensPerSec = mapOf("n_gpu" to 41_800.0, "n_mini" to 14_200.0, "n_nuc" to 3_900.0)

    private fun lmLoss(round: Double) = 2.15 + 6.1 * exp(-round / 2.2)
    private fun lmHoldout(round: Int) = 2.31 + 6.0 * exp(-round / 2.4)
    fun lmEval(round: Int) = EvalReport(round, lmHoldout(round), null, null, exp(lmHoldout(round)))

    val lmRecipe = Recipes.lm().copy(
        rounds = 20, innerSteps = 100, globalBatch = 32, tokenizer = TokenizerSpec(TokenizerKind.ByteBpe, 4096),
        precision = Precision.Bf16, lm = LmParams(256),
    )

    val lmRounds: List<RoundRecord> = (1..6).map { r ->
        val start = T0 + (r - 1) * LM_ROUND_MS
        RoundRecord(
            round = r, startedAt = start, endedAt = start + 39_000,
            members = lmMembers.map { id ->
                val (engine, device) = lmEngines.getValue(id)
                val batch = when (id) { "n_gpu" -> 20; "n_mini" -> 9; else -> 3 }
                val tps = lmTokensPerSec.getValue(id) * (1 + 0.03 * sin(r + id.length.toDouble()))
                RoundMember(
                    id, MemberOutcome.Done, examples = batch * 100L, steps = 100, batch = batch, finalLoss = lmLoss(r.toDouble()) + id.length * 0.01,
                    durationMs = 38_000 + id.length * 100L, uploadBytes = 13_648_896, examplesPerSec = batch * 100 / 38.0,
                    engine = engine, device = device, tokensPerSec = tps,
                )
            },
            trainLoss = lmLoss(r.toDouble()), eval = lmEval(r), outerUpdateNorm = 1.4 * exp(-(r - 1) / 3.0) + 0.1, innerLr = 3e-4,
        )
    }

    val lmCheckpoints: List<Checkpoint> = listOf(Checkpoint(0, T0, 13_648_896, null)) + lmRounds.map { Checkpoint(it.round, it.endedAt, 13_648_896, it.eval) }

    val lmRun = Run(
        id = "r_lm", name = "llama-tiny tinystories", state = RunState.Running, createdAt = T0 - 30_000, startedAt = T0,
        datasetVersion = "v_story1", architecture = specLlama, architectureId = "a_llama", recipe = lmRecipe,
        members = lmMembers.map { Member(it, 1) }, round = 6, hypothesis = "a 3M Llama writes simple stories after ~20 rounds",
        champion = 6, best = lmEval(6), lastEval = lmEval(6), vocabSize = 4096, params = 3_412_224,
    )

    val branch = Run(
        id = "r_branch", name = "word2vec · r7 + dropout data", state = RunState.Completed, createdAt = T0 - 3_000_000, startedAt = T0 - 2_900_000,
        finishedAt = T0 - 2_600_000, datasetVersion = "v_toy3", architecture = specSgns, recipe = Recipes.presets(Task.EmbeddingSgns).getValue(Recipes.QUICK),
        members = listOf(Member("n_mbp", 1), Member("n_dock1", 1, leftRound = 4)), round = 8, parent = ParentRef("r_embed", 6),
        champion = 7, best = eval(13), lastEval = eval(13), vocabSize = 412, params = 52_736,
    )

    val failed = Run(
        id = "r_cls", name = "topic classifier", state = RunState.Failed, createdAt = T0 - 5_000_000, startedAt = T0 - 4_990_000, finishedAt = T0 - 4_900_000,
        datasetVersion = "v_pairs1", architecture = specClassifier, recipe = Recipes.default(Task.Classifier), members = listOf(Member("n_mbp", 1)),
        round = 1, error = "no labels in dataset version v_pairs1",
    )

    val queued = Run(
        id = "r_enc", name = "FAQ encoder", state = RunState.Queued, createdAt = NOW - 30_000, datasetVersion = "v_pairs1",
        architecture = specEncoder, recipe = Recipes.default(Task.EmbeddingContrastive), round = 0,
    )

    val runs = listOf(queued, lmRun, running, branch, failed)

    /** Train loss / throughput / CPU per node for the running run, every 5 local steps, plus the evals. */
    val metrics: List<MetricPoint> = buildList {
        var seq = 1L
        for (r in 1..12) {
            val start = T0 + (r - 1) * ROUND_MS
            for ((n, id) in members.withIndex()) {
                if (r == 6 && id == "n_dock1") continue
                for (s in 5..50 step 5) {
                    val step = (r - 1) * 50L + s
                    val local = r - 1 + s / 50.0
                    val noise = 0.05 * sin(step * 0.7 + n * 2.1) + 0.03 * cos(step * 1.3 + n)
                    val t = start + s * 180L
                    add(MetricPoint(seq++, "r_embed", id, r, step, MetricNames.TRAIN_LOSS, trainLoss(local) + noise + n * 0.03, t))
                    val eps = when (id) { "n_mbp" -> 520.0; "n_dock1" -> 410.0; else -> 357.0 } * (1 + 0.04 * sin(step / 9.0 + n))
                    add(MetricPoint(seq++, "r_embed", id, r, step, MetricNames.TRAIN_EXAMPLES_PER_SEC, if (id == "n_dock2" && (r == 8 || r == 12)) eps * 0.62 else eps, t))
                    val cpu = when (id) { "n_mbp" -> 64.0; "n_dock1" -> 86.0; else -> 95.0 } + 5 * sin(step / 4.0 + n * PI / 3)
                    add(MetricPoint(seq++, "r_embed", id, r, step, MetricNames.SYS_CPU_PCT, cpu.coerceAtMost(100.0), t))
                }
            }
            add(MetricPoint(seq++, "r_embed", null, r, r * 50L, MetricNames.EVAL_HOLDOUT_LOSS, holdout(r), start + ROUND_MS - 500))
        }
    }

    /** The language model's points: 600 steps a node, so a chart of 200 points downsamples them. */
    val lmMetrics: List<MetricPoint> = buildList {
        var seq = 1L
        for (r in 1..6) {
            val start = T0 + (r - 1) * LM_ROUND_MS
            for ((n, id) in lmMembers.withIndex()) {
                for (s in 1..100) {
                    val step = (r - 1) * 100L + s
                    val local = r - 1 + s / 100.0
                    val noise = 0.09 * sin(step * 0.37 + n * 2.1) + 0.05 * cos(step * 1.9 + n)
                    val t = start + s * 380L
                    add(MetricPoint(seq++, "r_lm", id, r, step, MetricNames.TRAIN_LOSS, lmLoss(local) + noise + n * 0.04, t))
                    if (s % 5 == 0) {
                        add(MetricPoint(seq++, "r_lm", id, r, step, MetricNames.TRAIN_TOKENS_PER_SEC, lmTokensPerSec.getValue(id) * (1 + 0.05 * sin(step / 7.0 + n)), t))
                        add(MetricPoint(seq++, "r_lm", id, r, step, MetricNames.SYS_CPU_PCT, (if (id == "n_nuc") 94.0 else 38.0) + 4 * sin(step / 5.0 + n), t))
                    }
                }
            }
            add(MetricPoint(seq++, "r_lm", null, r, r * 100L, MetricNames.EVAL_HOLDOUT_LOSS, lmHoldout(r), start + 39_000))
            add(MetricPoint(seq++, "r_lm", null, r, r * 100L, MetricNames.EVAL_PERPLEXITY, exp(lmHoldout(r)), start + 39_000))
        }
    }

    // ───────────── activity ─────────────

    private fun item(seq: Long, t: Long, kind: String, runId: String? = null, nodeId: String? = null, data: Map<String, Any?> = emptyMap()): ActivityItem {
        val runName = runs.firstOrNull { it.id == runId }?.name
        val nodeName = nodes.firstOrNull { it.id == nodeId }?.name
        val json = if (data.isEmpty()) JsonNull else buildJsonObject {
            data.forEach { (k, v) ->
                when (v) {
                    is Number -> put(k, v)
                    is String -> put(k, v)
                    is Boolean -> put(k, v)
                    else -> {}
                }
            }
        }
        return ActivityItem(seq, t, kind, runId, nodeId, runName, nodeName, json)
    }

    /** Newest first, as `GET /v1/activity` answers. */
    val activity: List<ActivityItem> by lazy {
        listOf(
            item(40, NOW - 2_000, "round_completed", "r_embed", data = mapOf("round" to 12, "duration_ms" to 18_200, "holdout_loss" to holdout(12))),
            item(39, NOW - 9_000, "round_completed", "r_lm", data = mapOf("round" to 6, "duration_ms" to 39_000, "holdout_loss" to lmHoldout(6))),
            item(38, NOW - 30_000, "run_created", "r_enc"),
            item(37, NOW - 60_000, "promoted", "r_embed", data = mapOf("round" to 10)),
            item(36, NOW - 120_000, "member_joined", "r_lm", "n_nuc", data = mapOf("round" to 1)),
            item(35, NOW - 200_000, "node_state", nodeId = "n_old", data = mapOf("state" to "offline")),
            item(34, NOW - 260_000, "version_created", data = mapOf("dataset_name" to "semantic_toy 4k", "label" to "half")),
            item(33, NOW - 300_000, "dataset_created", data = mapOf("dataset_name" to "tinystories 21k", "records" to 21_480)),
            item(32, NOW - 400_000, "node_enrolled", nodeId = "n_mini"),
            item(31, NOW - 500_000, "run_state", "r_cls", data = mapOf("state" to "failed")),
        )
    }

    val status = Status("2.0", "0.2.0", T0 - 3_600_000, listOf("http://192.168.0.10:7700", "http://10.0.0.5:7700"), 6, 2)
}
