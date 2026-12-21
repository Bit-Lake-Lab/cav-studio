package com.bitlakelab.cavstudio.testing

import com.bitlakelab.cavstudio.model.ActivationFunction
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
import com.bitlakelab.cavstudio.model.EvalReport
import com.bitlakelab.cavstudio.model.Gpu
import com.bitlakelab.cavstudio.model.Hardware
import com.bitlakelab.cavstudio.model.Layer
import com.bitlakelab.cavstudio.model.Member
import com.bitlakelab.cavstudio.model.MemberOutcome
import com.bitlakelab.cavstudio.model.MetricNames
import com.bitlakelab.cavstudio.model.MetricPoint
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.NodeWork
import com.bitlakelab.cavstudio.model.ParentRef
import com.bitlakelab.cavstudio.model.Pending
import com.bitlakelab.cavstudio.model.PreviewRecord
import com.bitlakelab.cavstudio.model.Recipes
import com.bitlakelab.cavstudio.model.RoundMember
import com.bitlakelab.cavstudio.model.RoundRecord
import com.bitlakelab.cavstudio.model.Run
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.model.Status
import com.bitlakelab.cavstudio.model.SystemSample
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.model.Template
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

    val nodes: List<Node> = listOf(
        Node(
            "n_mbp", "mbp-estudio", listOf("local"), NodeState.Busy,
            hardware("mbp.local", "macos", "aarch64", 10, 32), Calibration(182.4, null, 0.4, T0),
            "0.1.0", T0 - 3_600_000, NOW - 1_000, system(71f, 18.2, 32), NodeWork("r_embed", 12, "w_123"),
        ),
        Node(
            "n_dock1", "docker-a", listOf("docker", "lab"), NodeState.Busy,
            hardware("2f6c1d0e9a1b", "linux", "x86_64", 4, 8, container = true), Calibration(61.8, 941.0, 1.2, T0),
            "0.1.0", T0 - 1_800_000, NOW - 2_000, system(88f, 3.1, 8), NodeWork("r_embed", 12, "w_124"),
        ),
        Node(
            "n_dock2", "docker-b", listOf("docker", "lab"), NodeState.Busy,
            hardware("7a1e4b2c3d4f", "linux", "x86_64", 4, 8, container = true), Calibration(37.5, 902.0, 1.4, T0),
            "0.1.0", T0 - 1_790_000, NOW - 1_500, system(97f, 3.4, 8), NodeWork("r_embed", 12, "w_125"),
        ),
        Node(
            "n_gpu", "lab-rtx3060", listOf("gpu", "lab"), NodeState.Online,
            hardware("rtx-box", "linux", "x86_64", 16, 64, listOf(Gpu("NVIDIA GeForce RTX 3060", "nvidia", 12 * GiB))),
            Calibration(412.0, 880.0, 2.1, T0), "0.1.0", T0 - 900_000, NOW - 3_000, system(4f, 6.0, 64),
        ),
        Node(
            "n_old", "portatil-viejo", emptyList(), NodeState.Offline,
            hardware("old", "windows", "x86_64", 4, 8), Calibration(22.0, 95.0, 8.5, T0 - 86_400_000),
            "0.1.0", T0 - 86_400_000 * 3, T0 - 7_200_000,
        ),
    )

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

    val templates = listOf(
        Template("word2vec", "Word embeddings (word2vec)", "Skip-gram with negative sampling: one vector per word, close words end up close.", specSgns, DatasetKind.Text, Recipes.presets(Task.EmbeddingSgns)),
        Template("sentence-encoder", "Sentence encoder", "Mean of word vectors and a projection, trained with in-batch contrastive loss on pairs.", specEncoder, DatasetKind.Pairs, Recipes.presets(Task.EmbeddingContrastive)),
        Template("classifier", "Text classifier", "Bag of embeddings and an MLP head; one output per label.", specClassifier, DatasetKind.Labeled, Recipes.presets(Task.Classifier)),
    )

    val architectures = listOf(
        Architecture("a_w128", "word2vec 128", specSgns.copy(name = "word2vec 128", layers = listOf(Layer.Embedding(128))), T0 - 600_000, "template:word2vec"),
        Architecture("a_enc", "encoder deep", specEncoder.copy(name = "encoder deep"), T0 - 300_000, "editor"),
    )

    private fun stats(records: Long, holdout: Double = 0.1, words: Long = 412) = DatasetStats(
        records, (records * (1 - holdout)).toLong(), (records * holdout).toLong(), records * 9, words, records * 52,
    )

    val toyV1 = DatasetVersion("v_toy1", "d_toy", null, "v1", emptyList(), stats(4_000), 0.1, true, T0 - 900_000)
    val toyV2 = DatasetVersion("v_toy2", "d_toy", "v_toy1", "clean", listOf(DatasetOp.Lowercase, DatasetOp.Dedup), stats(3_874), 0.1, true, T0 - 800_000)
    val toyV3 = DatasetVersion("v_toy3", "d_toy", "v_toy2", "noisy x2", listOf(DatasetOp.WordDropout(0.1, 2, 7)), stats(11_622), 0.1, true, T0 - 700_000)
    val toyV4 = DatasetVersion("v_toy4", "d_toy", "v_toy1", "half", listOf(DatasetOp.Subsample(0.5, 3), DatasetOp.Holdout(0.2, 5)), stats(2_011, 0.2), 0.2, true, T0 - 600_000)

    val datasets = listOf(
        Dataset("d_toy", "semantic_toy 4k", DatasetKind.Text, T0 - 900_000, listOf(toyV1, toyV2, toyV3, toyV4)),
        Dataset(
            "d_pairs", "FAQ pairs", DatasetKind.Pairs, T0 - 500_000,
            listOf(DatasetVersion("v_pairs1", "d_pairs", null, "v1", emptyList(), stats(1_200, words = 2_310), 0.1, false, T0 - 500_000)),
        ),
    )

    private val words = mapOf(
        "animals" to listOf("cat", "dog", "horse", "cow", "sheep", "tiger"),
        "colors" to listOf("red", "blue", "green", "yellow", "purple", "white"),
        "countries" to listOf("spain", "france", "cuba", "japan", "chile", "peru"),
        "food" to listOf("bread", "rice", "apple", "cheese", "soup", "beans"),
    )
    val categories: Map<String, String> = words.flatMap { (c, ws) -> ws.map { it to c } }.toMap()

    fun preview(version: String): DatasetPreview = DatasetPreview(
        version,
        (0 until 12).map { i ->
            val cat = words.keys.elementAt(i % 4)
            val ws = words.getValue(cat)
            val text = "the ${ws[i % 6]} and the ${ws[(i + 2) % 6]} like the ${ws[(i + 4) % 6]}"
            PreviewRecord(buildJsonObject { put("text", text) }, holdout = i % 7 == 3)
        } + PreviewRecord(buildJsonObject { put("a", "how do I reset it"); put("b", "steps to reset the device") }, false),
        categories,
    )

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
        members = members.map { Member(it, 1) } + Member("n_gpu", 13, pending = Pending.Join),
        round = 12, hypothesis = "64-d vectors group the four categories after ~15 rounds",
        champion = 10, best = eval(12), lastEval = eval(12), vocabSize = 412, params = 52_736,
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

    val runs = listOf(queued, running, branch, failed)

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

    val status = Status("1", "0.1.0", T0 - 3_600_000, listOf("http://192.168.0.10:7700", "http://10.0.0.5:7700"), 4, 1)
}
