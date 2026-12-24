package com.bitlakelab.cavstudio.testing

import com.bitlakelab.cavstudio.api.ApiException
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.api.StudioApi
import com.bitlakelab.cavstudio.model.ActivityItem
import com.bitlakelab.cavstudio.model.Analysis
import com.bitlakelab.cavstudio.model.AnalyzeRequest
import com.bitlakelab.cavstudio.model.Architecture
import com.bitlakelab.cavstudio.model.ArchitectureRef
import com.bitlakelab.cavstudio.model.Checkpoint
import com.bitlakelab.cavstudio.model.BaseRef
import com.bitlakelab.cavstudio.model.CreateArchitecture
import com.bitlakelab.cavstudio.model.CreateBase
import com.bitlakelab.cavstudio.model.PretrainedBase
import com.bitlakelab.cavstudio.model.CreateDataset
import com.bitlakelab.cavstudio.model.CreateEnrollCode
import com.bitlakelab.cavstudio.model.CreateRun
import com.bitlakelab.cavstudio.model.CreateVersion
import com.bitlakelab.cavstudio.model.Dataset
import com.bitlakelab.cavstudio.model.DatasetPreview
import com.bitlakelab.cavstudio.model.DatasetSource
import com.bitlakelab.cavstudio.model.DatasetStats
import com.bitlakelab.cavstudio.model.DatasetVersion
import com.bitlakelab.cavstudio.model.DeviceKind
import com.bitlakelab.cavstudio.model.EngineKind
import com.bitlakelab.cavstudio.model.EnrollCode
import com.bitlakelab.cavstudio.model.EnrollCodeCreated
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.InferOp
import com.bitlakelab.cavstudio.model.InferRequest
import com.bitlakelab.cavstudio.model.InferResponse
import com.bitlakelab.cavstudio.model.InputSpec
import com.bitlakelab.cavstudio.model.Layer
import com.bitlakelab.cavstudio.model.LayerAnalysis
import com.bitlakelab.cavstudio.model.Member
import com.bitlakelab.cavstudio.model.MembershipChange
import com.bitlakelab.cavstudio.model.MetricPoint
import com.bitlakelab.cavstudio.model.MetricsPage
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.Page
import com.bitlakelab.cavstudio.model.Pending
import com.bitlakelab.cavstudio.model.Point2
import com.bitlakelab.cavstudio.model.Promote
import com.bitlakelab.cavstudio.model.RoundRecord
import com.bitlakelab.cavstudio.model.Run
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.model.Scored
import com.bitlakelab.cavstudio.model.Series
import com.bitlakelab.cavstudio.model.SeriesPoint
import com.bitlakelab.cavstudio.model.SeriesSet
import com.bitlakelab.cavstudio.model.Status
import com.bitlakelab.cavstudio.model.SystemSample
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.model.Template
import com.bitlakelab.cavstudio.model.UpdateNode
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.flow
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.sin

/**
 * An in-memory control for tests: the [Samples] state behind the v2 contract (pages with offset
 * cursors, `q`, filters and sorts, bounded series), every call recorded in [calls], and [emit] to
 * push events to whoever follows [events].
 */
class FakeStudioApi(
    var nodes: List<Node> = Samples.nodes,
    var runs: List<Run> = Samples.runs,
    var datasets: List<Dataset> = Samples.datasets,
    var architectures: List<Architecture> = Samples.architectures,
    val templateList: List<Template> = Samples.templates,
    var bases: List<PretrainedBase> = Samples.bases,
    val versionsByDataset: MutableMap<String, List<DatasetVersion>> = Samples.versions.toMutableMap(),
    val roundsByRun: MutableMap<String, List<RoundRecord>> = mutableMapOf("r_embed" to Samples.rounds, "r_lm" to Samples.lmRounds),
    val checkpointsByRun: MutableMap<String, List<Checkpoint>> = mutableMapOf("r_embed" to Samples.checkpoints, "r_lm" to Samples.lmCheckpoints),
    val metricsByRun: MutableMap<String, List<MetricPoint>> = mutableMapOf("r_embed" to Samples.metrics, "r_lm" to Samples.lmMetrics),
    var activityItems: List<ActivityItem> = Samples.activity,
    var status: Status = Samples.status,
) : StudioApi {
    val calls: MutableList<String> = java.util.concurrent.CopyOnWriteArrayList()
    val bodies: MutableList<Any> = java.util.concurrent.CopyOnWriteArrayList()
    /** The list queries, in order, by route ("nodes", "runs", …). */
    val queries: MutableList<Pair<String, ListQuery>> = java.util.concurrent.CopyOnWriteArrayList()
    var codes: List<EnrollCode> = emptyList()
    var failWith: ApiException? = null
    val stream = MutableSharedFlow<Event>(extraBufferCapacity = 64)
    var opened = 0
    private var nextId = 1

    suspend fun emit(event: Event) = stream.emit(event)

    private fun record(call: String, body: Any? = null) {
        calls += call
        body?.let { bodies += it }
        failWith?.let { throw it }
    }

    private fun notFound(what: String): Nothing = throw ApiException(404, "not_found", "no $what")

    /** One page of [all] as the control cuts it: filtered by [match], sorted, from an offset cursor. */
    private fun <T> page(
        route: String,
        query: ListQuery,
        all: List<T>,
        text: (T) -> String,
        sorts: Map<String, Comparator<T>> = emptyMap(),
        match: (T, String, List<String>) -> Boolean = { _, _, _ -> true },
    ): Page<T> {
        record("GET $route" + query.params().takeIf { it.isNotEmpty() }?.joinToString("&", "?") { (k, v) -> "$k=$v" }.orEmpty())
        queries += route to query
        var rows = all.filter { item ->
            (query.q.isBlank() || text(item).contains(query.q.trim(), ignoreCase = true)) &&
                query.filters.all { (k, v) -> v.isEmpty() || match(item, k, v) }
        }
        query.sort?.let { s ->
            val key = s.removePrefix("-")
            sorts[key]?.let { c -> rows = rows.sortedWith(if (s.startsWith("-")) c.reversed() else c) }
        }
        val start = query.cursor?.toIntOrNull() ?: 0
        val limit = query.limit.coerceIn(1, ListQuery.MAX_LIMIT)
        val items = rows.drop(start).take(limit)
        val next = (start + items.size).takeIf { it < rows.size }?.toString()
        return Page(items, next, rows.size.toLong())
    }

    override suspend fun status(): Status = status.also { record("GET status") }

    // ───────────── fleet ─────────────

    override suspend fun createEnrollCode(request: CreateEnrollCode): EnrollCodeCreated {
        record("POST enroll-codes", request)
        val code = EnrollCode("BCDF-GHJK", request.labels, Samples.NOW, Samples.NOW + (request.ttlSecs ?: 600) * 1000, request.maxUses ?: 1, 0)
        codes = codes + code.copy(code = "BCDF-****")
        val url = status.serverUrls.first()
        return EnrollCodeCreated(
            code, status.serverUrls,
            "cav-studio-agent join --server $url --code ${code.code}",
            "docker run -d -e CAV_STUDIO_SERVER=$url -e CAV_STUDIO_CODE=${code.code} cav-studio-agent",
        )
    }

    override suspend fun enrollCodes(query: ListQuery): Page<EnrollCode> =
        page("enroll-codes", query, codes, { it.code + " " + it.labels.joinToString(" ") }) { c, k, v ->
            when (k) {
                "state" -> ("active" in v && c.uses < c.maxUses && c.expiresAt > Samples.NOW) || ("used" in v && c.uses >= c.maxUses) || ("expired" in v && c.expiresAt <= Samples.NOW)
                else -> true
            }
        }

    override suspend fun deleteEnrollCode(prefix: String) {
        record("DELETE enroll-codes/$prefix")
        codes = codes.filterNot { it.code.startsWith(prefix) }
    }

    private fun accelerators(n: Node): Set<String> = n.engines.flatMap { e -> e.devices.map { it.kind } }.filter { it != DeviceKind.Cpu }.map { it.name.lowercase() }.toSet() +
        if (n.engines.flatMap { it.devices }.all { it.kind == DeviceKind.Cpu }) setOf("none") else emptySet()

    override suspend fun nodes(query: ListQuery): Page<Node> = page(
        "nodes", query, nodes, { it.name + " " + it.id + " " + it.hardware.hostname + " " + it.labels.joinToString(" ") },
        mapOf(
            "name" to compareBy { it.name },
            "last_seen" to compareBy { it.lastSeen },
            "gflops" to compareBy { it.calibration?.cpuGflops ?: 0.0 },
            "enrolled" to compareBy { it.enrolledAt },
        ),
    ) { n, k, v ->
        when (k) {
            "state" -> n.state.name.lowercase() in v
            "label" -> v.all { it in n.labels }
            "engine" -> n.engines.any { it.kind.name.lowercase() in v }
            "accelerator" -> accelerators(n).any { it in v }
            "container" -> (if (n.hardware.container) "true" else "false") in v
            else -> true
        }
    }

    override suspend fun node(id: String): Node = (nodes.firstOrNull { it.id == id } ?: notFound(id)).also { record("GET nodes/$id") }

    override suspend fun updateNode(id: String, update: UpdateNode): Node {
        record("PATCH nodes/$id", update)
        val node = nodes.firstOrNull { it.id == id } ?: notFound(id)
        val next = node.copy(
            name = update.name ?: node.name,
            labels = update.labels ?: node.labels,
            state = when (update.drain) {
                true -> NodeState.Draining
                false -> if (node.work != null) NodeState.Busy else NodeState.Online
                null -> node.state
            },
        )
        nodes = nodes.map { if (it.id == id) next else it }
        return next
    }

    override suspend fun revokeNode(id: String) {
        record("DELETE nodes/$id")
        nodes = nodes.map { if (it.id == id) it.copy(state = NodeState.Revoked) else it }
    }

    override suspend fun nodeSystem(id: String, since: Long?): List<SystemSample> {
        record("GET nodes/$id/system")
        return Samples.systemHistory[id].orEmpty().filter { since == null || it.t > since }
    }

    override suspend fun labels(query: ListQuery): Page<String> =
        page("labels", query, nodes.flatMap { it.labels }.distinct().sorted(), { it })

    // ───────────── catalog ─────────────

    override suspend fun templates(query: ListQuery): Page<Template> = page(
        "templates", query, templateList, { it.title + " " + it.id + " " + it.tags.joinToString(" ") + " " + it.description },
        mapOf("params" to compareBy { it.params }, "title" to compareBy { it.title }),
    ) { t, k, v ->
        when (k) {
            "family" -> t.family.name.lowercase() in v
            "task" -> t.spec.task.name in v || wire(t.spec.task) in v
            "trainable" -> "true" !in v || t.trainableWith.isNotEmpty()
            else -> true
        }
    }

    private fun wire(task: Task) = task.name.replace(Regex("([a-z])([A-Z])"), "$1_$2").lowercase()

    override suspend fun template(id: String): Template = (templateList.firstOrNull { it.id == id } ?: notFound(id)).also { record("GET templates/$id") }

    override suspend fun architectures(query: ListQuery): Page<Architecture> = page(
        "architectures", query, architectures.sortedByDescending { it.createdAt }, { it.name },
        mapOf("created" to compareBy { it.createdAt }, "name" to compareBy { it.name }, "params" to compareBy { it.params ?: 0 }),
    ) { a, k, v ->
        when (k) {
            "task" -> wire(a.spec.task) in v
            "source" -> a.source in v
            else -> true
        }
    }

    override suspend fun createArchitecture(request: CreateArchitecture): Architecture {
        record("POST architectures", request)
        val a = Architecture("a_new${nextId++}", request.name, request.spec, Samples.NOW, request.source ?: "user")
        architectures = architectures + a
        return a
    }

    override suspend fun architecture(id: String): Architecture = architectures.firstOrNull { it.id == id } ?: notFound(id)

    override suspend fun deleteArchitecture(id: String) {
        record("DELETE architectures/$id")
        architectures = architectures.filterNot { it.id == id }
    }

    /**
     * A small analysis shaped like the control's: one row per block with its path (`i`, `P.j`
     * inside a Residual, `P.r0.j` inside a Repeat, repetition 0 only), parameter counts that
     * multiply by the repeat count, and the v2 facts of language models.
     */
    override suspend fun analyze(request: AnalyzeRequest): Analysis {
        record("POST architectures/analyze", request)
        val spec = request.spec
        val errors = mutableListOf<String>()
        val warnings = mutableListOf<String>()
        val rows = mutableListOf<LayerAnalysis>()
        val tokens = spec.input == null || spec.input is InputSpec.Tokens
        var width = 0
        var pooled = false
        var index = 0
        var attention = 0L
        var kvPerToken = 0L
        var experts = 0L
        var activeExperts = 0L
        val lm = spec.task == Task.CausalLm
        if (tokens && spec.layers.firstOrNull() !is Layer.Embedding) errors += "the first block must be an Embedding"

        fun walk(layers: List<Layer>, prefix: String, depth: Int, times: Int): Long {
            var total = 0L
            layers.forEachIndexed { j, layer ->
                val path = if (prefix.isEmpty()) "$j" else "$prefix.$j"
                val (kind, own) = when (layer) {
                    is Layer.Embedding -> {
                        width = layer.dim
                        "embedding" to request.vocabSize.toLong() * layer.dim * if (spec.task == Task.EmbeddingSgns) 2 else 1
                    }
                    is Layer.PositionalEmbedding -> "positional_embedding" to layer.maxLen.toLong() * width
                    Layer.MeanPool -> { pooled = true; "mean_pool" to 0L }
                    Layer.ClsPool -> { pooled = true; "cls_pool" to 0L }
                    is Layer.Linear -> {
                        val out = if (layer.out == 0) request.numLabels ?: 2 else layer.out
                        val p = width.toLong() * out + if (layer.bias) out else 0
                        width = out
                        "linear" to p
                    }
                    is Layer.Activation -> "activation" to 0L
                    Layer.LayerNorm -> "layer_norm" to 2L * width
                    is Layer.Norm -> "norm" to width.toLong() * if (layer.kind.name == "Layer") 2 else 1
                    is Layer.Dropout -> {
                        if (layer.p >= 0.5f) warnings += "dropout ${layer.p} is high"
                        "dropout" to 0L
                    }
                    Layer.L2Normalize -> "l2_normalize" to 0L
                    is Layer.Attention -> {
                        val head = layer.headDim ?: (width / layer.heads.coerceAtLeast(1))
                        if (layer.heads % layer.kvHeads.coerceAtLeast(1) != 0) errors += "heads must be a multiple of kv_heads"
                        val p = width.toLong() * head * (layer.heads + 2L * layer.kvHeads) + layer.heads.toLong() * head * width
                        attention += times
                        kvPerToken += 2L * layer.kvHeads * head * 4 * times
                        "attention" to p
                    }
                    is Layer.Mlp -> "mlp" to width.toLong() * layer.hidden * if (layer.activation.name.endsWith("glu")) 3 else 2
                    is Layer.Moe -> {
                        val one = width.toLong() * layer.hidden * 3
                        experts += one * (layer.experts + layer.sharedExperts) * times
                        activeExperts += one * (layer.topK + layer.sharedExperts) * times
                        "moe" to one * (layer.experts + layer.sharedExperts) + width.toLong() * layer.experts
                    }
                    is Layer.Recurrent -> "recurrent" to 4L * layer.hidden * (width + layer.hidden)
                    is Layer.Ssm -> "ssm" to width.toLong() * width * layer.expand * 3 + width.toLong() * layer.state * 2
                    is Layer.Residual -> "residual" to 0L
                    is Layer.Repeat -> "repeat" to 0L
                    is Layer.LmHead -> "lm_head" to if (layer.tieEmbeddings) 0L else request.vocabSize.toLong() * width
                    is Layer.PatchEmbed -> "patch_embed" to layer.patch.toLong() * layer.patch * 3 * layer.dim
                    is Layer.Conv2d -> "conv2d" to layer.out.toLong() * layer.kernel * layer.kernel * 3
                    is Layer.Conv1d -> "conv1d" to layer.out.toLong() * layer.kernel * 80
                    is Layer.Norm2d -> "norm2d" to 0L
                    is Layer.Pool2d -> "pool2d" to 0L
                    Layer.GlobalPool -> "global_pool" to 0L
                    Layer.Flatten -> "flatten" to 0L
                    is Layer.Upsample -> "upsample" to 0L
                    is Layer.UNet -> "unet" to layer.channels.toLong() * layer.channels * 9 * layer.levels * layer.blocksPerLevel * 4
                }
                val at = rows.size
                rows += LayerAnalysis(index++, path, depth, kind, own, if (pooled) "[$width]" else "[seq, $width]")
                val inner = when (layer) {
                    is Layer.Residual -> walk(layer.layers, path, depth + 1, times)
                    is Layer.Repeat -> walk(layer.layers, "$path.r0", depth + 1, times * layer.count) * layer.count
                    else -> 0L
                }
                if (inner > 0) rows[at] = rows[at].copy(params = inner)
                total += own + inner
            }
            return total
        }

        val params = walk(spec.layers, "", 0, 1)
        if (spec.task == Task.EmbeddingSgns && spec.layers.size != 1) errors += "word2vec takes exactly one Embedding block"
        if (lm && spec.layers.lastOrNull() !is Layer.LmHead) errors += "a language model ends with an LmHead"
        val all = allLayers(spec.layers)
        val design = !spec.task.trainable || all.any { it is Layer.Conv2d || it is Layer.Conv1d || it is Layer.UNet || it is Layer.PatchEmbed || it is Layer.Pool2d || it is Layer.Norm2d }
        val native = !design && all.none { it is Layer.Moe || it is Layer.Ssm || it is Layer.Recurrent }
        val trainable = when {
            design || errors.isNotEmpty() -> emptyList()
            native -> listOf(EngineKind.Native, EngineKind.Pytorch)
            else -> listOf(EngineKind.Pytorch)
        }
        if (design) warnings += "design only: no engine trains this yet"
        val active = if (experts > 0) params - experts + activeExperts else params
        return Analysis(
            valid = errors.isEmpty(), errors = errors, params = params, activeParams = active, layers = rows,
            flopsPerExample = active * 2 * 9, trainMemoryBytes = params * 16,
            kvCacheBytesPerToken = if (lm && attention > 0) kvPerToken else null,
            suggestedTokens = if (lm) params * 20 else null,
            trainableWith = trainable, warnings = warnings,
        )
    }

    private fun allLayers(layers: List<Layer>): List<Layer> = layers.flatMap { l ->
        listOf(l) + when (l) {
            is Layer.Residual -> allLayers(l.layers)
            is Layer.Repeat -> allLayers(l.layers)
            else -> emptyList()
        }
    }

    // ───────────── pretrained bases ─────────────

    override suspend fun bases(query: ListQuery): Page<PretrainedBase> = page(
        "bases", query, bases, { it.name + " " + it.modelType },
        mapOf("created" to compareBy { it.createdAt }, "name" to compareBy { it.name }, "params" to compareBy { it.params }),
    ) { b, k, v -> if (k == "task") b.specs.any { wire(it.task) in v } else true }

    override suspend fun createBase(request: CreateBase): PretrainedBase {
        record("POST bases", request)
        val b = Samples.bases.first().copy(id = "ba_new${nextId++}", name = request.name, source = request.source, createdAt = Samples.NOW)
        bases = bases + b
        return b
    }

    override suspend fun base(id: String): PretrainedBase = (bases.firstOrNull { it.id == id } ?: notFound(id)).also { record("GET bases/$id") }

    override suspend fun deleteBase(id: String) {
        record("DELETE bases/$id")
        bases = bases.filterNot { it.id == id }
    }

    // ───────────── data ─────────────

    override suspend fun datasets(query: ListQuery): Page<Dataset> = page(
        "datasets", query, datasets, { it.name },
        mapOf("created" to compareBy { it.createdAt }, "name" to compareBy { it.name }),
    ) { d, k, v -> if (k == "kind") d.kind.name.lowercase() in v else true }

    override suspend fun createDataset(request: CreateDataset): Dataset {
        record("POST datasets", request)
        val id = "d_new${nextId++}"
        fun count(text: String, split: com.bitlakelab.cavstudio.model.TextSplit) = when (split.name) {
            "Paragraphs" -> text.split(Regex("\\n\\s*\\n")).count { it.isNotBlank() }
            "Document" -> 1
            else -> text.lines().count { it.isNotBlank() }
        }.toLong()
        val records = when (val s = request.source) {
            is DatasetSource.Synthetic -> s.records.toLong()
            is DatasetSource.Text -> count(s.text, s.split)
            is DatasetSource.Files -> s.files.sumOf { count(it.text, s.split) }
            is DatasetSource.Path -> 1_000L
            is DatasetSource.Jsonl -> s.jsonl.lines().count { it.isNotBlank() }.toLong()
        }
        val v1 = DatasetVersion("v_$id", id, null, "v1", emptyList(), DatasetStats(records, records - records / 10, records / 10, records * 8, 100, records * 40), 0.1, request.source is DatasetSource.Synthetic, Samples.NOW)
        val d = Dataset(id, request.name, request.kind, Samples.NOW, 1, v1, v1)
        datasets = listOf(d) + datasets
        versionsByDataset[id] = listOf(v1)
        return d
    }

    override suspend fun dataset(id: String): Dataset = (datasets.firstOrNull { it.id == id } ?: notFound(id)).also { record("GET datasets/$id") }

    override suspend fun deleteDataset(id: String) {
        record("DELETE datasets/$id")
        datasets = datasets.filterNot { it.id == id }
        versionsByDataset.remove(id)
    }

    override suspend fun versions(datasetId: String, query: ListQuery): Page<DatasetVersion> = page(
        "datasets/$datasetId/versions", query, versionsByDataset[datasetId] ?: notFound(datasetId), { it.label + " " + it.id },
        mapOf("created" to compareBy { it.createdAt }),
    )

    override suspend fun version(datasetId: String, versionId: String): DatasetVersion =
        (versionsByDataset[datasetId]?.firstOrNull { it.id == versionId } ?: notFound(versionId)).also { record("GET datasets/$datasetId/versions/$versionId") }

    override suspend fun createVersion(datasetId: String, request: CreateVersion): DatasetVersion {
        record("POST datasets/$datasetId/versions", request)
        val all = versionsByDataset[datasetId] ?: notFound(datasetId)
        val parent = all.first { it.id == request.from }
        val v = DatasetVersion("v_var${nextId++}", datasetId, parent.id, request.label ?: "v${all.size + 1}", request.ops, parent.stats, parent.holdoutFraction, parent.hasCategories, Samples.NOW)
        versionsByDataset[datasetId] = all + v
        datasets = datasets.map { if (it.id == datasetId) it.copy(versionCount = it.versionCount + 1, latest = v) else it }
        return v
    }

    override suspend fun preview(datasetId: String, versionId: String, split: String, q: String, cursor: String?, limit: Int): DatasetPreview {
        record("GET datasets/$datasetId/versions/$versionId/preview?split=$split&q=$q&cursor=${cursor.orEmpty()}")
        return Samples.preview(versionId, split, q, cursor, limit)
    }

    // ───────────── runs ─────────────

    override suspend fun runs(query: ListQuery): Page<Run> = page(
        "runs", query, runs.sortedByDescending { it.createdAt }, { it.name + " " + (it.hypothesis ?: "") },
        mapOf(
            "created" to compareBy { it.createdAt },
            "updated" to compareBy { maxOf(it.createdAt, it.startedAt ?: 0, it.finishedAt ?: 0) + it.round },
            "name" to compareBy { it.name },
        ),
    ) { r, k, v ->
        when (k) {
            "state" -> r.state.name.lowercase() in v
            "task" -> wire(r.architecture.task) in v
            "node" -> r.members.any { it.nodeId in v }
            "dataset" -> v.any { d -> versionsByDataset[d].orEmpty().any { it.id == r.datasetVersion } }
            "architecture" -> r.architectureId in v
            else -> true
        }
    }

    override suspend fun createRun(request: CreateRun): Run {
        record("POST runs", request)
        val spec = when (val a = request.architecture) {
            is ArchitectureRef.Inline -> a.spec
            is ArchitectureRef.Saved -> architectures.first { it.id == a.id }.spec
            is ArchitectureRef.Template -> templateList.first { it.id == a.id }.spec
            is ArchitectureRef.Pretrained -> bases.first { it.id == a.id }.let { b -> b.specs.first { a.task == null || it.task == a.task } }
            is ArchitectureRef.Parent -> runs.first { it.id == request.parent!!.runId }.architecture.let { it.copy(task = a.task ?: it.task) }
        }
        val run = Run(
            "r_new${nextId++}", request.name, RunState.Queued, Samples.NOW, datasetVersion = request.datasetVersion, architecture = spec,
            recipe = request.recipe, members = request.nodes.ids.map { Member(it, 1) }, round = 0, parent = request.parent, hypothesis = request.hypothesis,
            base = (request.architecture as? ArchitectureRef.Pretrained)?.let { a -> BaseRef(a.id, bases.first { it.id == a.id }.name) },
        )
        runs = listOf(run) + runs
        return run
    }

    override suspend fun run(id: String): Run = (runs.firstOrNull { it.id == id } ?: notFound(id)).also { record("GET runs/$id") }

    override suspend fun deleteRun(id: String) {
        record("DELETE runs/$id")
        runs = runs.filterNot { it.id == id }
    }

    private fun setState(id: String, state: RunState): Run {
        val r = (runs.firstOrNull { it.id == id } ?: notFound(id)).copy(state = state)
        runs = runs.map { if (it.id == id) r else it }
        return r
    }

    override suspend fun pauseRun(id: String): Run = setState(id, RunState.Paused).also { record("POST runs/$id/pause") }
    override suspend fun resumeRun(id: String): Run = setState(id, RunState.Running).also { record("POST runs/$id/resume") }
    override suspend fun stopRun(id: String): Run = setState(id, RunState.Stopped).also { record("POST runs/$id/stop") }

    override suspend fun changeMembers(id: String, change: MembershipChange): Run {
        record("PUT runs/$id/members", change)
        val run = runs.firstOrNull { it.id == id } ?: notFound(id)
        val members = run.members.map { m -> if (m.nodeId in change.remove) m.copy(pending = Pending.Leave) else m } +
            change.add.filter { a -> run.members.none { it.nodeId == a } }.map { Member(it, run.round + 1, pending = Pending.Join) }
        val next = run.copy(members = members)
        runs = runs.map { if (it.id == id) next else it }
        return next
    }

    override suspend fun rounds(id: String, query: ListQuery): Page<RoundRecord> = page(
        "runs/$id/rounds", query.copy(sort = query.sort ?: "-round"), roundsByRun[id].orEmpty(), { it.round.toString() },
        mapOf("round" to compareBy { it.round }),
    ) { r, k, v ->
        when (k) {
            "node" -> r.members.any { it.nodeId in v }
            "outcome" -> r.members.any { it.outcome.name.lowercase() in v }
            else -> true
        }
    }

    override suspend fun round(id: String, round: Int): RoundRecord =
        (roundsByRun[id]?.firstOrNull { it.round == round } ?: notFound("round $round")).also { record("GET runs/$id/rounds/$round") }

    /** `node=all`: one series per node; `run`: the run-wide ones; buckets of steps past [maxPoints]. */
    override suspend fun series(id: String, names: List<String>, node: String, maxPoints: Int, fromStep: Long?, toStep: Long?): SeriesSet {
        record("GET runs/$id/series?names=${names.joinToString(",")}&node=$node&max_points=$maxPoints")
        val points = metricsByRun[id].orEmpty().filter { p ->
            p.name in names && (fromStep == null || p.step >= fromStep) && (toStep == null || p.step <= toStep) &&
                when (node) {
                    "all" -> p.nodeId != null
                    "run" -> p.nodeId == null
                    else -> p.nodeId == node
                }
        }
        return SeriesSet(
            points.groupBy { it.name to it.nodeId }.map { (key, ps) ->
                val sorted = ps.sortedBy { it.step }
                val downsampled = sorted.size > maxPoints
                val out = if (!downsampled) {
                    sorted.map { SeriesPoint(it.step, it.value, it.value, it.value) }
                } else {
                    val size = (sorted.size + maxPoints - 1) / maxPoints
                    sorted.chunked(size).map { b -> SeriesPoint(b.last().step, b.sumOf { it.value } / b.size, b.minOf { it.value }, b.maxOf { it.value }) }
                }
                Series(key.first, key.second, out, sorted.size.toLong(), downsampled, sorted.maxOf { it.seq })
            },
        )
    }

    override suspend fun metrics(id: String, since: Long, names: List<String>?, node: String?, limit: Int?): MetricsPage {
        record("GET runs/$id/metrics?since=$since")
        val page = metricsByRun[id].orEmpty().filter { it.seq > since && (names == null || it.name in names) && (node == null || it.nodeId == node) }.take(limit ?: PAGE)
        return MetricsPage(page, page.lastOrNull()?.seq ?: since)
    }

    override suspend fun checkpoints(id: String, query: ListQuery): Page<Checkpoint> = page(
        "runs/$id/checkpoints", query.copy(sort = query.sort ?: "-round"), checkpointsByRun[id].orEmpty(), { it.round.toString() },
        mapOf("round" to compareBy { it.round }, "score" to compareBy { -(it.eval?.holdoutLoss ?: Double.MAX_VALUE) }),
    )

    override suspend fun promote(id: String, request: Promote): Run {
        record("POST runs/$id/promote", request)
        val r = (runs.firstOrNull { it.id == id } ?: notFound(id)).copy(champion = request.round)
        runs = runs.map { if (it.id == id) r else it }
        return r
    }

    override suspend fun infer(id: String, request: InferRequest): InferResponse {
        record("POST runs/$id/infer", request)
        val round = request.round ?: runs.firstOrNull { it.id == id }?.champion ?: 0
        return when (val op = request.op) {
            is InferOp.Neighbors -> InferResponse.Neighbors(round, listOf("dog" to 0.91, "horse" to 0.84, "cow" to 0.79, "sheep" to 0.74, "tiger" to 0.66, "bread" to 0.21).take(op.k).map { Scored(it.first, it.second) })
            is InferOp.Similarity -> InferResponse.Similarity(round, if (Samples.categories[op.a] == Samples.categories[op.b]) 0.82 else 0.12)
            is InferOp.Project -> {
                val cats = Samples.categories.values.distinct()
                // the most frequent words include a few without a group, as with real data
                val grouped = Samples.categories.entries.mapIndexed { i, (w, c) ->
                    val k = cats.indexOf(c)
                    Point2(w, 3 * cos(k * 1.57) + 0.6 * sin(i * 2.3), 3 * sin(k * 1.57) + 0.6 * cos(i * 1.7), c)
                }
                val points = op.words?.let { ws -> grouped.filter { it.item in ws } }
                    ?: (listOf(Point2("the", -9.0, 0.1, null), Point2("a", -8.6, -0.2, null)) + grouped).take(op.limit)
                InferResponse.Project(round, points)
            }
            is InferOp.Classify -> InferResponse.Classify(round, listOf(Scored("sports", 0.71), Scored("politics", 0.18), Scored("tech", 0.11)))
            is InferOp.Generate -> {
                val story = " there was a little fox who lived near the river. Every morning she ran to the water to look for fish, and every evening she told her friends what she had seen."
                val words = story.split(" ").drop(1).take(op.maxTokens)
                InferResponse.Generate(round, " " + words.joinToString(" "), words.size, 182.5)
            }
            is InferOp.Perplexity -> {
                val tokens = op.text.split(Regex("\\s+")).count { it.isNotBlank() } + 1
                InferResponse.Perplexity(round, exp(2.1 + 4.0 / tokens), tokens)
            }
        }
    }

    override suspend fun export(id: String, round: Int?): ByteArray {
        record("GET runs/$id/export")
        return byteArrayOf(0x50, 0x4b, 0x03, 0x04)
    }

    override suspend fun activity(query: ListQuery): Page<ActivityItem> = page(
        "activity", query, activityItems, { (it.runName ?: "") + " " + (it.nodeName ?: "") + " " + it.kind },
    ) { a, k, v ->
        when (k) {
            "run" -> a.runId in v
            "node" -> a.nodeId in v
            "kind" -> a.kind in v
            else -> true
        }
    }

    override fun events(onOpen: suspend () -> Unit): Flow<Event> = flow {
        opened++
        onOpen()
        stream.collect { emit(it) }
    }

    companion object {
        const val PAGE = 500
    }
}
