package com.bitlakelab.cavstudio.testing

import com.bitlakelab.cavstudio.api.ApiException
import com.bitlakelab.cavstudio.api.StudioApi
import com.bitlakelab.cavstudio.model.Analysis
import com.bitlakelab.cavstudio.model.AnalyzeRequest
import com.bitlakelab.cavstudio.model.Architecture
import com.bitlakelab.cavstudio.model.ArchitectureRef
import com.bitlakelab.cavstudio.model.Checkpoint
import com.bitlakelab.cavstudio.model.CreateArchitecture
import com.bitlakelab.cavstudio.model.CreateDataset
import com.bitlakelab.cavstudio.model.CreateEnrollCode
import com.bitlakelab.cavstudio.model.CreateRun
import com.bitlakelab.cavstudio.model.CreateVersion
import com.bitlakelab.cavstudio.model.Dataset
import com.bitlakelab.cavstudio.model.DatasetPreview
import com.bitlakelab.cavstudio.model.DatasetSource
import com.bitlakelab.cavstudio.model.DatasetStats
import com.bitlakelab.cavstudio.model.DatasetVersion
import com.bitlakelab.cavstudio.model.EnrollCode
import com.bitlakelab.cavstudio.model.EnrollCodeCreated
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.InferOp
import com.bitlakelab.cavstudio.model.InferRequest
import com.bitlakelab.cavstudio.model.InferResponse
import com.bitlakelab.cavstudio.model.Layer
import com.bitlakelab.cavstudio.model.LayerAnalysis
import com.bitlakelab.cavstudio.model.Member
import com.bitlakelab.cavstudio.model.MembershipChange
import com.bitlakelab.cavstudio.model.MetricsPage
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.Pending
import com.bitlakelab.cavstudio.model.Point2
import com.bitlakelab.cavstudio.model.Promote
import com.bitlakelab.cavstudio.model.RoundRecord
import com.bitlakelab.cavstudio.model.Run
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.model.Scored
import com.bitlakelab.cavstudio.model.Status
import com.bitlakelab.cavstudio.model.SystemSample
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.model.Template
import com.bitlakelab.cavstudio.model.UpdateNode
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.flow
import kotlin.math.cos
import kotlin.math.sin

/**
 * An in-memory control for tests: the [Samples] state, every call recorded in [calls], and
 * [emit] to push events to whoever follows [events].
 */
class FakeStudioApi(
    var nodes: List<Node> = Samples.nodes,
    var runs: List<Run> = Samples.runs,
    var datasets: List<Dataset> = Samples.datasets,
    var architectures: List<Architecture> = Samples.architectures,
    val templateList: List<Template> = Samples.templates,
    val roundsByRun: MutableMap<String, List<RoundRecord>> = mutableMapOf("r_embed" to Samples.rounds),
    val checkpointsByRun: MutableMap<String, List<Checkpoint>> = mutableMapOf("r_embed" to Samples.checkpoints),
    var status: Status = Samples.status,
) : StudioApi {
    val calls: MutableList<String> = java.util.concurrent.CopyOnWriteArrayList()
    val bodies: MutableList<Any> = java.util.concurrent.CopyOnWriteArrayList()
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

    override suspend fun status(): Status = status.also { record("GET status") }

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

    override suspend fun enrollCodes(): List<EnrollCode> = codes.also { record("GET enroll-codes") }

    override suspend fun deleteEnrollCode(prefix: String) {
        record("DELETE enroll-codes/$prefix")
        codes = codes.filterNot { it.code.startsWith(prefix) }
    }

    override suspend fun nodes(): List<Node> = nodes.also { record("GET nodes") }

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

    override suspend fun templates(): List<Template> = templateList.also { record("GET templates") }

    override suspend fun architectures(): List<Architecture> = architectures.also { record("GET architectures") }

    override suspend fun createArchitecture(request: CreateArchitecture): Architecture {
        record("POST architectures", request)
        val a = Architecture("a_new${nextId++}", request.name, request.spec, Samples.NOW, request.source ?: "editor")
        architectures = architectures + a
        return a
    }

    override suspend fun architecture(id: String): Architecture = architectures.firstOrNull { it.id == id } ?: notFound(id)

    override suspend fun deleteArchitecture(id: String) {
        record("DELETE architectures/$id")
        architectures = architectures.filterNot { it.id == id }
    }

    /** A small analysis close to the control's: parameter counts and shapes per block. */
    override suspend fun analyze(request: AnalyzeRequest): Analysis {
        record("POST architectures/analyze", request)
        val errors = mutableListOf<String>()
        val warnings = mutableListOf<String>()
        val layers = mutableListOf<LayerAnalysis>()
        var width = 0
        var pooled = false
        var params = 0L
        if (request.spec.layers.firstOrNull() !is Layer.Embedding) errors += "the first block must be an Embedding"
        request.spec.layers.forEachIndexed { i, layer ->
            val (kind, p) = when (layer) {
                is Layer.Embedding -> {
                    width = layer.dim
                    "embedding" to request.vocabSize.toLong() * layer.dim * if (request.spec.task == Task.EmbeddingSgns) 2 else 1
                }
                Layer.MeanPool -> { pooled = true; "mean_pool" to 0L }
                is Layer.Linear -> {
                    val out = if (layer.out == 0) request.numLabels ?: 2 else layer.out
                    val p = width.toLong() * out + if (layer.bias) out else 0
                    width = out
                    "linear" to p
                }
                is Layer.Activation -> "activation" to 0L
                Layer.LayerNorm -> "layer_norm" to 2L * width
                is Layer.Dropout -> {
                    if (layer.p >= 0.5f) warnings += "dropout ${layer.p} is high"
                    "dropout" to 0L
                }
                Layer.L2Normalize -> "l2_normalize" to 0L
            }
            params += p
            layers += LayerAnalysis(i, kind, p, if (pooled) "[$width]" else "[seq, $width]")
        }
        if (request.spec.task == Task.EmbeddingSgns && request.spec.layers.size != 1) errors += "word2vec takes exactly one Embedding block"
        return Analysis(errors.isEmpty(), errors, params, layers, params * 2 * 9, params * 16, warnings)
    }

    override suspend fun datasets(): List<Dataset> = datasets.also { record("GET datasets") }

    override suspend fun createDataset(request: CreateDataset): Dataset {
        record("POST datasets", request)
        val id = "d_new${nextId++}"
        val records = when (val s = request.source) {
            is DatasetSource.Synthetic -> s.records.toLong()
            is DatasetSource.Text -> s.text.lines().count { it.isNotBlank() }.toLong()
            is DatasetSource.Jsonl -> s.jsonl.lines().count { it.isNotBlank() }.toLong()
        }
        val v1 = DatasetVersion("v_$id", id, null, "v1", emptyList(), DatasetStats(records, records - records / 10, records / 10, records * 8, 100, records * 40), 0.1, request.source is DatasetSource.Synthetic, Samples.NOW)
        val d = Dataset(id, request.name, request.kind, Samples.NOW, listOf(v1))
        datasets = datasets + d
        return d
    }

    override suspend fun dataset(id: String): Dataset = datasets.firstOrNull { it.id == id } ?: notFound(id)

    override suspend fun deleteDataset(id: String) {
        record("DELETE datasets/$id")
        datasets = datasets.filterNot { it.id == id }
    }

    override suspend fun createVersion(datasetId: String, request: CreateVersion): DatasetVersion {
        record("POST datasets/$datasetId/versions", request)
        val d = datasets.firstOrNull { it.id == datasetId } ?: notFound(datasetId)
        val parent = d.versions.first { it.id == request.from }
        val v = DatasetVersion("v_var${nextId++}", datasetId, parent.id, request.label ?: "v${d.versions.size + 1}", request.ops, parent.stats, parent.holdoutFraction, parent.hasCategories, Samples.NOW)
        datasets = datasets.map { if (it.id == datasetId) it.copy(versions = it.versions + v) else it }
        return v
    }

    override suspend fun preview(datasetId: String, versionId: String, limit: Int): DatasetPreview {
        record("GET datasets/$datasetId/versions/$versionId/preview")
        return Samples.preview(versionId)
    }

    override suspend fun runs(): List<Run> = runs.also { record("GET runs") }

    override suspend fun createRun(request: CreateRun): Run {
        record("POST runs", request)
        val spec = when (val a = request.architecture) {
            is ArchitectureRef.Inline -> a.spec
            is ArchitectureRef.Saved -> architectures.first { it.id == a.id }.spec
            is ArchitectureRef.Template -> templateList.first { it.id == a.id }.spec
        }
        val run = Run(
            "r_new${nextId++}", request.name, RunState.Queued, Samples.NOW, datasetVersion = request.datasetVersion, architecture = spec,
            recipe = request.recipe, members = request.nodes.ids.map { Member(it, 1) }, round = 0, parent = request.parent, hypothesis = request.hypothesis,
        )
        runs = listOf(run) + runs
        return run
    }

    override suspend fun run(id: String): Run = runs.firstOrNull { it.id == id } ?: notFound(id)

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

    override suspend fun rounds(id: String): List<RoundRecord> = roundsByRun[id].orEmpty().also { record("GET runs/$id/rounds") }

    override suspend fun metrics(id: String, since: Long, names: List<String>?, node: String?): MetricsPage {
        record("GET runs/$id/metrics?since=$since")
        val all = if (id == "r_embed") Samples.metrics else emptyList()
        val page = all.filter { it.seq > since }.take(PAGE)
        return MetricsPage(page, page.lastOrNull()?.seq ?: since)
    }

    override suspend fun checkpoints(id: String): List<Checkpoint> = checkpointsByRun[id].orEmpty().also { record("GET runs/$id/checkpoints") }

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
        }
    }

    override suspend fun export(id: String, round: Int?): ByteArray {
        record("GET runs/$id/export")
        return byteArrayOf(0x50, 0x4b, 0x03, 0x04)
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
