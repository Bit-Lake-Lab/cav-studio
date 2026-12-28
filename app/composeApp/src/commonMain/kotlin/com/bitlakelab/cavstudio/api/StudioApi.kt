package com.bitlakelab.cavstudio.api

import com.bitlakelab.cavstudio.model.PretrainedBase
import com.bitlakelab.cavstudio.model.CreateBase
import com.bitlakelab.cavstudio.model.ActivityItem
import com.bitlakelab.cavstudio.model.Analysis
import com.bitlakelab.cavstudio.model.AnalyzeRequest
import com.bitlakelab.cavstudio.model.Architecture
import com.bitlakelab.cavstudio.model.Checkpoint
import com.bitlakelab.cavstudio.model.CreateArchitecture
import com.bitlakelab.cavstudio.model.CreateDataset
import com.bitlakelab.cavstudio.model.CreateEnrollCode
import com.bitlakelab.cavstudio.model.CreateRun
import com.bitlakelab.cavstudio.model.CreateVersion
import com.bitlakelab.cavstudio.model.Dataset
import com.bitlakelab.cavstudio.model.DatasetPreview
import com.bitlakelab.cavstudio.model.DatasetVersion
import com.bitlakelab.cavstudio.model.EnrollCode
import com.bitlakelab.cavstudio.model.EnrollCodeCreated
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.InferRequest
import com.bitlakelab.cavstudio.model.InferResponse
import com.bitlakelab.cavstudio.model.MembershipChange
import com.bitlakelab.cavstudio.model.MetricsPage
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.model.Page
import com.bitlakelab.cavstudio.model.Promote
import com.bitlakelab.cavstudio.model.RoundRecord
import com.bitlakelab.cavstudio.model.Run
import com.bitlakelab.cavstudio.model.SeriesSet
import com.bitlakelab.cavstudio.model.Status
import com.bitlakelab.cavstudio.model.SystemSample
import com.bitlakelab.cavstudio.model.Template
import com.bitlakelab.cavstudio.model.UpdateNode
import kotlinx.coroutines.flow.Flow

/**
 * One request of a paged list (docs/API.md "Lists"): search, filters, sort and the page.
 * A filter with several values is sent comma-separated; an empty one is not sent.
 */
data class ListQuery(
    val q: String = "",
    val filters: Map<String, List<String>> = emptyMap(),
    /** A sort key of the list; a leading `-` reverses it. `null` = the list's default. */
    val sort: String? = null,
    val cursor: String? = null,
    val limit: Int = DEFAULT_LIMIT,
) {
    /** The query string parameters, in a stable order. */
    fun params(): List<Pair<String, String>> = buildList {
        if (q.isNotBlank()) add("q" to q.trim())
        for ((key, values) in filters.toSortedMap()) {
            val v = values.filter { it.isNotBlank() }
            if (v.isNotEmpty()) add(key to v.joinToString(","))
        }
        sort?.let { add("sort" to it) }
        cursor?.let { add("cursor" to it) }
        add("limit" to limit.coerceIn(1, MAX_LIMIT).toString())
    }

    fun filter(key: String): List<String> = filters[key].orEmpty()

    fun withFilter(key: String, values: List<String>): ListQuery =
        copy(filters = if (values.isEmpty()) filters - key else filters + (key to values), cursor = null)

    /** True when nothing narrows or reorders the list. */
    val unfiltered: Boolean get() = q.isBlank() && filters.values.all { it.isEmpty() }

    companion object {
        const val DEFAULT_LIMIT = 50
        const val MAX_LIMIT = 500
    }
}

/** Every admin route of docs/API.md (contract v2). */
interface StudioApi {
    suspend fun status(): Status

    suspend fun createEnrollCode(request: CreateEnrollCode): EnrollCodeCreated
    /** Filters: `state` (active, used, expired). Newest first. */
    suspend fun enrollCodes(query: ListQuery = ListQuery()): Page<EnrollCode>
    suspend fun deleteEnrollCode(prefix: String)

    /** Filters: `state`, `label`, `engine`, `accelerator`, `container`; sort `name|last_seen|gflops|enrolled`. */
    suspend fun nodes(query: ListQuery = ListQuery()): Page<Node>
    suspend fun node(id: String): Node
    suspend fun updateNode(id: String, update: UpdateNode): Node
    suspend fun revokeNode(id: String)
    suspend fun nodeSystem(id: String, since: Long? = null): List<SystemSample>
    /** Labels in use on nodes and codes. */
    suspend fun labels(query: ListQuery = ListQuery()): Page<String>

    /** Filters: `family`, `task`, `trainable`; sort `params|title`. Titles come in the request's language. */
    suspend fun templates(query: ListQuery = ListQuery()): Page<Template>
    suspend fun template(id: String): Template
    /** Filters: `task`, `source`; sort `-created|name|params`. */
    suspend fun architectures(query: ListQuery = ListQuery()): Page<Architecture>
    suspend fun createArchitecture(request: CreateArchitecture): Architecture
    suspend fun architecture(id: String): Architecture
    suspend fun deleteArchitecture(id: String)
    suspend fun analyze(request: AnalyzeRequest): Analysis

    /** Pretrained models. Filters: `task`; sort `-created|name|params`. */
    suspend fun bases(query: ListQuery = ListQuery()): Page<PretrainedBase>
    /** Reads and converts a model of the control's disk: seconds to minutes. */
    suspend fun createBase(request: CreateBase): PretrainedBase
    suspend fun base(id: String): PretrainedBase
    suspend fun deleteBase(id: String)

    /** Filters: `kind`; sort `-created|name`. */
    suspend fun datasets(query: ListQuery = ListQuery()): Page<Dataset>
    suspend fun createDataset(request: CreateDataset): Dataset
    suspend fun dataset(id: String): Dataset
    suspend fun deleteDataset(id: String)
    suspend fun versions(datasetId: String, query: ListQuery = ListQuery()): Page<DatasetVersion>
    suspend fun version(datasetId: String, versionId: String): DatasetVersion
    suspend fun createVersion(datasetId: String, request: CreateVersion): DatasetVersion
    /** One page of records; [split] is `all`, `train` or `holdout`; [q] searches their text. */
    suspend fun preview(
        datasetId: String,
        versionId: String,
        split: String = "all",
        q: String = "",
        cursor: String? = null,
        limit: Int = 20,
    ): DatasetPreview

    /** Filters: `state`, `task`, `dataset`, `node`, `architecture`; sort `-created|name|-updated`. */
    suspend fun runs(query: ListQuery = ListQuery()): Page<Run>
    suspend fun createRun(request: CreateRun): Run
    suspend fun run(id: String): Run
    suspend fun deleteRun(id: String)
    suspend fun pauseRun(id: String): Run
    suspend fun resumeRun(id: String): Run
    suspend fun stopRun(id: String): Run
    suspend fun changeMembers(id: String, change: MembershipChange): Run
    /** Filters: `node`, `outcome`; sort `-round|round` (default newest first). */
    suspend fun rounds(id: String, query: ListQuery = ListQuery()): Page<RoundRecord>
    suspend fun round(id: String, round: Int): RoundRecord
    /**
     * Bounded series for charts: at most [maxPoints] per (name, node), bucketed by step (mean,
     * min, max) when the range is longer. [node] is `all` (one series per node), `run` or an id.
     */
    suspend fun series(
        id: String,
        names: List<String>,
        node: String = "all",
        maxPoints: Int = 600,
        fromStep: Long? = null,
        toStep: Long? = null,
    ): SeriesSet
    /** Raw points with `seq > since` (export and tools, not charts). */
    suspend fun metrics(id: String, since: Long = 0, names: List<String>? = null, node: String? = null, limit: Int? = null): MetricsPage
    /** Sort `-round|round|-score`. */
    suspend fun checkpoints(id: String, query: ListQuery = ListQuery()): Page<Checkpoint>
    suspend fun promote(id: String, request: Promote): Run
    suspend fun infer(id: String, request: InferRequest): InferResponse
    /** The zip of `GET /v1/runs/{id}/export`. */
    suspend fun export(id: String, round: Int? = null): ByteArray

    /** Filters: `run`, `node`, `kind`. Newest first. */
    suspend fun activity(query: ListQuery = ListQuery()): Page<ActivityItem>

    /**
     * One connection to `GET /v1/events`. [onOpen] runs once the control answered; the flow then
     * emits every event until the stream ends (it completes) or breaks (it throws). Reconnecting
     * is the caller's business ([EventHub]).
     */
    fun events(onOpen: suspend () -> Unit = {}): Flow<Event>
}

/** An answer of the control that is not a success: its `ApiError`, or the HTTP status alone. */
class ApiException(val status: Int, val code: String, override val message: String) : Exception(message) {
    val isConflict get() = status == 409
    val isNotFound get() = status == 404
}
