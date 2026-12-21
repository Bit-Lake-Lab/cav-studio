package com.bitlakelab.cavstudio.api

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
import com.bitlakelab.cavstudio.model.Promote
import com.bitlakelab.cavstudio.model.RoundRecord
import com.bitlakelab.cavstudio.model.Run
import com.bitlakelab.cavstudio.model.Status
import com.bitlakelab.cavstudio.model.SystemSample
import com.bitlakelab.cavstudio.model.Template
import com.bitlakelab.cavstudio.model.UpdateNode
import kotlinx.coroutines.flow.Flow

/** Every admin route of docs/API.md. */
interface StudioApi {
    suspend fun status(): Status

    suspend fun createEnrollCode(request: CreateEnrollCode): EnrollCodeCreated
    suspend fun enrollCodes(): List<EnrollCode>
    suspend fun deleteEnrollCode(prefix: String)

    suspend fun nodes(): List<Node>
    suspend fun node(id: String): Node
    suspend fun updateNode(id: String, update: UpdateNode): Node
    suspend fun revokeNode(id: String)
    suspend fun nodeSystem(id: String, since: Long? = null): List<SystemSample>

    suspend fun templates(): List<Template>
    suspend fun architectures(): List<Architecture>
    suspend fun createArchitecture(request: CreateArchitecture): Architecture
    suspend fun architecture(id: String): Architecture
    suspend fun deleteArchitecture(id: String)
    suspend fun analyze(request: AnalyzeRequest): Analysis

    suspend fun datasets(): List<Dataset>
    suspend fun createDataset(request: CreateDataset): Dataset
    suspend fun dataset(id: String): Dataset
    suspend fun deleteDataset(id: String)
    suspend fun createVersion(datasetId: String, request: CreateVersion): DatasetVersion
    suspend fun preview(datasetId: String, versionId: String, limit: Int = 20): DatasetPreview

    suspend fun runs(): List<Run>
    suspend fun createRun(request: CreateRun): Run
    suspend fun run(id: String): Run
    suspend fun deleteRun(id: String)
    suspend fun pauseRun(id: String): Run
    suspend fun resumeRun(id: String): Run
    suspend fun stopRun(id: String): Run
    suspend fun changeMembers(id: String, change: MembershipChange): Run
    suspend fun rounds(id: String): List<RoundRecord>
    suspend fun metrics(id: String, since: Long = 0, names: List<String>? = null, node: String? = null): MetricsPage
    suspend fun checkpoints(id: String): List<Checkpoint>
    suspend fun promote(id: String, request: Promote): Run
    suspend fun infer(id: String, request: InferRequest): InferResponse
    /** The zip of `GET /v1/runs/{id}/export`. */
    suspend fun export(id: String, round: Int? = null): ByteArray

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
