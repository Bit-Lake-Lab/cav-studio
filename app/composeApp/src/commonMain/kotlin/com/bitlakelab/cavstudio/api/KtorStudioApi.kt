package com.bitlakelab.cavstudio.api

import com.bitlakelab.cavstudio.model.PretrainedBase
import com.bitlakelab.cavstudio.model.CreateBase
import com.bitlakelab.cavstudio.model.ActivityItem
import com.bitlakelab.cavstudio.model.Analysis
import com.bitlakelab.cavstudio.model.AnalyzeRequest
import com.bitlakelab.cavstudio.model.ApiError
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
import com.bitlakelab.cavstudio.model.StudioJson
import com.bitlakelab.cavstudio.model.SystemSample
import com.bitlakelab.cavstudio.model.Template
import com.bitlakelab.cavstudio.model.UpdateNode
import io.ktor.client.HttpClient
import io.ktor.client.engine.HttpClientEngine
import io.ktor.client.plugins.HttpTimeout
import io.ktor.client.plugins.HttpTimeoutConfig
import io.ktor.client.plugins.timeout
import io.ktor.client.request.HttpRequestBuilder
import io.ktor.client.request.header
import io.ktor.client.request.parameter
import io.ktor.client.request.prepareGet
import io.ktor.client.request.request
import io.ktor.client.request.setBody
import io.ktor.client.statement.HttpResponse
import io.ktor.client.statement.bodyAsBytes
import io.ktor.client.statement.bodyAsChannel
import io.ktor.client.statement.bodyAsText
import io.ktor.http.ContentType
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpMethod
import io.ktor.http.content.TextContent
import io.ktor.http.encodeURLPathPart
import io.ktor.http.isSuccess
import io.ktor.utils.io.readLine
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.serialization.KSerializer
import kotlinx.serialization.SerializationException
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.builtins.serializer
import kotlinx.serialization.json.Json

/** Large weights take a while to read and convert. */
private const val IMPORT_TIMEOUT_MS = 30 * 60_000L

/**
 * [StudioApi] over HTTP with ktor. [baseUrl] is the control's address (`http://host:7700`),
 * [token] its admin token. The engine is given so the desktop app uses OkHttp and tests a mock.
 * [language] is read on every request and sent as `Accept-Language` (template titles, analysis
 * messages), so switching the app's language takes effect on the next request.
 */
class KtorStudioApi(
    baseUrl: String,
    private val token: String,
    engine: HttpClientEngine,
    private val json: Json = StudioJson,
    private val language: () -> String = { "en" },
) : StudioApi, AutoCloseable {
    val baseUrl: String = baseUrl.trimEnd('/')

    private val client = HttpClient(engine) {
        expectSuccess = false
        install(HttpTimeout) {
            connectTimeoutMillis = 5_000
            requestTimeoutMillis = 120_000
            socketTimeoutMillis = 120_000
        }
    }

    override fun close() = client.close()

    // ───────────── plumbing ─────────────

    private fun url(vararg segments: String) =
        baseUrl + "/v1/" + segments.joinToString("/") { it.encodeURLPathPart() }

    private fun HttpRequestBuilder.auth() {
        if (token.isNotEmpty()) header(HttpHeaders.Authorization, "Bearer $token")
        header(HttpHeaders.AcceptLanguage, language())
    }

    private fun HttpRequestBuilder.list(query: ListQuery) {
        for ((key, value) in query.params()) parameter(key, value)
    }

    private suspend fun <T> page(url: String, item: KSerializer<T>, query: ListQuery): Page<T> =
        get(url, Page.serializer(item)) { list(query) }

    private suspend fun call(
        method: HttpMethod,
        url: String,
        body: String? = null,
        configure: HttpRequestBuilder.() -> Unit = {},
    ): HttpResponse {
        val response = client.request(url) {
            this.method = method
            auth()
            if (body != null) setBody(TextContent(body, ContentType.Application.Json))
            configure()
        }
        if (!response.status.isSuccess()) throw toException(response)
        return response
    }

    private suspend fun toException(response: HttpResponse): ApiException {
        val text = runCatching { response.bodyAsText() }.getOrDefault("")
        val error = runCatching { json.decodeFromString(ApiError.serializer(), text) }.getOrNull()
        val message = if (response.status.value == 413) {
            // the control's limits: 1 GiB for a new dataset, 16 MiB for any other body
            if (language().startsWith("es")) {
                "Demasiado grande para el control: un dataset admite hasta 1 GiB y el resto de envíos hasta 16 MiB. Para archivos grandes, usa la opción Ruta."
            } else {
                "Too large for the control: a dataset takes up to 1 GiB and any other request up to 16 MiB. For large files, use the Path option."
            }
        } else {
            error?.message ?: text.ifBlank { response.status.description }
        }
        return ApiException(
            status = response.status.value,
            code = error?.code ?: "http_${response.status.value}",
            message = message,
        )
    }

    private suspend fun <T> decode(response: HttpResponse, serializer: KSerializer<T>): T {
        val text = response.bodyAsText()
        return try {
            json.decodeFromString(serializer, text)
        } catch (e: SerializationException) {
            throw ApiException(response.status.value, "decode", "unexpected answer: ${e.message}")
        }
    }

    private suspend fun <T> get(url: String, serializer: KSerializer<T>, configure: HttpRequestBuilder.() -> Unit = {}): T =
        decode(call(HttpMethod.Get, url, configure = configure), serializer)

    private suspend fun <B, T> send(method: HttpMethod, url: String, bodySerializer: KSerializer<B>, body: B, serializer: KSerializer<T>): T =
        decode(call(method, url, json.encodeToString(bodySerializer, body)), serializer)

    private suspend fun <T> post(url: String, serializer: KSerializer<T>): T =
        decode(call(HttpMethod.Post, url, "{}"), serializer)

    private suspend fun delete(url: String) {
        call(HttpMethod.Delete, url)
    }

    // ───────────── status, enrollment, nodes ─────────────

    override suspend fun status(): Status = get(url("status"), Status.serializer())

    override suspend fun createEnrollCode(request: CreateEnrollCode): EnrollCodeCreated =
        send(HttpMethod.Post, url("enroll-codes"), CreateEnrollCode.serializer(), request, EnrollCodeCreated.serializer())

    override suspend fun enrollCodes(query: ListQuery): Page<EnrollCode> = page(url("enroll-codes"), EnrollCode.serializer(), query)

    override suspend fun deleteEnrollCode(prefix: String) = delete(url("enroll-codes", prefix))

    override suspend fun nodes(query: ListQuery): Page<Node> = page(url("nodes"), Node.serializer(), query)

    override suspend fun node(id: String): Node = get(url("nodes", id), Node.serializer())

    override suspend fun updateNode(id: String, update: UpdateNode): Node =
        send(HttpMethod.Patch, url("nodes", id), UpdateNode.serializer(), update, Node.serializer())

    override suspend fun revokeNode(id: String) = delete(url("nodes", id))

    override suspend fun nodeSystem(id: String, since: Long?): List<SystemSample> =
        get(url("nodes", id, "system"), ListSerializer(SystemSample.serializer())) { since?.let { parameter("since", it) } }

    override suspend fun labels(query: ListQuery): Page<String> = page(url("labels"), String.serializer(), query)

    // ───────────── architectures ─────────────

    override suspend fun templates(query: ListQuery): Page<Template> = page(url("templates"), Template.serializer(), query)

    override suspend fun template(id: String): Template = get(url("templates", id), Template.serializer())

    override suspend fun architectures(query: ListQuery): Page<Architecture> = page(url("architectures"), Architecture.serializer(), query)

    override suspend fun createArchitecture(request: CreateArchitecture): Architecture =
        send(HttpMethod.Post, url("architectures"), CreateArchitecture.serializer(), request, Architecture.serializer())

    override suspend fun architecture(id: String): Architecture = get(url("architectures", id), Architecture.serializer())

    override suspend fun deleteArchitecture(id: String) = delete(url("architectures", id))

    override suspend fun analyze(request: AnalyzeRequest): Analysis =
        send(HttpMethod.Post, url("architectures", "analyze"), AnalyzeRequest.serializer(), request, Analysis.serializer())

    // ───────────── pretrained bases ─────────────

    override suspend fun bases(query: ListQuery): Page<PretrainedBase> = page(url("bases"), PretrainedBase.serializer(), query)

    override suspend fun createBase(request: CreateBase): PretrainedBase {
        val body = json.encodeToString(CreateBase.serializer(), request)
        // the answer comes once every weight is read and written
        val response = call(HttpMethod.Post, url("bases"), body) {
            timeout { requestTimeoutMillis = IMPORT_TIMEOUT_MS; socketTimeoutMillis = IMPORT_TIMEOUT_MS }
        }
        return decode(response, PretrainedBase.serializer())
    }

    override suspend fun base(id: String): PretrainedBase = get(url("bases", id), PretrainedBase.serializer())

    override suspend fun deleteBase(id: String) = delete(url("bases", id))

    // ───────────── datasets ─────────────

    override suspend fun datasets(query: ListQuery): Page<Dataset> = page(url("datasets"), Dataset.serializer(), query)

    override suspend fun createDataset(request: CreateDataset): Dataset =
        send(HttpMethod.Post, url("datasets"), CreateDataset.serializer(), request, Dataset.serializer())

    override suspend fun dataset(id: String): Dataset = get(url("datasets", id), Dataset.serializer())

    override suspend fun deleteDataset(id: String) = delete(url("datasets", id))

    override suspend fun versions(datasetId: String, query: ListQuery): Page<DatasetVersion> =
        page(url("datasets", datasetId, "versions"), DatasetVersion.serializer(), query)

    override suspend fun version(datasetId: String, versionId: String): DatasetVersion =
        get(url("datasets", datasetId, "versions", versionId), DatasetVersion.serializer())

    override suspend fun createVersion(datasetId: String, request: CreateVersion): DatasetVersion =
        send(HttpMethod.Post, url("datasets", datasetId, "versions"), CreateVersion.serializer(), request, DatasetVersion.serializer())

    override suspend fun preview(datasetId: String, versionId: String, split: String, q: String, cursor: String?, limit: Int): DatasetPreview =
        get(url("datasets", datasetId, "versions", versionId, "preview"), DatasetPreview.serializer()) {
            if (split != "all") parameter("split", split)
            if (q.isNotBlank()) parameter("q", q.trim())
            cursor?.let { parameter("cursor", it) }
            parameter("limit", limit)
        }

    // ───────────── runs ─────────────

    override suspend fun runs(query: ListQuery): Page<Run> = page(url("runs"), Run.serializer(), query)

    override suspend fun createRun(request: CreateRun): Run =
        send(HttpMethod.Post, url("runs"), CreateRun.serializer(), request, Run.serializer())

    override suspend fun run(id: String): Run = get(url("runs", id), Run.serializer())

    override suspend fun deleteRun(id: String) = delete(url("runs", id))

    override suspend fun pauseRun(id: String): Run = post(url("runs", id, "pause"), Run.serializer())

    override suspend fun resumeRun(id: String): Run = post(url("runs", id, "resume"), Run.serializer())

    override suspend fun stopRun(id: String): Run = post(url("runs", id, "stop"), Run.serializer())

    override suspend fun changeMembers(id: String, change: MembershipChange): Run =
        send(HttpMethod.Put, url("runs", id, "members"), MembershipChange.serializer(), change, Run.serializer())

    override suspend fun rounds(id: String, query: ListQuery): Page<RoundRecord> = page(url("runs", id, "rounds"), RoundRecord.serializer(), query)

    override suspend fun round(id: String, round: Int): RoundRecord = get(url("runs", id, "rounds", round.toString()), RoundRecord.serializer())

    override suspend fun series(id: String, names: List<String>, node: String, maxPoints: Int, fromStep: Long?, toStep: Long?): SeriesSet =
        get(url("runs", id, "series"), SeriesSet.serializer()) {
            parameter("names", names.joinToString(","))
            parameter("node", node)
            parameter("max_points", maxPoints)
            fromStep?.let { parameter("from_step", it) }
            toStep?.let { parameter("to_step", it) }
        }

    override suspend fun metrics(id: String, since: Long, names: List<String>?, node: String?, limit: Int?): MetricsPage =
        get(url("runs", id, "metrics"), MetricsPage.serializer()) {
            parameter("since", since)
            if (!names.isNullOrEmpty()) parameter("names", names.joinToString(","))
            if (node != null) parameter("node", node)
            if (limit != null) parameter("limit", limit)
        }

    override suspend fun checkpoints(id: String, query: ListQuery): Page<Checkpoint> = page(url("runs", id, "checkpoints"), Checkpoint.serializer(), query)

    override suspend fun promote(id: String, request: Promote): Run =
        send(HttpMethod.Post, url("runs", id, "promote"), Promote.serializer(), request, Run.serializer())

    override suspend fun infer(id: String, request: InferRequest): InferResponse =
        send(HttpMethod.Post, url("runs", id, "infer"), InferRequest.serializer(), request, InferResponse.serializer())

    override suspend fun export(id: String, round: Int?): ByteArray =
        call(HttpMethod.Get, url("runs", id, "export")) { round?.let { parameter("round", it) } }.bodyAsBytes()

    override suspend fun activity(query: ListQuery): Page<ActivityItem> = page(url("activity"), ActivityItem.serializer(), query)

    // ───────────── events ─────────────

    override fun events(onOpen: suspend () -> Unit): Flow<Event> = channelFlow {
        client.prepareGet(url("events")) {
            auth()
            header(HttpHeaders.Accept, "text/event-stream")
            timeout {
                requestTimeoutMillis = HttpTimeoutConfig.INFINITE_TIMEOUT_MS
                // the control sends a keep-alive every 15 s: three missed ones mean the link is dead
                socketTimeoutMillis = 45_000
            }
        }.execute { response ->
            if (!response.status.isSuccess()) throw toException(response)
            onOpen()
            val channel = response.bodyAsChannel()
            val parser = SseParser()
            while (true) {
                val line = channel.readLine() ?: break
                val message = parser.feed(line) ?: continue
                decodeEvent(json, message)?.let { send(it) }
            }
        }
    }
}
