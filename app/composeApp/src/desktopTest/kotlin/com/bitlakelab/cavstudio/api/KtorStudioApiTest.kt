package com.bitlakelab.cavstudio.api

import com.bitlakelab.cavstudio.model.AnalyzeRequest
import com.bitlakelab.cavstudio.model.CreateArchitecture
import com.bitlakelab.cavstudio.model.CreateDataset
import com.bitlakelab.cavstudio.model.CreateEnrollCode
import com.bitlakelab.cavstudio.model.CreateRun
import com.bitlakelab.cavstudio.model.CreateVersion
import com.bitlakelab.cavstudio.model.DatasetKind
import com.bitlakelab.cavstudio.model.DatasetOp
import com.bitlakelab.cavstudio.model.DatasetSource
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.InferOp
import com.bitlakelab.cavstudio.model.InferRequest
import com.bitlakelab.cavstudio.model.InferResponse
import com.bitlakelab.cavstudio.model.MembershipChange
import com.bitlakelab.cavstudio.model.ArchitectureRef
import com.bitlakelab.cavstudio.model.NodeSelection
import com.bitlakelab.cavstudio.model.Promote
import com.bitlakelab.cavstudio.model.Recipes
import com.bitlakelab.cavstudio.model.StudioJson
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.model.UpdateNode
import com.bitlakelab.cavstudio.model.fixture
import com.bitlakelab.cavstudio.testing.Samples
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.MockRequestHandleScope
import io.ktor.client.engine.mock.respond
import io.ktor.client.request.HttpRequestData
import io.ktor.client.request.HttpResponseData
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.content.OutgoingContent
import io.ktor.http.content.TextContent
import io.ktor.http.headersOf
import io.ktor.utils.io.ByteReadChannel
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue

class KtorStudioApiTest {
    private data class Seen(val method: String, val path: String, val query: String, val auth: String?, val body: String?)

    private val seen = mutableListOf<Seen>()

    /** First element of a fixture array, as JSON text. */
    private fun one(name: String) = StudioJson.parseToJsonElement(fixture(name)).jsonArray.first().toString()
    private fun all(name: String) = fixture(name)

    private fun api(handler: suspend MockRequestHandleScope.(HttpRequestData) -> HttpResponseData): KtorStudioApi =
        KtorStudioApi("http://control:7700/", "secret", MockEngine { request ->
            val body = (request.body as? TextContent)?.text ?: (request.body as? OutgoingContent.ByteArrayContent)?.bytes()?.decodeToString()
            seen += Seen(request.method.value, request.url.encodedPath, request.url.encodedQuery, request.headers[HttpHeaders.Authorization], body)
            handler(request)
        })

    private fun MockRequestHandleScope.json(text: String, status: HttpStatusCode = HttpStatusCode.OK) =
        respond(text, status, headersOf(HttpHeaders.ContentType, "application/json"))

    /** Answers each route with its fixture, like the control would. */
    private val routes: suspend MockRequestHandleScope.(HttpRequestData) -> HttpResponseData = { request ->
        val path = request.url.encodedPath
        val method = request.method.value
        when {
            method == "DELETE" -> respond("", HttpStatusCode.NoContent)
            path == "/v1/status" -> json(one("Status"))
            path == "/v1/enroll-codes" && method == "POST" -> json(one("EnrollCodeCreated"))
            path == "/v1/enroll-codes" -> json(all("EnrollCode"))
            path == "/v1/nodes" -> json(all("Node"))
            path.endsWith("/system") -> json(all("SystemSample"))
            path.startsWith("/v1/nodes/") -> json(one("Node"))
            path == "/v1/templates" -> json(all("Template"))
            path == "/v1/architectures/analyze" -> json(one("Analysis"))
            path == "/v1/architectures" && method == "GET" -> json(all("Architecture"))
            path.startsWith("/v1/architectures") -> json(one("Architecture"))
            path == "/v1/datasets" && method == "GET" -> json(all("Dataset"))
            path.endsWith("/versions") -> json(StudioJson.parseToJsonElement(one("Dataset")).jsonObject["versions"]!!.jsonArray.first().toString())
            path.endsWith("/preview") -> json(one("DatasetPreview"))
            path.startsWith("/v1/datasets") -> json(one("Dataset"))
            path == "/v1/runs" && method == "GET" -> json(all("Run"))
            path.endsWith("/rounds") -> json(all("RoundRecord"))
            path.endsWith("/metrics") -> json(one("MetricsPage"))
            path.endsWith("/checkpoints") -> json(all("Checkpoint"))
            path.endsWith("/infer") -> json(one("InferResponse"))
            path.endsWith("/export") -> respond(byteArrayOf(0x50, 0x4b, 3, 4), HttpStatusCode.OK, headersOf(HttpHeaders.ContentType, "application/zip"))
            path.startsWith("/v1/runs") -> json(one("Run"))
            else -> respond("", HttpStatusCode.NotFound)
        }
    }

    @Test
    fun everyRouteHitsItsPathWithTheToken() = runTest {
        val api = api(routes)
        val recipe = Recipes.default(Task.EmbeddingSgns)
        api.status()
        api.createEnrollCode(CreateEnrollCode(listOf("lab"), 600, 2))
        api.enrollCodes()
        api.deleteEnrollCode("BCDF")
        api.nodes()
        api.node("n_1")
        api.updateNode("n_1", UpdateNode(name = "gpu"))
        api.revokeNode("n_1")
        api.nodeSystem("n_1", since = 42)
        api.templates()
        api.architectures()
        api.createArchitecture(CreateArchitecture("w", Samples.specSgns, "editor"))
        api.architecture("a_1")
        api.deleteArchitecture("a_1")
        api.analyze(AnalyzeRequest(Samples.specSgns, 5000, null, recipe))
        api.datasets()
        api.createDataset(CreateDataset("toy", DatasetKind.Text, DatasetSource.Synthetic("semantic_toy", 1000, 7)))
        api.dataset("d_1")
        api.deleteDataset("d_1")
        api.createVersion("d_1", CreateVersion("v_1", listOf(DatasetOp.Dedup), "clean"))
        api.preview("d_1", "v_1", limit = 5)
        api.runs()
        api.createRun(CreateRun("r", "v_1", ArchitectureRef.Template("word2vec"), recipe, NodeSelection(auto = true)))
        api.run("r_1")
        api.deleteRun("r_1")
        api.pauseRun("r_1")
        api.resumeRun("r_1")
        api.stopRun("r_1")
        api.changeMembers("r_1", MembershipChange(add = listOf("n_2")))
        api.rounds("r_1")
        api.metrics("r_1", since = 10, names = listOf("train/loss", "eval/holdout_loss"), node = "n_2")
        api.checkpoints("r_1")
        api.promote("r_1", Promote(4))
        api.infer("r_1", InferRequest(null, InferOp.Neighbors("cat", 5)))
        api.export("r_1", round = 3)

        val expected = listOf(
            "GET /v1/status", "POST /v1/enroll-codes", "GET /v1/enroll-codes", "DELETE /v1/enroll-codes/BCDF",
            "GET /v1/nodes", "GET /v1/nodes/n_1", "PATCH /v1/nodes/n_1", "DELETE /v1/nodes/n_1", "GET /v1/nodes/n_1/system?since=42",
            "GET /v1/templates", "GET /v1/architectures", "POST /v1/architectures", "GET /v1/architectures/a_1", "DELETE /v1/architectures/a_1",
            "POST /v1/architectures/analyze", "GET /v1/datasets", "POST /v1/datasets", "GET /v1/datasets/d_1", "DELETE /v1/datasets/d_1",
            "POST /v1/datasets/d_1/versions", "GET /v1/datasets/d_1/versions/v_1/preview?limit=5", "GET /v1/runs", "POST /v1/runs",
            "GET /v1/runs/r_1", "DELETE /v1/runs/r_1", "POST /v1/runs/r_1/pause", "POST /v1/runs/r_1/resume", "POST /v1/runs/r_1/stop",
            "PUT /v1/runs/r_1/members", "GET /v1/runs/r_1/rounds", "GET /v1/runs/r_1/metrics?since=10&names=train%2Floss%2Ceval%2Fholdout_loss&node=n_2",
            "GET /v1/runs/r_1/checkpoints", "POST /v1/runs/r_1/promote", "POST /v1/runs/r_1/infer", "GET /v1/runs/r_1/export?round=3",
        )
        assertEquals(expected, seen.map { it.method + " " + it.path + (if (it.query.isNotEmpty()) "?" + it.query else "") })
        assertTrue(seen.all { it.auth == "Bearer secret" })
    }

    @Test
    fun bodiesAreTheProtoJson() = runTest {
        val api = api(routes)
        api.updateNode("n_1", UpdateNode(drain = true))
        api.changeMembers("r_1", MembershipChange(remove = listOf("n_3")))
        api.infer("r_1", InferRequest(4, InferOp.Similarity("cat", "dog")))
        api.pauseRun("r_1")
        assertEquals("""{"name":null,"labels":null,"drain":true}""", seen[0].body)
        assertEquals("""{"add":[],"remove":["n_3"]}""", seen[1].body)
        assertEquals("""{"round":4,"op":"similarity","a":"cat","b":"dog"}""", seen[2].body)
        assertEquals("{}", seen[3].body)
    }

    @Test
    fun answersDecode() = runTest {
        val api = api(routes)
        assertEquals("1", api.status().apiVersion.substringBefore('.'))
        assertEquals("BCDF-GHJK", api.createEnrollCode(CreateEnrollCode()).enroll.code)
        assertEquals(2, api.nodes().size)
        assertIs<InferResponse.Neighbors>(api.infer("r", InferRequest(null, InferOp.Neighbors("cat", 3))))
        assertContentEquals(byteArrayOf(0x50, 0x4b, 3, 4), api.export("r", null))
        assertEquals("", seen.last().query, "no round → no query")
    }

    @Test
    fun pathSegmentsAreEncoded() = runTest {
        val api = api(routes)
        api.node("n 1/x")
        assertEquals("/v1/nodes/n%201%2Fx", seen.single().path)
    }

    @Test
    fun errorsCarryTheApiError() = runTest {
        val api = api { json("""{"code":"not_found","message":"no run r_9"}""", HttpStatusCode.NotFound) }
        val e = assertFailsWith<ApiException> { api.run("r_9") }
        assertEquals(404, e.status)
        assertEquals("not_found", e.code)
        assertEquals("no run r_9", e.message)
    }

    @Test
    fun errorsWithoutJsonStillReport() = runTest {
        val api = api { respond("upstream down", HttpStatusCode.BadGateway) }
        val e = assertFailsWith<ApiException> { api.nodes() }
        assertEquals(502, e.status)
        assertEquals("http_502", e.code)
        assertEquals("upstream down", e.message)
    }

    @Test
    fun unexpectedAnswersAreDecodeErrors() = runTest {
        val api = api { json("""{"nope":true}""") }
        val e = assertFailsWith<ApiException> { api.status() }
        assertEquals("decode", e.code)
    }

    @Test
    fun eventsStreamParsesSse() = runTest {
        val node = one("Node")
        val stream = buildString {
            append(": keep-alive\n\n")
            append("event: node_updated\ndata: {\"type\":\"node_updated\",\"node\":$node}\n\n")
            append("event: some_future_event\ndata: {\"type\":\"some_future_event\"}\n\n")
            append("event: node_removed\r\ndata: {\"node_id\":\"n_2\"}\r\n\r\n")
            append("event: enroll_code_used\ndata: {\"type\":\"enroll_code_used\",\ndata: \"code\":\"BCDF-****\",\"node_id\":\"n_7\"}\n\n")
        }
        var opened = 0
        val api = api { request ->
            assertEquals("text/event-stream", request.headers[HttpHeaders.Accept])
            respond(ByteReadChannel(stream), HttpStatusCode.OK, headersOf(HttpHeaders.ContentType, "text/event-stream"))
        }
        val events = api.events(onOpen = { opened++ }).take(3).toList()
        assertEquals(1, opened)
        assertIs<Event.NodeUpdated>(events[0])
        assertEquals(Event.NodeRemoved("n_2"), events[1])
        assertEquals(Event.EnrollCodeUsed("BCDF-****", "n_7"), events[2])
        assertEquals("/v1/events", seen.single().path)
    }

    @Test
    fun eventsFailOnHttpErrors() = runTest {
        val api = api { json("""{"code":"unauthorized","message":"bad token"}""", HttpStatusCode.Unauthorized) }
        val e = assertFailsWith<ApiException> { api.events().toList() }
        assertEquals(401, e.status)
    }
}

class SseParserTest {
    @Test
    fun dispatchesOnBlankLine() {
        val p = SseParser()
        assertNull(p.feed("event: metrics"))
        assertNull(p.feed("data: {\"a\":1}"))
        assertNull(p.feed("id: 7"))
        assertEquals(SseMessage("metrics", "{\"a\":1}", "7"), p.feed(""))
        assertNull(p.feed(""), "a second blank line dispatches nothing")
    }

    @Test
    fun joinsDataLinesAndSkipsComments() {
        val p = SseParser()
        p.feed(": ping")
        p.feed("data:first")
        p.feed("data:  second")
        p.feed("retry: 3000")
        assertEquals(SseMessage(null, "first\n second"), p.feed(""))
    }

    @Test
    fun resetsBetweenMessages() {
        val p = SseParser()
        p.feed("event: a"); p.feed("data: 1"); p.feed("")
        p.feed("data: 2")
        assertEquals(SseMessage(null, "2"), p.feed(""))
    }

    @Test
    fun decodeEventTakesTypeFromTheEventLine() {
        val e = decodeEvent(StudioJson, SseMessage("node_removed", """{"node_id":"n_1"}"""))
        assertEquals(Event.NodeRemoved("n_1"), e)
    }

    @Test
    fun decodeEventSkipsUnknownAndMalformed() {
        assertNull(decodeEvent(StudioJson, SseMessage("future", """{"x":1}""")))
        assertNull(decodeEvent(StudioJson, SseMessage("metrics", "not json")))
        assertNull(decodeEvent(StudioJson, SseMessage(null, "[1,2]")))
    }

    @Test
    fun everyFixtureEventDecodes() {
        val events = StudioJson.parseToJsonElement(fixture("Event")) as JsonArray
        for (e in events) {
            val type = (e as JsonObject)["type"]!!.toString().trim('"')
            val withoutType = JsonObject(e - "type").toString()
            assertTrue(decodeEvent(StudioJson, SseMessage(type, withoutType)) != null, type)
        }
    }
}
