package com.bitlakelab.cavstudio.api

import com.bitlakelab.cavstudio.model.BaseSource
import com.bitlakelab.cavstudio.model.CreateBase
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
    private data class Seen(val method: String, val path: String, val query: String, val auth: String?, val body: String?, val language: String? = null)

    private val seen = mutableListOf<Seen>()

    /** First element of a fixture array, as JSON text. */
    private fun one(name: String) = StudioJson.parseToJsonElement(fixture(name)).jsonArray.first().toString()
    private fun all(name: String) = fixture(name)

    /** A last page holding every element of a fixture array. */
    private fun page(name: String): String {
        val items = StudioJson.parseToJsonElement(fixture(name)).jsonArray
        return """{"items":$items,"next_cursor":null,"total":${items.size}}"""
    }

    private var language = "es"

    private fun api(handler: suspend MockRequestHandleScope.(HttpRequestData) -> HttpResponseData): KtorStudioApi =
        KtorStudioApi("http://control:7700/", "secret", MockEngine { request ->
            val body = (request.body as? TextContent)?.text ?: (request.body as? OutgoingContent.ByteArrayContent)?.bytes()?.decodeToString()
            seen += Seen(request.method.value, request.url.encodedPath, request.url.encodedQuery, request.headers[HttpHeaders.Authorization], body, request.headers[HttpHeaders.AcceptLanguage])
            handler(request)
        }, language = { language })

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
            path == "/v1/enroll-codes" -> json(page("EnrollCode"))
            path == "/v1/nodes" -> json(one("PageNode"))
            path.endsWith("/system") -> json(all("SystemSample"))
            path.startsWith("/v1/nodes/") -> json(one("Node"))
            path == "/v1/labels" -> json(one("PageString"))
            path == "/v1/templates" -> json(one("PageTemplate"))
            path.startsWith("/v1/templates/") -> json(one("Template"))
            path == "/v1/architectures/analyze" -> json(one("Analysis"))
            path == "/v1/architectures" && method == "GET" -> json(page("Architecture"))
            path.startsWith("/v1/architectures") -> json(one("Architecture"))
            path == "/v1/bases" && method == "GET" -> json(page("PretrainedBase"))
            path.startsWith("/v1/bases") -> json(one("PretrainedBase"))
            path == "/v1/datasets" && method == "GET" -> json(page("Dataset"))
            path.endsWith("/versions") && method == "GET" -> json(page("DatasetVersion"))
            path.endsWith("/versions") || path.contains("/versions/") && !path.endsWith("/preview") -> json(one("DatasetVersion"))
            path.endsWith("/preview") -> json(one("DatasetPreview"))
            path.startsWith("/v1/datasets") -> json(one("Dataset"))
            path == "/v1/runs" && method == "GET" -> json(one("PageRun"))
            path.endsWith("/rounds") -> json(page("RoundRecord"))
            path.contains("/rounds/") -> json(one("RoundRecord"))
            path.endsWith("/series") -> json(one("SeriesSet"))
            path.endsWith("/metrics") -> json(one("MetricsPage"))
            path.endsWith("/checkpoints") -> json(page("Checkpoint"))
            path.endsWith("/infer") -> json(one("InferResponse"))
            path.endsWith("/export") -> respond(byteArrayOf(0x50, 0x4b, 3, 4), HttpStatusCode.OK, headersOf(HttpHeaders.ContentType, "application/zip"))
            path == "/v1/activity" -> json(page("ActivityItem"))
            path.startsWith("/v1/runs") -> json(one("Run"))
            else -> respond("", HttpStatusCode.NotFound)
        }
    }

    @Test
    fun everyRouteHitsItsPathWithTheTokenAndTheLanguage() = runTest {
        val api = api(routes)
        val recipe = Recipes.default(Task.EmbeddingSgns)
        val nodes = ListQuery(q = "gpu box", filters = mapOf("state" to listOf("online", "busy"), "engine" to listOf("pytorch"), "label" to emptyList()), sort = "-gflops", cursor = "c_2", limit = 20)
        api.status()
        api.createEnrollCode(CreateEnrollCode(listOf("lab"), 600, 2))
        api.enrollCodes(ListQuery(filters = mapOf("state" to listOf("active")), limit = 20))
        api.deleteEnrollCode("BCDF")
        api.nodes(nodes)
        api.node("n_1")
        api.updateNode("n_1", UpdateNode(name = "gpu"))
        api.revokeNode("n_1")
        api.nodeSystem("n_1", since = 42)
        api.labels(ListQuery(q = "la"))
        api.templates(ListQuery(filters = mapOf("family" to listOf("llm", "moe"), "trainable" to listOf("true")), sort = "params"))
        api.template("llama-tiny")
        api.architectures(ListQuery(filters = mapOf("source" to listOf("template")), sort = "-created"))
        api.createArchitecture(CreateArchitecture("w", Samples.specSgns, "user"))
        api.architecture("a_1")
        api.deleteArchitecture("a_1")
        api.analyze(AnalyzeRequest(Samples.specSgns, 5000, null, recipe))
        api.bases(ListQuery(filters = mapOf("task" to listOf("classifier")), sort = "name"))
        api.createBase(CreateBase("mmBERT", BaseSource.Path("/models/mmbert")))
        api.base("ba_1")
        api.deleteBase("ba_1")
        api.datasets(ListQuery(filters = mapOf("kind" to listOf("text"))))
        api.createDataset(CreateDataset("toy", DatasetKind.Text, DatasetSource.Synthetic("semantic_toy", 1000, 7)))
        api.dataset("d_1")
        api.deleteDataset("d_1")
        api.versions("d_1", ListQuery(q = "clean", sort = "-created"))
        api.version("d_1", "v_1")
        api.createVersion("d_1", CreateVersion("v_1", listOf(DatasetOp.Dedup), "clean"))
        api.preview("d_1", "v_1", split = "holdout", q = "cat", cursor = "40", limit = 20)
        api.runs(ListQuery(filters = mapOf("state" to listOf("running"), "task" to listOf("causal_lm")), sort = "-updated", limit = 6))
        api.createRun(CreateRun("r", "v_1", ArchitectureRef.Template("word2vec"), recipe, NodeSelection(auto = true)))
        api.run("r_1")
        api.deleteRun("r_1")
        api.pauseRun("r_1")
        api.resumeRun("r_1")
        api.stopRun("r_1")
        api.changeMembers("r_1", MembershipChange(add = listOf("n_2")))
        api.rounds("r_1", ListQuery(filters = mapOf("outcome" to listOf("timeout")), sort = "-round", limit = 20))
        api.round("r_1", 7)
        api.series("r_1", listOf("train/loss", "train/tokens_per_sec"), node = "all", maxPoints = 600, fromStep = 100)
        api.metrics("r_1", since = 10, names = listOf("train/loss", "eval/holdout_loss"), node = "n_2")
        api.checkpoints("r_1", ListQuery(sort = "-score"))
        api.promote("r_1", Promote(4))
        api.infer("r_1", InferRequest(null, InferOp.Generate("Once", 32, 0.8, 40)))
        api.export("r_1", round = 3)
        api.activity(ListQuery(filters = mapOf("run" to listOf("r_1")), limit = 30))

        val expected = listOf(
            "GET /v1/status", "POST /v1/enroll-codes", "GET /v1/enroll-codes?state=active&limit=20", "DELETE /v1/enroll-codes/BCDF",
            "GET /v1/nodes?q=gpu+box&engine=pytorch&state=online%2Cbusy&sort=-gflops&cursor=c_2&limit=20",
            "GET /v1/nodes/n_1", "PATCH /v1/nodes/n_1", "DELETE /v1/nodes/n_1", "GET /v1/nodes/n_1/system?since=42",
            "GET /v1/labels?q=la&limit=50",
            "GET /v1/templates?family=llm%2Cmoe&trainable=true&sort=params&limit=50", "GET /v1/templates/llama-tiny",
            "GET /v1/architectures?source=template&sort=-created&limit=50", "POST /v1/architectures", "GET /v1/architectures/a_1", "DELETE /v1/architectures/a_1",
            "POST /v1/architectures/analyze",
            "GET /v1/bases?task=classifier&sort=name&limit=50", "POST /v1/bases", "GET /v1/bases/ba_1", "DELETE /v1/bases/ba_1",
            "GET /v1/datasets?kind=text&limit=50", "POST /v1/datasets", "GET /v1/datasets/d_1", "DELETE /v1/datasets/d_1",
            "GET /v1/datasets/d_1/versions?q=clean&sort=-created&limit=50", "GET /v1/datasets/d_1/versions/v_1",
            "POST /v1/datasets/d_1/versions", "GET /v1/datasets/d_1/versions/v_1/preview?split=holdout&q=cat&cursor=40&limit=20",
            "GET /v1/runs?state=running&task=causal_lm&sort=-updated&limit=6", "POST /v1/runs",
            "GET /v1/runs/r_1", "DELETE /v1/runs/r_1", "POST /v1/runs/r_1/pause", "POST /v1/runs/r_1/resume", "POST /v1/runs/r_1/stop",
            "PUT /v1/runs/r_1/members", "GET /v1/runs/r_1/rounds?outcome=timeout&sort=-round&limit=20", "GET /v1/runs/r_1/rounds/7",
            "GET /v1/runs/r_1/series?names=train%2Floss%2Ctrain%2Ftokens_per_sec&node=all&max_points=600&from_step=100",
            "GET /v1/runs/r_1/metrics?since=10&names=train%2Floss%2Ceval%2Fholdout_loss&node=n_2",
            "GET /v1/runs/r_1/checkpoints?sort=-score&limit=50", "POST /v1/runs/r_1/promote", "POST /v1/runs/r_1/infer", "GET /v1/runs/r_1/export?round=3",
            "GET /v1/activity?run=r_1&limit=30",
        )
        assertEquals(expected, seen.map { it.method + " " + it.path + (if (it.query.isNotEmpty()) "?" + it.query else "") })
        assertTrue(seen.all { it.auth == "Bearer secret" })
        assertTrue(seen.all { it.language == "es" }, "every request names the interface language")
    }

    @Test
    fun theLanguageIsReadOnEveryRequest() = runTest {
        val api = api(routes)
        api.templates()
        language = "en"
        api.templates()
        assertEquals(listOf("es", "en"), seen.map { it.language })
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
        assertEquals(com.bitlakelab.cavstudio.model.API_MAJOR, api.status().apiVersion.substringBefore('.'))
        assertEquals("BCDF-GHJK", api.createEnrollCode(CreateEnrollCode()).enroll.code)
        val nodes = api.nodes()
        assertEquals(2, nodes.items.size)
        assertEquals("c_2", nodes.nextCursor)
        assertEquals(7L, nodes.total)
        assertEquals(listOf("cpu", "docker"), api.labels().items)
        val runs = api.runs()
        assertEquals("c_r", runs.nextCursor)
        assertNull(runs.total, "a control that cannot count says so")
        assertTrue(api.series("r", listOf("train/loss")).series.isNotEmpty())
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
