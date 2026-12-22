package com.bitlakelab.cavstudio.live

import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextClearance
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.performTextReplacement
import com.bitlakelab.cavstudio.api.KtorStudioApi
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.app.AppSettings
import com.bitlakelab.cavstudio.data.LinkState
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.desktop.ControlLauncher
import com.bitlakelab.cavstudio.model.CreateEnrollCode
import com.bitlakelab.cavstudio.model.DatasetSource
import com.bitlakelab.cavstudio.model.InferOp
import com.bitlakelab.cavstudio.model.InferRequest
import com.bitlakelab.cavstudio.model.InferResponse
import com.bitlakelab.cavstudio.model.MetricNames
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.model.TextSplit
import com.bitlakelab.cavstudio.ui.FakePlatform
import com.bitlakelab.cavstudio.ui.Screen
import com.bitlakelab.cavstudio.ui.UiState
import com.bitlakelab.cavstudio.ui.exists
import com.bitlakelab.cavstudio.ui.shoot
import com.bitlakelab.cavstudio.ui.useLanguage
import com.bitlakelab.cavstudio.ui.waitFor
import io.ktor.client.engine.okhttp.OkHttp
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.Assume.assumeTrue
import java.io.File
import java.net.ServerSocket
import java.nio.file.Files
import java.util.concurrent.TimeUnit
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

/**
 * A language model end to end against a real control and real agents, all from the screens: the
 * template catalog in Spanish (family, search, llama-tiny with its nested groups in the editor), a
 * dataset of the sample stories from a folder (`path` source), a run from the wizard with the quick
 * preset, its bounded charts (train loss, held-out perplexity) and the Playground generating and
 * scoring text. Screens go to `build/screens/lm-*.png`.
 *
 * Opt-in: `-Pcavstudio.live=<rust/target/release>`; `-Pcavstudio.live.rounds=<n>` changes the
 * rounds of the run (4 by default).
 */
@OptIn(ExperimentalTestApi::class)
class LiveLmTest {
    private val bins = System.getProperty("cavstudio.live")?.takeIf { it.isNotBlank() }?.let(::File)
    private val rounds = System.getProperty("cavstudio.live.rounds")?.toIntOrNull() ?: 4

    @Test
    fun trainsAndTriesALanguageModelLive() {
        val rig = bins?.let { LiveRig(it, "lm") }
        assumeTrue("set -Pcavstudio.live=<rust/target/release>", rig != null && rig.binary("cav-studio-control").canExecute())
        rig!!
        useLanguage("es")
        val stories = File(rig.repo, "samples/llm/stories/es")
        val home = File(System.getProperty("cavstudio.home") ?: "build/tmp/test-home").apply { mkdirs() }
        val root = Files.createTempDirectory(home.toPath(), "lm-").toFile()
        val port = ServerSocket(0).use { it.localPort }
        val launcher = ControlLauncher({ File(root, "control") }, { listOf(rig.binary("cav-studio-control").path) })
        val agents = mutableListOf<Process>()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        try {
            val connection = runBlocking { launcher.connect(AppSettings(dataDir = File(root, "control").path, port = port)) { println("control: $it") } }
            rig.connection = connection
            val raw = KtorStudioApi(connection.url, connection.token, OkHttp.create(), language = { "es" })
            val english = KtorStudioApi(connection.url, connection.token, OkHttp.create(), language = { "en" })
            val api = Recording(raw)
            val studio = Studio(api, scope) { System.currentTimeMillis() }
            runBlocking { studio.refreshAll() }
            studio.start()
            rig.await("live link", 10) { studio.link.value == LinkState.Live }

            val code = runBlocking { raw.createEnrollCode(CreateEnrollCode(listOf("lab"), 600, 2)) }.enroll.code
            agents += rig.join(root, 1, connection.url, code)
            agents += rig.join(root, 2, connection.url, code)
            fun online() = runBlocking { raw.nodes(ListQuery(limit = 10)).items }.filter { it.state == NodeState.Online || it.state == NodeState.Busy }
            rig.await("2 agents online", 120) { online().size == 2 }
            rig.await("calibrations", 120) { online().all { it.calibration != null } }

            // ── the catalog speaks the reader's language ──
            val catalog = runBlocking { raw.templates(ListQuery(limit = 500)) }.items
            val lms = catalog.filter { it.spec.task == Task.CausalLm }
            val llama = runBlocking { raw.template("llama-tiny") }
            val llamaEn = runBlocking { english.template("llama-tiny") }
            println("lm: ${catalog.size} templates, ${lms.size} language models: ${lms.joinToString { it.id }}")
            println("lm: llama-tiny es «${llama.title}: ${llama.description}»")
            println("lm: llama-tiny en «${llamaEn.title}: ${llamaEn.description}»")
            assertNotEquals(llamaEn.description, llama.description, "the description follows Accept-Language")

            // ── Plantilla: family, search, llama-tiny into the editor with its nested groups ──
            rig.ui(studio, UiState(Screen.Architectures), height = 1300) {
                waitFor("block-0", 20_000)
                onNodeWithTag("arch-template").performClick()
                waitFor("template-picker-list", 10_000)
                Thread.sleep(800)
                shoot("lm-01-catalog")
                onNodeWithTag("template-picker-filter-family-llm").performClick()
                waitUntil(timeoutMillis = 10_000) { api.of("templates").lastOrNull()?.filters?.get("family") == listOf("llm") }
                waitFor("template-picker-item-llama-tiny", 10_000)
                onNodeWithTag("template-picker-search").performTextInput("llama")
                waitUntil(timeoutMillis = 10_000) { api.of("templates").lastOrNull()?.q == "llama" }
                onNodeWithTag("template-picker-item-llama-tiny").performClick()
                waitFor("template-detail")
                Thread.sleep(1500)
                shoot("lm-02-catalog-llama")
                onNodeWithTag("template-use").performClick()
                waitUntil { !exists("template-picker") }
                waitFor("block-1.0.1", 10_000)
                // the analysis shown is llama's (another architecture's is dropped on load)
                waitUntil(timeoutMillis = 20_000) { exists("analysis-params") && text("analysis-params").endsWith("M") }
                println("lm: editor analysis ${text("analysis-params", merged = true)}")
                Thread.sleep(800)
                shoot("lm-03-editor-llama")
            }

            // ── Datos: the stories from a folder, one record per paragraph ──
            rig.ui(studio, UiState(Screen.Data), platform = FakePlatform(pickedPath = stories.path)) {
                onNodeWithTag("new-dataset").performClick()
                waitFor("create-dataset")
                onNodeWithTag("source-Path").performClick()
                onNodeWithTag("pick-folder").performClick()
                waitUntil { onAllNodes(hasText("stories/es", substring = true)).fetchSemanticsNodes().isNotEmpty() }
                onNodeWithTag("split-Paragraphs").performClick()
                onNodeWithTag("dataset-name").performTextReplacement("cuentos")
                shoot("lm-04-dataset-path")
                onNodeWithTag("create-dataset-ok").performClick()
                waitUntil(timeoutMillis = 60_000) { !exists("create-dataset") }
            }
            val dataset = runBlocking { raw.datasets(ListQuery(q = "cuentos", limit = 5)) }.items.single()
            val body = api.created.single()
            println("lm: dataset ${dataset.name}: ${dataset.latest?.stats?.records} records from ${body.source}")
            assertTrue(body.source.let { it is DatasetSource.Path && it.split == TextSplit.Paragraphs && it.path == stories.path }, "a path source split by paragraphs")
            assertTrue((dataset.latest?.stats?.records ?: 0) >= 1_000)

            // ── Entrenamientos: llama-tiny, the quick preset, a few rounds, from the wizard ──
            rig.ui(studio, UiState(Screen.Runs), height = 1300) {
                onNodeWithTag("new-run").performClick()
                waitFor("wizard-catalog", 20_000)
                onNodeWithTag("wizard-catalog").performClick()
                waitFor("template-picker-list", 10_000)
                onNodeWithTag("template-picker-search").performTextInput("llama")
                waitFor("template-picker-item-llama-tiny", 10_000)
                onNodeWithTag("template-picker-item-llama-tiny").performClick()
                waitFor("template-use")
                onNodeWithTag("template-use").performClick()
                waitUntil { !exists("template-picker") }
                // guided: the data (the latest text dataset is already chosen), the preset, the instances, the review
                onNodeWithTag("wizard-next").performClick()
                waitFor("wizard-dataset")
                waitUntil(timeoutMillis = 10_000) { exists("wizard-version-summary") }
                onNodeWithTag("wizard-next").performClick()
                waitFor("preset-quick", 10_000)
                onNodeWithTag("preset-quick").performClick()
                onNodeWithTag("recipe-rounds").performScrollTo().performTextClearance()
                onNodeWithTag("recipe-rounds").performTextInput(rounds.toString())
                Thread.sleep(500)
                shoot("lm-05-wizard-recipe")
                onNodeWithTag("wizard-next").performClick()
                onNodeWithTag("wizard-next").performClick()
                waitFor("wizard-create", 10_000)
                Thread.sleep(500)
                shoot("lm-05b-wizard-review")
                onNodeWithTag("wizard-create").performClick()
                waitUntil(timeoutMillis = 20_000) { runBlocking { raw.runs(ListQuery(limit = 5)) }.items.isNotEmpty() }
            }
            val run = runBlocking { raw.runs(ListQuery(limit = 5)) }.items.single()
            assertEquals(Task.CausalLm, run.architecture.task)
            assertEquals(rounds, run.recipe.rounds)
            println("lm: run ${run.id}: ${run.params} params, recipe ${run.recipe.rounds} × ${run.recipe.innerSteps}, tokenizer ${run.recipe.tokenizer}, lm ${run.recipe.lm}")

            // a look while it trains, then the end
            rig.await("round 1", 900) { runBlocking { raw.run(run.id) }.let { it.round >= 1 || !it.state.active } }
            rig.ui(studio, UiState(Screen.RunDetail(run.id)), height = 2300) {
                waitFor("chart-train-loss", 20_000)
                Thread.sleep(2500)
                shoot("lm-06-run-training")
            }
            rig.await("run finished", 60L * 30) { !runBlocking { raw.run(run.id) }.state.active }
            val done = runBlocking { raw.run(run.id) }
            println("lm: ${done.state}, round ${done.round}, best ${done.best}, error ${done.error}")
            assertEquals(RunState.Completed, done.state, done.error.orEmpty())
            val best = assertNotNull(done.best?.perplexity, "held-out perplexity")
            assertTrue(best.isFinite() && best > 1.0)
            val last = runBlocking { raw.rounds(run.id, ListQuery(limit = 1)) }.items.first()
            println("lm: round ${last.round} members ${last.members.map { "${it.nodeId} ${it.engine} ${it.device} ${it.tokensPerSec?.let { t -> "%.0f tok/s".format(t) }}" }}")
            assertTrue(last.members.all { (it.tokensPerSec ?: 0.0) > 0 }, "tokens per second from every member")
            val loss = runBlocking { raw.series(run.id, listOf(MetricNames.TRAIN_LOSS), node = "all", maxPoints = 600) }.series
            val ppl = runBlocking { raw.series(run.id, listOf(MetricNames.EVAL_PERPLEXITY), node = "run", maxPoints = 600) }.series
            println("lm: train loss ${loss.map { "${it.points.size} of ${it.totalPoints}" }}, perplexity ${ppl.flatMap { it.points }.map { "%.1f".format(it.value) }}")
            assertTrue(loss.isNotEmpty() && loss.all { it.points.size <= 600 })
            assertTrue(ppl.flatMap { it.points }.isNotEmpty(), "the perplexity series")

            rig.ui(studio, UiState(Screen.RunDetail(run.id)), height = 2300) {
                waitFor("chart-perplexity", 20_000)
                waitUntil(timeoutMillis = 20_000) { api.series.isNotEmpty() }
                Thread.sleep(2500)
                assertTrue(api.series.all { it <= 600 }, "charts ask for bounded series: ${api.series}")
                shoot("lm-07-run-detail")
            }

            // ── Probar: generate from the best round, and score a text ──
            val direct = runBlocking { raw.infer(run.id, InferRequest(null, InferOp.Generate("Había una vez una tortuga", 40, 0.8, 40, 7))) }
            println("lm: generate (API) $direct")
            assertTrue(direct is InferResponse.Generate && direct.text.isNotBlank())
            rig.ui(studio, UiState(Screen.Panel).apply { openPlayground(run.id, null) }, height = 1300) {
                waitFor("generate-prompt", 20_000)
                onNodeWithTag("generate-prompt").performTextReplacement("Había una vez una tortuga")
                onNodeWithTag("generate-go").performClick()
                waitFor("generate-stats", 60_000)
                val generated = text("generate-text")
                println("lm: generate (UI) «$generated» ${text("generate-stats", merged = true)}")
                assertTrue(generated.startsWith("Había una vez una tortuga") && generated.length > 40, generated)
                onNodeWithTag("perplexity-text").performScrollTo().performTextReplacement("Había una vez una tortuga que vivía junto al mar.")
                onNodeWithTag("perplexity-go").performClick()
                waitFor("perplexity-value", 60_000)
                println("lm: perplexity (UI) ${text("perplexity-value")}")
                onNodeWithTag("generate-prompt").performScrollTo()
                Thread.sleep(800)
                shoot("lm-08-playground-generate")
            }
        } finally {
            agents.forEach { p -> p.destroy(); if (!p.waitFor(5, TimeUnit.SECONDS)) p.destroyForcibly() }
            scope.cancel()
            launcher.stopProcess()
            println("lm: logs and data under $root")
        }
    }
}
