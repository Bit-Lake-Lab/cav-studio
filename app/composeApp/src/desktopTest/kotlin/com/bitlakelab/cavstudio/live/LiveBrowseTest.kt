package com.bitlakelab.cavstudio.live

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.getBoundsInRoot
import androidx.compose.ui.test.hasAnyAncestor
import androidx.compose.ui.test.hasTestTag
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performMouseInput
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.runDesktopComposeUiTest
import com.bitlakelab.cavstudio.api.KtorStudioApi
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.api.StudioApi
import com.bitlakelab.cavstudio.app.AppSettings
import com.bitlakelab.cavstudio.app.Connection
import com.bitlakelab.cavstudio.data.LinkState
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.desktop.ControlLauncher
import com.bitlakelab.cavstudio.model.Architecture
import com.bitlakelab.cavstudio.model.ArchitectureRef
import com.bitlakelab.cavstudio.model.Checkpoint
import com.bitlakelab.cavstudio.model.CreateArchitecture
import com.bitlakelab.cavstudio.model.CreateDataset
import com.bitlakelab.cavstudio.model.CreateEnrollCode
import com.bitlakelab.cavstudio.model.CreateRun
import com.bitlakelab.cavstudio.model.CreateVersion
import com.bitlakelab.cavstudio.model.Dataset
import com.bitlakelab.cavstudio.model.DatasetKind
import com.bitlakelab.cavstudio.model.DatasetOp
import com.bitlakelab.cavstudio.model.DatasetPreview
import com.bitlakelab.cavstudio.model.DatasetSource
import com.bitlakelab.cavstudio.model.DatasetVersion
import com.bitlakelab.cavstudio.model.Layer
import com.bitlakelab.cavstudio.model.MetricNames
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.model.NodeSelection
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.Page
import com.bitlakelab.cavstudio.model.Recipes
import com.bitlakelab.cavstudio.model.SeriesSet
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.model.Template
import com.bitlakelab.cavstudio.model.TextSplit
import com.bitlakelab.cavstudio.ui.Screen
import com.bitlakelab.cavstudio.ui.TestStudio
import com.bitlakelab.cavstudio.ui.UiState
import com.bitlakelab.cavstudio.ui.components.FieldBoxHeight
import com.bitlakelab.cavstudio.ui.components.FieldLabelSlot
import com.bitlakelab.cavstudio.ui.exists
import com.bitlakelab.cavstudio.ui.shoot
import com.bitlakelab.cavstudio.ui.useLanguage
import com.bitlakelab.cavstudio.ui.waitFor
import io.ktor.client.engine.okhttp.OkHttp
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assume.assumeTrue
import java.io.File
import java.net.ServerSocket
import java.nio.file.Files
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The v2 screens against a real control with many rows: pickers with search, filters and pages,
 * appended lists that follow cursors, dataset preview pages, bounded series of a long run, the
 * activity feed live, engine chips (one docker chip for an agent in a container), the "Añadir
 * instancia" row and the template catalog. Screens go to `build/screens/browse-*.png`.
 *
 * Opt-in, like [LiveControlTest]: `-Pcavstudio.live=<rust/target/release>`; with
 * `-Pcavstudio.live.docker=<agent image>` one more agent joins from a container.
 */
@OptIn(ExperimentalTestApi::class)
class LiveBrowseTest {
    private val bins = System.getProperty("cavstudio.live")?.takeIf { it.isNotBlank() }?.let(::File)
    private val dockerImage = System.getProperty("cavstudio.live.docker")?.takeIf { it.isNotBlank() }

    @Test
    fun browsesManyRowsLive() {
        val rig = bins?.let { LiveRig(it, "browse") }
        assumeTrue("set -Pcavstudio.live=<rust/target/release>", rig != null && rig.binary("cav-studio-control").canExecute())
        rig!!
        useLanguage("es")
        val repo = rig.repo
        val home = File(System.getProperty("cavstudio.home") ?: "build/tmp/test-home").apply { mkdirs() }
        val root = Files.createTempDirectory(home.toPath(), "browse-").toFile()
        val port = ServerSocket(0).use { it.localPort }
        val launcher = ControlLauncher({ File(root, "control") }, { listOf(rig.binary("cav-studio-control").path) })
        val agents = mutableListOf<Process>()
        val container = "cavapp-browse-$port"
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        try {
            val connection = runBlocking { launcher.connect(AppSettings(dataDir = File(root, "control").path, port = port)) { println("control: $it") } }
            rig.connection = connection
            val raw = KtorStudioApi(connection.url, connection.token, OkHttp.create(), language = { "es" })
            val api = Recording(raw)
            val studio = Studio(api, scope) { System.currentTimeMillis() }
            runBlocking { studio.refreshAll() }
            studio.start()
            rig.await("live link", 10) { studio.link.value == LinkState.Live }

            // ── agents: two native ones and, when asked, one in a container ──
            val code = runBlocking { raw.createEnrollCode(CreateEnrollCode(listOf("lab"), 600, 3)) }.enroll.code
            agents += rig.join(root, 1, connection.url, code)
            agents += rig.join(root, 2, connection.url, code)
            if (dockerImage != null) {
                val run = ProcessBuilder(
                    "docker", "run", "-d", "--name", container, "--add-host", "host.docker.internal:host-gateway",
                    "-e", "CAV_STUDIO_SERVER=http://host.docker.internal:$port", "-e", "CAV_STUDIO_CODE=$code",
                    "-e", "CAV_STUDIO_NAME=docker-1", "-e", "CAV_STUDIO_LABELS=docker", "-e", "RAYON_NUM_THREADS=2", dockerImage,
                ).redirectErrorStream(true).start()
                assertTrue(run.waitFor(60, TimeUnit.SECONDS) && run.exitValue() == 0, run.inputStream.bufferedReader().readText())
            }
            val expected = if (dockerImage != null) 3 else 2
            fun nodes(): List<Node> = runBlocking { raw.nodes(ListQuery(sort = "name", limit = 500)).items }
            rig.await("$expected agents online", 120) { nodes().count { it.state == NodeState.Online || it.state == NodeState.Busy } == expected }
            rig.await("calibrations", 120) { nodes().all { it.calibration != null } }
            val nodeIds = nodes().map { it.id }

            // ── many rows: datasets, versions of one of them, architectures; and a real text corpus ──
            val toys = (1..60).map { i ->
                runBlocking { raw.createDataset(CreateDataset("toy-%02d".format(i), DatasetKind.Text, DatasetSource.Synthetic("semantic_toy", 400, i.toLong()))) }
            }
            val stories = runBlocking {
                raw.createDataset(CreateDataset("cuentos", DatasetKind.Text, DatasetSource.Path(File(repo, "samples/llm/stories/es").path, TextSplit.Paragraphs)))
            }
            val many = toys.first()
            val base = many.latest!!
            repeat(55) { i -> runBlocking { raw.createVersion(many.id, CreateVersion(base.id, listOf(DatasetOp.Shuffle(i.toLong())), "barajado $i")) } }
            val word2vec = runBlocking { raw.template("word2vec") }
            repeat(60) { i -> runBlocking { raw.createArchitecture(CreateArchitecture("arch-%02d".format(i), word2vec.spec.copy(name = "arch-%02d".format(i)), "user")) } }
            println("browse: ${toys.size + 1} datasets, 56 versions of ${many.name}, 60 architectures, stories ${stories.latest?.stats?.records} records")

            // ── a long run: many steps per node, so the charts read buckets ──
            val recipe = Recipes.presets(Task.EmbeddingSgns).getValue(Recipes.QUALITY).copy(rounds = 30, innerSteps = 2_000)
            val run = runBlocking {
                studio.runs.create(CreateRun("word2vec largo", stories.latest!!.id, ArchitectureRef.Template("word2vec"), recipe, NodeSelection(ids = nodeIds)))
            }
            rig.await("round 4", 240) { (studio.runs.run(run.id)?.round ?: 0) >= 4 }
            val bounded = runBlocking { raw.series(run.id, listOf(MetricNames.TRAIN_LOSS), node = "all", maxPoints = 600) }.series
            println("browse: series ${bounded.map { "${it.nodeId}: ${it.points.size} of ${it.totalPoints}, downsampled ${it.downsampled}" }}")
            assertTrue(bounded.all { it.points.size <= 600 && it.downsampled && it.totalPoints > 600 }, "bounded and bucketed")
            assertTrue(bounded.flatMap { it.points }.all { p -> p.min <= p.value + 1e-9 && p.value <= p.max + 1e-9 }, "buckets carry min ≤ mean ≤ max")

            // ── Instancias: engines, one docker chip, filters that reach the control ──
            rig.ui(studio, UiState(Screen.Instances)) {
                waitFor("node-${nodeIds.first()}", 20_000)
                Thread.sleep(1500)
                shoot("browse-01-instances")
                nodes().filter { it.hardware.container }.forEach { n ->
                    val chips = onAllNodes(hasText("docker", substring = false, ignoreCase = true) and hasAnyAncestor(hasTestTag("node-${n.id}")), useUnmergedTree = true)
                    assertEquals(1, chips.fetchSemanticsNodes().size, "one docker chip on ${n.name}")
                }
                onNodeWithTag("nodes-filter-engine-native").performClick()
                waitUntil(timeoutMillis = 10_000) { api.of("nodes").any { it.filters["engine"] == listOf("native") } }
                onNodeWithTag("nodes-labels").performClick()
                waitFor("label-picker-list", 10_000)
                shoot("browse-02-instances-label-picker")
            }

            // ── Añadir instancia: the dropdown and the number line up ──
            rig.ui(studio, UiState(Screen.Instances)) {
                onNodeWithTag("add-instance").performClick()
                waitFor("enroll-dialog")
                val ttl = onNodeWithTag("enroll-ttl", useUnmergedTree = true).getBoundsInRoot()
                val uses = onNodeWithTag("enroll-uses", useUnmergedTree = true).getBoundsInRoot()
                assertTrue(abs((ttl.top - uses.top).value) < 0.5f && abs((ttl.bottom - uses.bottom).value) < 0.5f, "aligned: $ttl / $uses")
                assertTrue(ttl.bottom - ttl.top >= FieldLabelSlot + FieldBoxHeight)
                shoot("browse-03-add-instance")
            }

            // ── Datos: the list appends the next page with its cursor; the preview pages ──
            rig.ui(studio, UiState(Screen.Data)) {
                waitFor("dataset-${stories.id}", 20_000)
                // the wheel to the end of the first page: the next one is asked for with its cursor
                // (the semantics scroll-to-index action blocks the UI thread in desktop tests)
                repeat(30) { if (api.of("datasets").none { it.cursor != null }) onNodeWithTag("datasets").performMouseInput { moveTo(center); scroll(20f) } }
                waitUntil(timeoutMillis = 10_000) { api.of("datasets").any { it.cursor != null } }
                repeat(30) { onNodeWithTag("datasets").performMouseInput { moveTo(center); scroll(20f) } }
                waitFor("dataset-${toys.first().id}", 10_000)
                Thread.sleep(500)
                shoot("browse-04a-data-list-end")
                repeat(60) { onNodeWithTag("datasets").performMouseInput { moveTo(center); scroll(-20f) } }
                waitFor("dataset-${stories.id}", 10_000)
                onNodeWithTag("dataset-${stories.id}").performClick()
                waitFor("record-0", 20_000)
                onNodeWithTag("preview-next").performScrollTo().performClick()
                waitFor("record-20", 10_000)
                assertTrue(api.previews.any { it != null }, "the second page uses the cursor")
                val range = onNodeWithTag("preview-range").fetchSemanticsNode().config[SemanticsProperties.Text].joinToString("") { it.text }
                println("browse: preview range $range")
                Thread.sleep(500)
                shoot("browse-04b-data-preview")
            }

            // ── the wizard's pickers: datasets, versions, saved architectures, nodes ──
            rig.ui(studio, UiState(Screen.Runs)) {
                onNodeWithTag("new-run").performClick()
                waitFor("goal-word2vec", 20_000)
                onNodeWithTag("wizard-next").performClick()
                waitFor("wizard-dataset")
                onNodeWithTag("wizard-dataset").performClick()
                waitFor("dataset-picker-list", 10_000)
                assertTrue(text("dataset-picker-range").startsWith("1–50"), text("dataset-picker-range"))
                onNodeWithTag("dataset-picker-next").performClick()
                waitUntil(timeoutMillis = 10_000) { text("dataset-picker-range").startsWith("51–") }
                shoot("browse-05-dataset-picker-page-2")
                onNodeWithTag("dataset-picker-search").performTextInput("toy-01")
                waitFor("dataset-picker-item-${toys.first().id}", 10_000)
                assertTrue(api.of("datasets").last().let { it.q == "toy-01" && it.cursor == null }, "a search starts from the first page")
                onNodeWithTag("dataset-picker-item-${toys.first().id}").performClick()
                waitUntil { !exists("dataset-picker") }
                onNodeWithTag("wizard-version").performClick()
                waitFor("version-picker-list", 10_000)
                assertEquals("1–50 de 56", text("version-picker-range"))
                onNodeWithTag("version-picker-next").performClick()
                waitUntil(timeoutMillis = 10_000) { text("version-picker-range") == "51–56 de 56" }
                shoot("browse-06-version-picker")
                onNodeWithTag("version-picker-close").performClick()
                onNodeWithTag("wizard-back").performClick()
                onNodeWithTag("wizard-saved").performClick()
                waitFor("arch-picker-list", 10_000)
                assertTrue(text("arch-picker-range").startsWith("1–50"), text("arch-picker-range"))
                onNodeWithTag("arch-picker-next").performClick()
                waitUntil(timeoutMillis = 10_000) { text("arch-picker-range").startsWith("51–") }
                shoot("browse-07-architecture-picker")
                onNodeWithTag("arch-picker-close").performClick()
                onNodeWithTag("wizard-tab-Expert").performClick()
                waitFor("wizard-auto", 10_000)
                onNodeWithTag("wizard-auto").performScrollTo().performClick()
                waitFor("wizard-nodes", 10_000)
                onNodeWithTag("wizard-nodes").performScrollTo().performClick()
                waitFor("node-picker-list", 10_000)
                onNodeWithTag("node-picker-search").performTextInput("agent-2")
                val second = nodes().first { it.name == "agent-2" }.id
                waitUntil(timeoutMillis = 10_000) { api.of("nodes").lastOrNull()?.q == "agent-2" }
                waitFor("node-picker-item-$second", 10_000)
                waitUntil(timeoutMillis = 10_000) { nodeIds.filter { it != second }.none { exists("node-picker-item-$it") } }
                shoot("browse-08-node-picker")
            }

            // ── the template catalog and a nested template in the editor ──
            val templates = runBlocking { raw.templates(ListQuery(limit = 500)) }.items
            val nested = templates.firstOrNull { t -> t.spec.layers.any { it is Layer.Repeat } }
            println("browse: ${templates.size} templates, nested ${nested?.id}")
            rig.ui(studio, UiState(Screen.Architectures), height = 1300) {
                waitFor("block-0", 20_000)
                onNodeWithTag("arch-template").performClick()
                waitFor("template-picker-list", 10_000)
                val shown = nested ?: templates.first()
                waitFor("template-picker-item-${shown.id}", 10_000)
                onNodeWithTag("template-picker-item-${shown.id}").performClick()
                waitFor("template-detail")
                Thread.sleep(500)
                shoot("browse-09-template-catalog")
                // a family chip reaches the control
                onNodeWithTag("template-picker-filter-family-llm").performClick()
                waitUntil(timeoutMillis = 10_000) { api.of("templates").lastOrNull()?.filters?.get("family") == listOf("llm") }
                // (loading a template into the editor: LiveLmTest, with llama-tiny)
                onNodeWithTag("template-picker-close").performClick()
            }

            // ── a nested spec (Repeat of Residuals) saved and opened in the editor ──
            val llama = runCatching {
                runBlocking { raw.createArchitecture(CreateArchitecture("llama anidada", com.bitlakelab.cavstudio.testing.Samples.specLlama.copy(name = "llama anidada"), "user")) }
            }.onFailure { println("browse: nested architecture refused: ${it.message}") }.getOrNull()
            if (llama != null) {
                rig.ui(studio, UiState(Screen.Architectures), height = 1300) {
                    waitFor("arch-${llama.id}", 20_000)
                    onNodeWithTag("arch-${llama.id}").performClick()
                    waitFor("block-1.0.1", 10_000)
                    waitUntil(timeoutMillis = 20_000) { exists("analysis-params") || exists("analysis-issue") }
                    Thread.sleep(1000)
                    shoot("browse-10-nested-architecture")
                }
            }

            // ── the long run: bounded charts, and the checkpoint picker ──
            rig.ui(studio, UiState(Screen.RunDetail(run.id)), height = 2300) {
                waitFor("chart-train-loss", 20_000)
                waitUntil(timeoutMillis = 20_000) { api.series.isNotEmpty() }
                Thread.sleep(2000)
                assertTrue(api.series.all { it <= 600 }, "charts ask for bounded series: ${api.series}")
                shoot("browse-11-run-detail")
            }
            rig.ui(studio, UiState(Screen.Panel).apply { openPlayground(run.id, null) }) {
                waitFor("play-checkpoint", 20_000)
                onNodeWithTag("play-checkpoint").performClick()
                waitFor("checkpoint-picker-list", 10_000)
                shoot("browse-12-checkpoint-picker")
            }

            // ── Panel: the activity feed, and a new line arriving live ──
            rig.ui(studio, UiState(Screen.Panel)) {
                waitFor("activity", 20_000)
                val row = SemanticsMatcher("an activity row") { n -> n.config.getOrElse(SemanticsProperties.TestTag) { "" }.matches(Regex("activity-\\d+")) }
                waitUntil(timeoutMillis = 10_000) { onAllNodes(row, useUnmergedTree = true).fetchSemanticsNodes().isNotEmpty() }
                assertTrue(runBlocking { raw.activity(ListQuery(filters = mapOf("kind" to listOf("dataset_created")), limit = 5)) }.items.isNotEmpty(), "datasets in the feed")
                runBlocking { raw.createDataset(CreateDataset("en vivo", DatasetKind.Text, DatasetSource.Synthetic("semantic_toy", 200, 99))) }
                waitFor("activity-new", 15_000)
                Thread.sleep(500)
                shoot("browse-13-panel-activity")
            }
        } finally {
            if (dockerImage != null) runCatching { ProcessBuilder("docker", "rm", "-f", container).redirectErrorStream(true).start().waitFor(30, TimeUnit.SECONDS) }
            agents.forEach { p -> p.destroy(); if (!p.waitFor(5, TimeUnit.SECONDS)) p.destroyForcibly() }
            scope.cancel()
            launcher.stopProcess()
            println("browse: logs and data under $root")
        }
    }
}
