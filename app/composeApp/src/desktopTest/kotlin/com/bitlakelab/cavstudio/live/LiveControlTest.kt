package com.bitlakelab.cavstudio.live

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextClearance
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.runDesktopComposeUiTest
import com.bitlakelab.cavstudio.api.KtorStudioApi
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.app.AppSettings
import com.bitlakelab.cavstudio.app.Connection
import com.bitlakelab.cavstudio.data.LinkState
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.desktop.ControlLauncher
import com.bitlakelab.cavstudio.model.ArchitectureRef
import com.bitlakelab.cavstudio.model.CreateDataset
import com.bitlakelab.cavstudio.model.CreateRun
import com.bitlakelab.cavstudio.model.DatasetKind
import com.bitlakelab.cavstudio.model.DatasetOp
import com.bitlakelab.cavstudio.model.DatasetSource
import com.bitlakelab.cavstudio.model.InferOp
import com.bitlakelab.cavstudio.model.InferRequest
import com.bitlakelab.cavstudio.model.InferResponse
import com.bitlakelab.cavstudio.model.MemberOutcome
import com.bitlakelab.cavstudio.model.MetricNames
import com.bitlakelab.cavstudio.model.NodeSelection
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.ParentRef
import com.bitlakelab.cavstudio.model.Pending
import com.bitlakelab.cavstudio.model.Recipes
import com.bitlakelab.cavstudio.model.Run
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.ui.Screen
import com.bitlakelab.cavstudio.ui.TestStudio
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
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assume.assumeTrue
import java.io.File
import java.net.ServerSocket
import java.nio.file.Files
import java.util.concurrent.TimeUnit
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * The app against a real `cav-studio-control` and two real `cav-studio-agent` processes, all in
 * temp dirs: enrollment from the UI, a dataset and a variant, a word2vec run on both agents, a
 * member removed and added back mid-run, a fork, inference and export. It renders the screens of
 * the live state to `build/screens/live-*.png` along the way.
 *
 * Opt-in: `./gradlew :composeApp:desktopTest --tests '*LiveControlTest*' -Pcavstudio.live=<dir>`,
 * where `<dir>` holds both release binaries (`rust/target/release`).
 */
@OptIn(ExperimentalTestApi::class)
class LiveControlTest {
    private val bins = System.getProperty("cavstudio.live")?.takeIf { it.isNotBlank() }?.let(::File)
    private val exe = if (System.getProperty("os.name").startsWith("Windows")) ".exe" else ""

    @Test
    fun trainsOnTwoAgentsAndShowsItLive() {
        assumeTrue("set -Pcavstudio.live=<rust/target/release>", bins != null && File(bins, "cav-studio-control$exe").canExecute())
        useLanguage("es")
        val home = File(System.getProperty("cavstudio.home") ?: "build/tmp/test-home").apply { mkdirs() }
        val root = Files.createTempDirectory(home.toPath(), "live-").toFile()
        val port = ServerSocket(0).use { it.localPort }
        val launcher = ControlLauncher({ File(root, "control") }, { listOf(File(bins, "cav-studio-control$exe").path) })
        val agents = mutableListOf<Process>()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        try {
            val connection = runBlocking { launcher.connect(AppSettings(dataDir = File(root, "control").path, port = port)) { println("control: $it") } }
            this.connection = connection
            val api = KtorStudioApi(connection.url, connection.token, OkHttp.create(), language = { "es" })
            fun nodes(): List<Node> = runBlocking { api.nodes(ListQuery(sort = "name", limit = 500)).items }
            val studio = Studio(api, scope) { System.currentTimeMillis() }
            runBlocking { studio.refreshAll() }
            studio.start()
            await("live link", 10) { studio.link.value == LinkState.Live }

            // ── enrollment from the dialog: the first agent joins with the code it shows ──
            var code = ""
            ui(studio, UiState(Screen.Instances)) {
                onNodeWithTag("add-instance").performClick()
                waitFor("enroll-dialog")
                onNodeWithTag("enroll-labels").performTextInput("local")
                onNodeWithTag("enroll-uses").performTextClearance()
                onNodeWithTag("enroll-uses").performTextInput("2")
                onNodeWithTag("enroll-create").performClick()
                waitFor("enroll-code")
                code = onNodeWithTag("enroll-code").fetchSemanticsNode().config[SemanticsProperties.Text].joinToString("") { it.text }
                assertTrue(Regex("[A-Z0-9]{4}-[A-Z0-9]{4}").matches(code), code)
                shoot("live-01-enroll-code")
                // the first agent joins while the dialog is open: it says so
                agents += join(root, 1, connection.url, code)
                waitFor("enroll-joined", 30_000)
                shoot("live-02-enroll-joined")
            }
            agents += join(root, 2, connection.url, code)
            await("two agents online", 60) { nodes().count { it.state == NodeState.Online || it.state == NodeState.Busy } == 2 }
            await("calibrations", 60) { nodes().all { it.calibration != null } }
            val nodeIds = nodes().map { it.id }
            assertEquals(listOf("cpu", "local"), nodes().first().labels.sorted(), "code labels + --labels")
            assertTrue(nodes().all { n -> n.engines.any { it.kind == com.bitlakelab.cavstudio.model.EngineKind.Native } }, "every agent reports the native engine")
            // the paged list: a search and a filter answer from the control
            assertEquals(1, runBlocking { api.nodes(ListQuery(q = "agent-2")) }.items.size)
            assertEquals(2L, runBlocking { api.nodes(ListQuery(filters = mapOf("label" to listOf("cpu")), limit = 1)) }.total)
            ui(studio, UiState(Screen.Instances)) { waitFor("node-${nodeIds[1]}"); Thread.sleep(1500); shoot("live-03-instances") }

            // ── data: synthetic semantic_toy and a held-out variant ──
            val dataset = runBlocking { studio.catalog.createDataset(CreateDataset("semantic toy", DatasetKind.Text, DatasetSource.Synthetic("semantic_toy", 20_000, 7))) }
            val base = dataset.latest ?: runBlocking { api.versions(dataset.id) }.items.single()
            val variant = runBlocking { studio.catalog.createVersion(dataset.id, base.id, listOf(DatasetOp.Shuffle(3), DatasetOp.Holdout(0.1, 5)), "holdout 10 %") }
            assertEquals(base.id, variant.parent)
            ui(studio, UiState(Screen.Data)) { waitFor("dataset-${dataset.id}"); shoot("live-04-data") }

            // ── a word2vec run on both agents, long enough to watch ──
            // ~1 s per round on two agents with two threads each: slow enough to watch the curves grow
            val recipe = Recipes.presets(Task.EmbeddingSgns).getValue(Recipes.QUALITY).copy(rounds = 40, innerSteps = 2_000)
            val run = runBlocking {
                studio.runs.create(
                    CreateRun(
                        "word2vec semantic_toy", variant.id, ArchitectureRef.Template("word2vec"), recipe,
                        NodeSelection(ids = nodeIds), hypothesis = "the groups of semantic_toy end up together",
                    ),
                )
            }
            await("round 6", 180) { (runOf(studio, run.id)?.round ?: 0) >= 6 }
            ui(studio, UiState(Screen.Panel)) { waitFor("run-card-${run.id}"); shoot("live-05-panel") }
            ui(studio, UiState(Screen.RunDetail(run.id))) { waitCharts(studio, run.id); shoot("live-06-run-detail") }

            // ── membership: the second agent leaves at the next round, then comes back ──
            val leaving = nodeIds[1]
            runBlocking { studio.runs.removeMembers(run.id, listOf(leaving)) }
            await("member left", 60) { runOf(studio, run.id)?.members?.any { it.nodeId == leaving && it.leftRound != null } == true }
            val leftAt = runOf(studio, run.id)!!.round
            await("two rounds without it", 60) { (runOf(studio, run.id)?.round ?: 0) >= leftAt + 2 }
            ui(studio, UiState(Screen.RunDetail(run.id))) { waitCharts(studio, run.id); shoot("live-07-member-left") }
            runBlocking { studio.runs.addMembers(run.id, listOf(leaving)) }
            await("member back", 60) {
                val ms = runOf(studio, run.id)?.members.orEmpty().filter { it.nodeId == leaving }
                ms.size == 2 && ms.any { it.leftRound == null && it.pending == null }
            }
            await("a round with it again", 60) {
                val r = runOf(studio, run.id) ?: return@await false
                runBlocking { api.rounds(run.id, ListQuery(filters = mapOf("node" to listOf(leaving)), sort = "-round", limit = 1)) }.items
                    .any { rr -> rr.round > leftAt + 2 } || !r.state.active
            }
            ui(studio, UiState(Screen.RunDetail(run.id)), height = 2300) { waitCharts(studio, run.id); shoot("live-08-member-back-full") }

            // ── the end: every round recorded, both nodes in the metrics, a model that groups words ──
            await("run completed", 600) { runOf(studio, run.id)?.state == RunState.Completed }
            val done = runBlocking { api.run(run.id) }
            val rounds = runBlocking { api.rounds(run.id, ListQuery(limit = 500)) }.items
            assertEquals((1..recipe.rounds).toList(), rounds.map { it.round }.sorted(), "rounds are numbered from 1")
            assertTrue(rounds.filter { it.round in (leftAt + 1)..(leftAt + 2) }.all { r -> r.members.none { it.nodeId == leaving } }, "out while removed")
            // the removed node's unit in the round where it was removed is dropped; everything else trained
            assertTrue(rounds.all { r -> r.members.all { it.outcome == MemberOutcome.Done || (it.nodeId == leaving && it.outcome == MemberOutcome.Dropped) } }, "no failures: $rounds")
            val checkpoints = runBlocking { api.checkpoints(run.id, ListQuery(limit = 500)) }.items
            val series = runBlocking { api.series(run.id, listOf(MetricNames.TRAIN_LOSS), node = "all", maxPoints = 50) }.series
            assertEquals(nodeIds.toSet(), series.mapNotNull { it.nodeId }.toSet())
            assertTrue(series.all { it.points.size <= 50 }, "bounded series")
            assertEquals(0, checkpoints.minOf { it.round }, "checkpoint 0 = initial weights")
            val loss = runBlocking { api.metrics(run.id, names = listOf(MetricNames.TRAIN_LOSS)) }.points
            assertEquals(nodeIds.toSet(), loss.mapNotNull { it.nodeId }.toSet())
            assertTrue(loss.all { it.step > (it.round - 1L) * recipe.innerSteps && it.step <= it.round.toLong() * recipe.innerSteps }, "global step = (round − 1) × inner + local")
            val norms = runBlocking { api.metrics(run.id, names = listOf(MetricNames.ROUND_OUTER_UPDATE_NORM)) }.points
            assertEquals(recipe.rounds, norms.size)
            val accuracy = done.lastEval?.neighborAccuracy ?: error("no neighbor accuracy")
            println("live: ${recipe.rounds} rounds, held-out ${done.lastEval?.holdoutLoss}, neighbor accuracy $accuracy, best ${done.best}")
            assertTrue(accuracy > 0.5, "word2vec groups the words: $accuracy")

            val neighbors = runBlocking { studio.runs.infer(run.id, InferRequest(round = null, op = InferOp.Neighbors("cat", 8))) } as InferResponse.Neighbors
            println("live: neighbors of cat ${neighbors.items}")
            assertEquals(8, neighbors.items.size)
            val zip = runBlocking { studio.runs.export(run.id, null) }
            assertTrue(zip.size > 1000 && zip[0] == 'P'.code.toByte() && zip[1] == 'K'.code.toByte(), "export is a zip")

            ui(studio, UiState(Screen.RunDetail(run.id)), height = 2300) { waitCharts(studio, run.id); shoot("live-09-run-detail-done") }
            ui(studio, UiState(Screen.Playground).apply { playgroundRun = run.id to null }, height = 1250) {
                waitFor("projection-chart")
                onNodeWithTag("neighbors-query").performTextInput("cat")
                onNodeWithTag("neighbors-go").performClick()
                waitUntil(timeoutMillis = 10_000) { exists("neighbors-result") }
                onNodeWithTag("sim-a").performTextInput("apple")
                onNodeWithTag("sim-b").performTextInput("banana")
                onNodeWithTag("sim-go").performClick()
                waitFor("sim-score", 10_000)
                Thread.sleep(1500)
                shoot("live-10-playground")
            }

            // ── a branch from a middle checkpoint ──
            val fork = runBlocking {
                studio.runs.create(
                    CreateRun(
                        "word2vec · r15 quick", variant.id, ArchitectureRef.Template("word2vec"),
                        Recipes.presets(Task.EmbeddingSgns).getValue(Recipes.QUICK), NodeSelection(ids = nodeIds), parent = ParentRef(run.id, 15),
                    ),
                )
            }
            await("fork completed", 300) { runOf(studio, fork.id)?.state == RunState.Completed }
            ui(studio, UiState(Screen.Runs)) { waitFor("run-row-${fork.id}"); shoot("live-11-runs") }
            ui(studio, UiState(Screen.RunDetail(fork.id))) { waitFor("parent-link"); waitCharts(studio, fork.id); shoot("live-12-fork") }
        } finally {
            agents.forEach { p -> p.destroy(); if (!p.waitFor(5, TimeUnit.SECONDS)) p.destroyForcibly() }
            scope.cancel()
            launcher.stopProcess()
            println("live: logs and data under $root")
        }
    }

    private fun runOf(studio: Studio, id: String): Run? = studio.runs.run(id)

    private fun join(root: File, i: Int, server: String, code: String): Process {
        val dir = File(root, "agent-$i")
        val agent = File(bins, "cav-studio-agent$exe").path
        val joined = ProcessBuilder(agent, "--data-dir", dir.path, "join", "--server", server, "--code", code, "--name", "agent-$i", "--labels", "cpu")
            .redirectErrorStream(true).redirectOutput(File(root, "agent-$i-join.log")).start()
        assertTrue(joined.waitFor(60, TimeUnit.SECONDS) && joined.exitValue() == 0, File(root, "agent-$i-join.log").readText())
        return ProcessBuilder(agent, "--data-dir", dir.path, "run")
            .apply { environment()["RAYON_NUM_THREADS"] = "2" }
            .redirectErrorStream(true).redirectOutput(File(root, "agent-$i.log")).start()
    }

    private fun await(what: String, seconds: Long, check: () -> Boolean) = runBlocking {
        withTimeout(seconds * 1000) { while (!check()) delay(100) }
        println("live: $what")
    }

    private var connection: Connection? = null

    private fun ui(studio: Studio, ui: UiState, height: Int = 920, block: ComposeUiTest.() -> Unit) = runDesktopComposeUiTest(1440, height) {
        var now by mutableLongStateOf(System.currentTimeMillis())
        setContent { TestStudio(studio, ui, now = now, connection = connection ?: com.bitlakelab.cavstudio.ui.testConnection) }
        waitForIdle()
        now = System.currentTimeMillis()
        block()
    }

    private fun ComposeUiTest.waitCharts(studio: Studio, runId: String) {
        waitFor("chart-train-loss", 20_000)
        // let the detail load its rounds, checkpoints and series
        waitUntil(timeoutMillis = 20_000) { studio.runs.rounds.value[runId].orEmpty().isNotEmpty() }
        Thread.sleep(1500)
        waitForIdle()
    }
}
