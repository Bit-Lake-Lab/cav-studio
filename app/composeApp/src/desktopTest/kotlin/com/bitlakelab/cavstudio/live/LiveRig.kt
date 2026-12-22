package com.bitlakelab.cavstudio.live

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.runDesktopComposeUiTest
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.api.StudioApi
import com.bitlakelab.cavstudio.app.Connection
import com.bitlakelab.cavstudio.app.Platform
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.model.Architecture
import com.bitlakelab.cavstudio.model.Checkpoint
import com.bitlakelab.cavstudio.model.CreateDataset
import com.bitlakelab.cavstudio.model.Dataset
import com.bitlakelab.cavstudio.model.DatasetPreview
import com.bitlakelab.cavstudio.model.DatasetVersion
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.model.Page
import com.bitlakelab.cavstudio.model.SeriesSet
import com.bitlakelab.cavstudio.model.Template
import com.bitlakelab.cavstudio.ui.FakePlatform
import com.bitlakelab.cavstudio.ui.TestStudio
import com.bitlakelab.cavstudio.ui.UiState
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.TimeUnit
import kotlin.test.assertTrue

/** What the live tests share: the agent binaries, joining agents, waiting, and a screen on a real control. */
internal class LiveRig(val bins: File, private val label: String) {
    private val exe = if (System.getProperty("os.name").startsWith("Windows")) ".exe" else ""
    var connection: Connection? = null

    /** The repository (bins is `<repo>/rust/target/release`). */
    val repo: File get() = bins.absoluteFile.parentFile.parentFile.parentFile

    fun binary(name: String) = File(bins, "$name$exe")

    /** Enrolls agent `agent-<i>` with [code] and starts it (two threads, so several share a machine). */
    fun join(root: File, i: Int, server: String, code: String): Process {
        val dir = File(root, "agent-$i")
        val agent = binary("cav-studio-agent").path
        val joined = ProcessBuilder(agent, "--data-dir", dir.path, "join", "--server", server, "--code", code, "--name", "agent-$i", "--labels", "cpu")
            .redirectErrorStream(true).redirectOutput(File(root, "agent-$i-join.log")).start()
        assertTrue(joined.waitFor(60, TimeUnit.SECONDS) && joined.exitValue() == 0, File(root, "agent-$i-join.log").readText())
        return ProcessBuilder(agent, "--data-dir", dir.path, "run")
            .apply { environment()["RAYON_NUM_THREADS"] = "2" }
            .redirectErrorStream(true).redirectOutput(File(root, "agent-$i.log")).start()
    }

    fun await(what: String, seconds: Long, check: () -> Boolean) = runBlocking {
        withTimeout(seconds * 1000) { while (!check()) delay(200) }
        println("$label: $what")
    }

    @OptIn(ExperimentalTestApi::class)
    fun ui(studio: Studio, ui: UiState, height: Int = 920, platform: Platform? = null, block: ComposeUiTest.() -> Unit) = runDesktopComposeUiTest(1440, height) {
        var now by mutableLongStateOf(System.currentTimeMillis())
        setContent {
            TestStudio(
                studio, ui, platform = platform ?: remember { FakePlatform() }, now = now,
                connection = connection ?: com.bitlakelab.cavstudio.ui.testConnection,
            )
        }
        waitForIdle()
        now = System.currentTimeMillis()
        block()
    }
}

/** The text of the node tagged [tag] ([merged]: with its children's). */
@OptIn(ExperimentalTestApi::class)
internal fun ComposeUiTest.text(tag: String, merged: Boolean = false): String =
    onNodeWithTag(tag, useUnmergedTree = !merged).fetchSemanticsNode().config.getOrElse(SemanticsProperties.Text) { emptyList() }.joinToString("") { it.text }

/** Every list query the screens send, by route, to check cursors and bounds. */
internal class Recording(private val inner: StudioApi) : StudioApi by inner {
    val queries = CopyOnWriteArrayList<Pair<String, ListQuery>>()
    val previews = CopyOnWriteArrayList<String?>()
    val series = CopyOnWriteArrayList<Int>()
    val created = CopyOnWriteArrayList<CreateDataset>()

    override suspend fun createDataset(request: CreateDataset): Dataset = inner.createDataset(request).also { created += request }
    override suspend fun datasets(query: ListQuery): Page<Dataset> = inner.datasets(query).also { queries += "datasets" to query }
    override suspend fun versions(datasetId: String, query: ListQuery): Page<DatasetVersion> = inner.versions(datasetId, query).also { queries += "versions" to query }
    override suspend fun architectures(query: ListQuery): Page<Architecture> = inner.architectures(query).also { queries += "architectures" to query }
    override suspend fun templates(query: ListQuery): Page<Template> = inner.templates(query).also { queries += "templates" to query }
    override suspend fun nodes(query: ListQuery): Page<Node> = inner.nodes(query).also { queries += "nodes" to query }
    override suspend fun checkpoints(id: String, query: ListQuery): Page<Checkpoint> = inner.checkpoints(id, query).also { queries += "checkpoints" to query }
    override suspend fun preview(datasetId: String, versionId: String, split: String, q: String, cursor: String?, limit: Int): DatasetPreview =
        inner.preview(datasetId, versionId, split, q, cursor, limit).also { previews += cursor }
    override suspend fun series(id: String, names: List<String>, node: String, maxPoints: Int, fromStep: Long?, toStep: Long?): SeriesSet =
        inner.series(id, names, node, maxPoints, fromStep, toStep).also { series += maxPoints }

    fun of(route: String) = queries.filter { it.first == route }.map { it.second }
}
