package com.bitlakelab.cavstudio.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.toAwtImage
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.captureToImage
import androidx.compose.ui.test.hasTestTag
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.isRoot
import androidx.compose.ui.unit.dp
import com.bitlakelab.cavstudio.app.AppSettings
import com.bitlakelab.cavstudio.app.Connection
import com.bitlakelab.cavstudio.app.LocalPlatform
import com.bitlakelab.cavstudio.app.PickedFile
import com.bitlakelab.cavstudio.app.Platform
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.testing.FakeStudioApi
import com.bitlakelab.cavstudio.testing.Samples
import com.bitlakelab.cavstudio.ui.theme.Brand
import com.bitlakelab.cavstudio.ui.theme.CavStudioTheme
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import com.bitlakelab.cavstudio.data.LinkState
import java.io.File
import java.util.Locale
import javax.imageio.ImageIO

/** Clipboard, files and clock for UI tests: nothing touches the real desktop. */
class FakePlatform(var picked: PickedFile? = null, var pickedFiles: List<PickedFile> = emptyList(), var pickedPath: String? = null) : Platform {
    var clipboard: String? = null
    val saved = mutableListOf<Pair<String, ByteArray>>()

    override fun copyText(text: String) {
        clipboard = text
    }

    override fun pasteText(): String? = clipboard
    override suspend fun pickTextFile(title: String, extensions: List<String>): PickedFile? = picked
    override suspend fun pickTextFiles(title: String, extensions: List<String>): List<PickedFile> = pickedFiles.ifEmpty { listOfNotNull(picked) }
    override suspend fun pickPath(title: String, folder: Boolean): String? = pickedPath

    override suspend fun saveFile(title: String, suggestedName: String, bytes: ByteArray): String {
        saved += suggestedName to bytes
        return "/tmp/$suggestedName"
    }

    override fun utcOffsetMs(t: Long): Long = 0
    override fun nowMillis(): Long = Samples.NOW
    override fun defaultDataDir(): String = "~/Library/Application Support/CavStudio/control"
}

val testConnection = Connection("http://127.0.0.1:7700", "tok", local = true, dataDir = "/tmp/cavstudio-test/control", binary = "/opt/cav-studio/cav-studio-control")

/** A studio over [api] with every snapshot loaded (no live link: tests apply events themselves). */
fun loadedStudio(api: FakeStudioApi = FakeStudioApi(), live: Boolean = false): Studio {
    val studio = Studio(api, CoroutineScope(SupervisorJob() + Dispatchers.Default)) { Samples.NOW }
    runBlocking { studio.refreshAll() }
    if (live) {
        // follow the fake event stream so the sidebar shows the link as live
        studio.start()
        runBlocking {
            withTimeout(5_000) { studio.link.first { it == LinkState.Live } }
            while (api.calls.count { it == "GET status" } < 3) delay(10)
        }
    }
    return studio
}

fun useLanguage(lang: String) {
    Locale.setDefault(Locale.forLanguageTag(lang))
}

/** What [StudioApp] provides around the shell, with a fixed clock and a fake platform. */
@Composable
fun TestStudio(
    studio: Studio,
    ui: UiState,
    settings: AppSettings = AppSettings(),
    platform: Platform = remember { FakePlatform() },
    onSettings: ((AppSettings) -> AppSettings) -> Unit = {},
    now: Long = Samples.NOW,
    connection: Connection = testConnection,
) {
    val snackbar = remember { SnackbarHostState() }
    val scope = rememberCoroutineScope()
    val notifier = remember { Notifier(snackbar, scope) }
    CompositionLocalProvider(
        LocalPlatform provides platform,
        LocalNotifier provides notifier,
        LocalExpert provides settings.expert,
        LocalNow provides now,
    ) {
        CavStudioTheme {
            Box(Modifier.fillMaxSize().background(Brand.background)) {
                StudioShell(studio, ui, settings, onSettings, connection)
                SnackbarHost(snackbar, Modifier.align(Alignment.BottomCenter).padding(20.dp))
            }
        }
    }
}

@OptIn(ExperimentalTestApi::class)
fun ComposeUiTest.exists(tag: String) = onAllNodes(hasTestTag(tag), useUnmergedTree = true).fetchSemanticsNodes().isNotEmpty()

@OptIn(ExperimentalTestApi::class)
fun ComposeUiTest.hasTextNode(text: String, substring: Boolean = true) =
    onAllNodes(hasText(text, substring = substring), useUnmergedTree = true).fetchSemanticsNodes().isNotEmpty()

@OptIn(ExperimentalTestApi::class)
fun ComposeUiTest.waitFor(tag: String, timeoutMs: Long = 5_000) = waitUntil(timeoutMillis = timeoutMs) { exists(tag) }

/**
 * Renders every root (the window and any dialog or menu above it) into one PNG under
 * `build/screens/`, and copies it to `-Pcavstudio.screens.copy=<dir>` when given.
 */
@OptIn(ExperimentalTestApi::class)
fun ComposeUiTest.shoot(name: String) {
    waitForIdle()
    val roots = onAllNodes(isRoot())
    val layers = roots.fetchSemanticsNodes().indices.map { roots[it].captureToImage().toAwtImage() }
    val out = java.awt.image.BufferedImage(layers[0].width, layers[0].height, java.awt.image.BufferedImage.TYPE_INT_ARGB)
    out.createGraphics().apply { layers.forEach { drawImage(it, 0, 0, null) }; dispose() }
    val dir = File(System.getProperty("cavstudio.screens.dir") ?: "build/screens")
    val file = File(dir, "$name.png").apply { parentFile.mkdirs() }
    ImageIO.write(out, "png", file)
    System.getProperty("cavstudio.screens.copy")?.takeIf { it.isNotBlank() }?.let { copy ->
        file.copyTo(File(copy, file.name).apply { parentFile.mkdirs() }, overwrite = true)
    }
}
