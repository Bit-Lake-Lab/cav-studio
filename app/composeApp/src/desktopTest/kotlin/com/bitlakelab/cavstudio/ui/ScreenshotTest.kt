package com.bitlakelab.cavstudio.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.Modifier
import com.bitlakelab.cavstudio.ui.theme.Brand
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.runDesktopComposeUiTest
import com.bitlakelab.cavstudio.app.AppSettings
import com.bitlakelab.cavstudio.app.ControlMode
import com.bitlakelab.cavstudio.app.LocalPlatform
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.InferOp
import com.bitlakelab.cavstudio.model.InferRequest
import com.bitlakelab.cavstudio.testing.FakeStudioApi
import com.bitlakelab.cavstudio.testing.Samples
import com.bitlakelab.cavstudio.ui.theme.CavStudioTheme
import kotlinx.coroutines.runBlocking
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertTrue

/** Renders every main screen with sample data to PNG files under `build/screens`. */
@OptIn(ExperimentalTestApi::class)
class ScreenshotTest {
    private val w = 1440
    private val h = 920

    @BeforeTest
    fun spanish() = useLanguage("es")

    private fun screen(name: String, screen: Screen, width: Int = w, height: Int = h, settings: AppSettings = AppSettings(), prepare: androidx.compose.ui.test.ComposeUiTest.(UiState) -> Unit = {}) =
        runDesktopComposeUiTest(width, height) {
            val studio = loadedStudio(FakeStudioApi(), live = true)
            runBlocking {
                // a little history for the activity feed
                val old = Samples.nodes.first { it.id == "n_old" }
                studio.apply(Event.NodeUpdated(old.copy(state = com.bitlakelab.cavstudio.model.NodeState.Online)))
                studio.apply(Event.NodeUpdated(old))
                studio.apply(Event.EnrollCodeUsed("BCDF-****", "n_gpu"))
                studio.apply(Event.RoundCompleted("r_embed", Samples.rounds[10]))
                studio.apply(Event.RoundCompleted("r_embed", Samples.rounds[11]))
            }
            val ui = UiState(screen)
            setContent { TestStudio(studio, ui, settings = settings) }
            waitForIdle()
            prepare(ui)
            shoot(name)
        }

    @Test fun panel() = screen("01-panel", Screen.Panel) { waitFor("run-card-r_embed") }

    @Test fun instances() = screen("02-instances", Screen.Instances) { waitFor("node-n_mbp") }

    @Test
    fun enrollDialog() = runDesktopComposeUiTest(w, h) {
        val studio = loadedStudio(FakeStudioApi(), live = true)
        setContent { TestStudio(studio, UiState(Screen.Instances)) }
        onNodeWithTag("add-instance").performClick()
        waitFor("enroll-dialog")
        shoot("03a-enroll-options")
        onNodeWithTag("enroll-labels").performTextInput("lab")
        onNodeWithTag("enroll-create").performClick()
        waitFor("enroll-code")
        runBlocking {
            studio.apply(Event.NodeUpdated(Samples.nodes.first { it.id == "n_gpu" }.copy(id = "n_joined", name = "docker-c")))
            studio.apply(Event.EnrollCodeUsed("BCDF-****", "n_joined"))
        }
        waitFor("enroll-joined")
        shoot("03b-enroll-code")
    }

    @Test
    fun data() = screen("04-data", Screen.Data) {
        onNodeWithTag("dataset-d_toy").performClick()
        waitFor("version-v_toy3")
        onNodeWithTag("version-v_toy3").performClick()
        waitFor("preview")
    }

    @Test
    fun dataDialogs() = runDesktopComposeUiTest(w, h) {
        val studio = loadedStudio(FakeStudioApi(), live = true)
        setContent { TestStudio(studio, UiState(Screen.Data)) }
        onNodeWithTag("new-dataset").performClick()
        waitFor("create-dataset")
        shoot("05a-new-dataset")
        onNodeWithTag("dialog-close").performClick()
        waitUntil { !exists("create-dataset") }
        onNodeWithTag("dataset-d_toy").performClick()
        onNodeWithTag("variant-v_toy2").performClick()
        waitFor("variant-dialog")
        onNodeWithTag("add-op").performClick()
        onNodeWithTag("op-word_dropout").performClick()
        onNodeWithTag("add-op").performClick()
        onNodeWithTag("op-holdout").performClick()
        waitFor("op-card-1")
        shoot("05b-new-variant")
    }

    @Test
    fun architectures() = screen("06-architectures", Screen.Architectures) {
        onNodeWithTag("template-sentence-encoder").performClick()
        waitFor("block-5")
        waitUntil(timeoutMillis = 5_000) { exists("analysis-valid") }
    }

    @Test fun runs() = screen("07-runs", Screen.Runs) { waitFor("run-row-r_embed") }

    @Test
    fun wizard() = runDesktopComposeUiTest(w, h) {
        val studio = loadedStudio(FakeStudioApi(), live = true)
        setContent { TestStudio(studio, UiState(Screen.Runs)) }
        onNodeWithTag("new-run").performClick()
        waitFor("run-wizard")
        shoot("08a-wizard-goal")
        onNodeWithTag("wizard-next").performClick()
        onNodeWithTag("wizard-next").performClick()
        shoot("08b-wizard-recipe")
        onNodeWithTag("wizard-next").performClick()
        shoot("08c-wizard-instances")
        onNodeWithTag("wizard-tab-Expert").performClick()
        waitFor("recipe-form")
        shoot("08d-wizard-expert")
    }

    @Test
    fun runDetail() = screen("09a-run-detail", Screen.RunDetail("r_embed")) { waitFor("chart-train-loss") }

    @Test
    fun runDetailFullPage() = screen("09b-run-detail-full", Screen.RunDetail("r_embed"), height = 2300) {
        waitFor("chart-train-loss")
        waitFor("checkpoints")
    }

    @Test
    fun branchedRun() = screen("09c-run-branch", Screen.RunDetail("r_branch")) { waitFor("parent-link") }

    @Test
    fun playground() = runDesktopComposeUiTest(w, h) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api, live = true)
        setContent { TestStudio(studio, UiState(Screen.Playground)) }
        waitFor("projection-chart")
        waitUntil { api.bodies.any { it is InferRequest && it.op is InferOp.Project } }
        onNodeWithTag("neighbors-query").performTextInput("cat")
        onNodeWithTag("neighbors-go").performClick()
        onNodeWithTag("sim-a").performTextInput("cat")
        onNodeWithTag("sim-b").performTextInput("dog")
        onNodeWithTag("sim-go").performClick()
        waitFor("sim-score")
        shoot("10-playground")
    }

    @Test fun settings() = screen("11-settings", Screen.Settings) { waitFor("settings-status") }

    @Test fun settingsRemote() = screen("11b-settings-remote", Screen.Settings, settings = AppSettings(mode = ControlMode.Remote, remoteUrl = "http://192.168.0.10:7700", expert = true))

    @Test
    fun startScreens() = runDesktopComposeUiTest(w, h) {
        val error: String? = null
        setContent {
            CompositionLocalProvider(LocalPlatform provides FakePlatform()) {
                CavStudioTheme {
                    Box(Modifier.fillMaxSize().background(Brand.background)) {
                        StartScreen(
                            ControlMode.Local,
                            listOf("$ cav-studio-control --data-dir /data --listen 0.0.0.0:7700", "listening on 0.0.0.0:7700"),
                            error, onRetry = {}, onSettings = {},
                        )
                    }
                }
            }
        }
        shoot("12-start")
    }

    @Test
    fun englishPanel() = runDesktopComposeUiTest(w, h) {
        useLanguage("en")
        try {
            val studio = loadedStudio(FakeStudioApi(), live = true)
            setContent { TestStudio(studio, UiState(Screen.RunDetail("r_embed")), settings = AppSettings(language = "en")) }
            waitFor("chart-train-loss")
            assertTrue(hasTextNode("Training loss per instance"))
            shoot("13-run-detail-en")
        } finally {
            useLanguage("es")
        }
    }
}
