package com.bitlakelab.cavstudio.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.Modifier
import com.bitlakelab.cavstudio.ui.theme.Brand
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.onAllNodesWithTag
import androidx.compose.ui.test.onLast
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

    @Test fun panel() = screen("01-panel", Screen.Panel) { waitFor("run-card-r_embed"); waitFor("activity") }

    @Test fun instances() = screen("02a-instances", Screen.Instances) { waitFor("node-n_mbp") }

    @Test
    fun instancesWithThePickerOpen() = screen("02b-instances-label-picker", Screen.Instances) {
        waitFor("node-n_mbp")
        onNodeWithTag("nodes-labels").performClick()
        waitFor("label-picker-list")
    }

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
        onNodeWithTag("dataset-d_story").performClick()
        waitFor("preview")
        waitFor("record-0")
    }

    @Test
    fun dataDialogs() = runDesktopComposeUiTest(w, h) {
        val studio = loadedStudio(FakeStudioApi(), live = true)
        setContent { TestStudio(studio, UiState(Screen.Data)) }
        onNodeWithTag("new-dataset").performClick()
        waitFor("create-dataset")
        shoot("05a-new-dataset")
        onNodeWithTag("source-Files").performClick()
        shoot("05b-new-dataset-files")
        onNodeWithTag("dialog-close").performClick()
        waitUntil { !exists("create-dataset") }
        onNodeWithTag("dataset-d_toy").performClick()
        waitFor("variant-v_toy2")
        onNodeWithTag("variant-v_toy2").performClick()
        waitFor("variant-dialog")
        onNodeWithTag("add-op").performClick()
        onNodeWithTag("op-word_dropout").performClick()
        onNodeWithTag("add-op").performClick()
        onNodeWithTag("op-holdout").performClick()
        waitFor("op-card-1")
        shoot("05c-new-variant")
    }

    @Test
    fun architectures() = screen("06a-architectures", Screen.Architectures) {
        waitFor("block-0")
        waitUntil(timeoutMillis = 5_000) { exists("analysis-valid") }
    }

    @Test
    fun templateCatalog() = screen("06b-template-catalog", Screen.Architectures) {
        waitFor("block-0")
        onNodeWithTag("arch-template").performClick()
        waitFor("template-picker-item-llama-tiny")
        onNodeWithTag("template-picker-item-llama-tiny").performClick()
        waitFor("template-detail")
    }

    @Test
    fun nestedLlamaInTheEditor() = screen("06c-architectures-llama", Screen.Architectures, height = 1500) {
        waitFor("block-0")
        onNodeWithTag("arch-template").performClick()
        waitFor("template-picker-item-llama-tiny")
        onNodeWithTag("template-picker-item-llama-tiny").performClick()
        waitFor("template-use")
        onNodeWithTag("template-use").performClick()
        waitUntil { !exists("template-picker") }
        waitFor("block-1.0.1")
        waitUntil(timeoutMillis = 5_000) { exists("analysis-kv") }
    }

    @Test fun runs() = screen("07-runs", Screen.Runs) { waitFor("run-row-r_embed") }

    @Test
    fun wizard() = runDesktopComposeUiTest(w, h) {
        val studio = loadedStudio(FakeStudioApi(), live = true)
        setContent { TestStudio(studio, UiState(Screen.Runs)) }
        onNodeWithTag("new-run").performClick()
        waitFor("run-wizard")
        waitFor("goal-word2vec")
        shoot("08a-wizard-goal")
        onNodeWithTag("wizard-next").performClick()
        waitFor("wizard-dataset")
        shoot("08b-wizard-data")
        onNodeWithTag("wizard-dataset").performClick()
        waitFor("dataset-picker-list")
        shoot("08c-wizard-dataset-picker")
        onNodeWithTag("dataset-picker-close").performClick()
        onNodeWithTag("wizard-tab-Expert").performClick()
        waitFor("recipe-form")
        shoot("08d-wizard-expert")
    }

    @Test
    fun wizardFromAPretrainedModel() = runDesktopComposeUiTest(w, h) {
        val studio = loadedStudio(FakeStudioApi(), live = true)
        setContent { TestStudio(studio, UiState(Screen.Runs)) }
        onNodeWithTag("new-run").performClick()
        waitFor("wizard-bases")
        onNodeWithTag("wizard-bases").performClick()
        waitFor("base-picker-item-ba_mm")
        shoot("08e-wizard-bases")
        onNodeWithTag("base-import").performClick()
        waitFor("import-base")
        shoot("08f-wizard-import-base")
        onAllNodesWithTag("dialog-close").onLast().performClick()
        onNodeWithTag("base-picker-item-ba_mm").performClick()
        waitFor("wizard-chosen-base")
        shoot("08g-wizard-from-base")
    }

    @Test
    fun runDetail() = screen("09a-run-detail", Screen.RunDetail("r_embed")) { waitFor("chart-train-loss") }

    @Test
    fun runDetailFullPage() = screen("09b-run-detail-full", Screen.RunDetail("r_embed"), height = 2600) {
        waitFor("chart-train-loss")
        waitFor("checkpoints")
    }

    @Test
    fun branchedRun() = screen("09c-run-branch", Screen.RunDetail("r_branch")) { waitFor("parent-link") }

    @Test
    fun languageModelRun() = screen("09d-run-detail-lm", Screen.RunDetail("r_lm")) {
        waitFor("chart-perplexity")
        waitFor("run-engines")
    }

    @Test
    fun languageModelRunFullPage() = screen("09e-run-detail-lm-full", Screen.RunDetail("r_lm"), height = 2600) {
        waitFor("chart-perplexity")
        waitFor("chart-tokens")
        waitFor("checkpoints")
    }

    @Test
    fun playground() = runDesktopComposeUiTest(w, h) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api, live = true)
        val ui = UiState(Screen.Panel).apply { openPlayground("r_embed", null) }
        setContent { TestStudio(studio, ui) }
        waitFor("projection-chart")
        waitUntil { api.bodies.any { it is InferRequest && it.op is InferOp.Project } }
        onNodeWithTag("neighbors-query").performTextInput("cat")
        onNodeWithTag("neighbors-go").performClick()
        onNodeWithTag("sim-a").performTextInput("cat")
        onNodeWithTag("sim-b").performTextInput("dog")
        onNodeWithTag("sim-go").performClick()
        waitFor("sim-score")
        shoot("10a-playground")
    }

    @Test
    fun playgroundGenerates() = runDesktopComposeUiTest(w, h) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api, live = true)
        val ui = UiState(Screen.Panel).apply { openPlayground("r_lm", null) }
        setContent { TestStudio(studio, ui) }
        waitFor("generate-prompt")
        onNodeWithTag("generate-prompt").performTextInput("Había una vez")
        onNodeWithTag("generate-go").performClick()
        waitFor("generate-stats")
        onNodeWithTag("perplexity-text").performTextInput("El gato duerme en la casa.")
        onNodeWithTag("perplexity-go").performClick()
        waitFor("perplexity-value")
        shoot("10b-playground-generate")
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
            setContent { TestStudio(studio, UiState(Screen.RunDetail("r_lm")), settings = AppSettings(language = "en")) }
            waitFor("chart-perplexity")
            assertTrue(hasTextNode("Training loss per instance"))
            shoot("13-run-detail-en")
        } finally {
            useLanguage("es")
        }
    }
}
