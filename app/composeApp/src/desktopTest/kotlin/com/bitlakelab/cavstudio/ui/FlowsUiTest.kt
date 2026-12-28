package com.bitlakelab.cavstudio.ui

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.onAllNodesWithTag
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextClearance
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.runDesktopComposeUiTest
import com.bitlakelab.cavstudio.app.AppController
import com.bitlakelab.cavstudio.app.AppSettings
import com.bitlakelab.cavstudio.app.FakeConnector
import com.bitlakelab.cavstudio.app.LocalPlatform
import com.bitlakelab.cavstudio.app.MemorySettingsStore
import com.bitlakelab.cavstudio.app.PickedFile
import com.bitlakelab.cavstudio.model.ArchitectureRef
import com.bitlakelab.cavstudio.model.TokenizerKind
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.model.CreateBase
import com.bitlakelab.cavstudio.model.BaseSource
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
import com.bitlakelab.cavstudio.model.Layer
import com.bitlakelab.cavstudio.model.MembershipChange
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.ParentRef
import com.bitlakelab.cavstudio.model.Promote
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.model.UpdateNode
import com.bitlakelab.cavstudio.testing.FakeStudioApi
import com.bitlakelab.cavstudio.testing.Samples
import com.bitlakelab.cavstudio.ui.theme.CavStudioTheme
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertTrue

@OptIn(ExperimentalTestApi::class)
class FlowsUiTest {
    @BeforeTest
    fun spanish() = useLanguage("es")

    @Test
    fun theAppStartsTheControlAndShowsThePanel() = runDesktopComposeUiTest(1440, 920) {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val controller = AppController(MemorySettingsStore(), FakeConnector(), { FakeStudioApi() }, scope) { Samples.NOW }
        setContent {
            androidx.compose.runtime.CompositionLocalProvider(LocalPlatform provides FakePlatform()) {
                CavStudioTheme { StudioApp(controller, ticking = false) }
            }
        }
        controller.start()
        waitFor("nav-panel", 10_000)
        waitUntil(timeoutMillis = 5_000) { exists("run-card-r_embed") }
        onNodeWithTag("nav-instances").performClick()
        waitFor("node-n_gpu")
        onNodeWithTag("nav-settings").performClick()
        waitFor("settings-status")
        scope.cancel()
    }

    @Test
    fun theStartScreenReportsAFailure() = runDesktopComposeUiTest(1200, 800) {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val controller = AppController(MemorySettingsStore(), FakeConnector(fail = "cav-studio-control was not found"), { FakeStudioApi() }, scope) { 0 }
        setContent {
            androidx.compose.runtime.CompositionLocalProvider(LocalPlatform provides FakePlatform()) {
                CavStudioTheme { StudioApp(controller, ticking = false) }
            }
        }
        controller.start()
        waitFor("start-error", 10_000)
        onNodeWithTag("start-error").assertTextContains("cav-studio-control was not found")
        scope.cancel()
    }

    @Test
    fun enrollShowsTheCodeCommandsAndTheJoin() = runDesktopComposeUiTest(1440, 920) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api)
        val platform = FakePlatform()
        setContent { TestStudio(studio, UiState(Screen.Instances), platform = platform) }
        onNodeWithTag("add-instance").performClick()
        waitFor("enroll-dialog")
        onNodeWithTag("enroll-labels").performTextInput("lab, gpu")
        onNodeWithTag("enroll-create").performClick()
        waitFor("enroll-code")
        onNodeWithTag("enroll-code").assertTextContains("BCDF-GHJK")
        onNodeWithTag("enroll-countdown").assertTextContains("10:00", substring = true)
        assertEquals(CreateEnrollCode(listOf("lab", "gpu"), 600, 1), api.bodies.filterIsInstance<CreateEnrollCode>().single())
        assertTrue(hasTextNode("cav-studio-agent join --server http://192.168.0.10:7700 --code BCDF-GHJK"))
        assertTrue(hasTextNode("docker run -d -e CAV_STUDIO_SERVER=http://192.168.0.10:7700"))

        // the agent joins: the dialog says so
        val joined = Samples.nodes.first { it.id == "n_gpu" }.copy(id = "n_joined", name = "a-nuevo-pc")
        api.nodes = api.nodes + joined
        runBlocking { studio.apply(Event.NodeUpdated(joined)) }
        runBlocking { studio.apply(Event.EnrollCodeUsed("BCDF-****", "n_joined")) }
        waitFor("enroll-joined")
        assertTrue(hasTextNode("nuevo-pc se ha unido a la flota"))
        onNodeWithTag("enroll-done").performClick()
        waitUntil { !exists("enroll-dialog") }
        // closing the dialog reads the list again: the new instance is in it (first by name)
        waitFor("node-n_joined")
    }

    @Test
    fun anInstanceThatIsNotOnThePageIsOfferedAsNew() = runDesktopComposeUiTest(1440, 920) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api)
        setContent { TestStudio(studio, UiState(Screen.Instances)) }
        waitFor("node-n_gpu")
        // a row that is loaded is patched in place
        val gpu = Samples.nodes.first { it.id == "n_gpu" }
        runBlocking { studio.apply(Event.NodeUpdated(gpu.copy(name = "gpu-renombrada"))) }
        waitUntil { hasTextNode("gpu-renombrada") }
        assertTrue(!exists("nodes-new"))
        // one that is not is never slipped in: the list says how many are new and reads again on a click
        val joined = gpu.copy(id = "n_aaa", name = "aaa-nueva")
        api.nodes = api.nodes + joined
        runBlocking { studio.apply(Event.NodeUpdated(joined)) }
        waitFor("nodes-new")
        assertTrue(!exists("node-n_aaa"))
        onNodeWithTag("nodes-new").performClick()
        waitFor("node-n_aaa")
        assertTrue(!exists("nodes-new"))
    }

    @Test
    fun drainAndRevokeAnInstance() = runDesktopComposeUiTest(1440, 920) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api)
        setContent { TestStudio(studio, UiState(Screen.Instances)) }
        onNodeWithTag("node-menu-n_gpu").performClick()
        onNodeWithTag("node-drain").performClick()
        waitUntil { studio.fleet.node("n_gpu")?.state == NodeState.Draining }
        assertEquals(UpdateNode(drain = true), api.bodies.last())
        onNodeWithTag("node-menu-n_gpu").performClick()
        onNodeWithTag("node-revoke").performClick()
        onNodeWithTag("confirm").performClick()
        waitUntil { studio.fleet.node("n_gpu")?.state == NodeState.Revoked }
        assertTrue("DELETE nodes/n_gpu" in api.calls)
    }

    @Test
    fun createASyntheticDatasetAndAVariant() = runDesktopComposeUiTest(1440, 920) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api)
        setContent { TestStudio(studio, UiState(Screen.Data)) }
        onNodeWithTag("new-dataset").performClick()
        waitFor("create-dataset")
        onNodeWithTag("dataset-name").performTextInput("juguete")
        onNodeWithTag("records").performTextClearance()
        onNodeWithTag("records").performTextInput("2000")
        onNodeWithTag("create-dataset-ok").performClick()
        waitUntil { api.bodies.any { it is CreateDataset } }
        val created = api.bodies.filterIsInstance<CreateDataset>().single()
        assertEquals("juguete", created.name)
        assertEquals(DatasetKind.Text, created.kind)
        assertEquals(2000, (created.source as DatasetSource.Synthetic).records)
        waitUntil { !exists("create-dataset") }

        // a variant of semantic_toy v1: lowercase, then word dropout
        onNodeWithTag("dataset-d_toy").performClick()
        waitFor("variant-v_toy1")
        onNodeWithTag("variant-v_toy1").performClick()
        waitFor("variant-dialog")
        onNodeWithTag("add-op").performClick()
        onNodeWithTag("op-lowercase").performClick()
        onNodeWithTag("add-op").performClick()
        onNodeWithTag("op-word_dropout").performClick()
        waitFor("op-card-1")
        onNodeWithTag("variant-create").performClick()
        waitUntil { api.bodies.any { it is CreateVersion } }
        val v = api.bodies.filterIsInstance<CreateVersion>().single()
        assertEquals("v_toy1", v.from)
        assertEquals(DatasetOp.Lowercase, v.ops[0])
        assertIs<DatasetOp.WordDropout>(v.ops[1])
    }

    @Test
    fun pasteTextAndPickAFile() = runDesktopComposeUiTest(1440, 920) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api)
        val platform = FakePlatform(picked = PickedFile("faq.jsonl", "{\"a\":\"hola\",\"b\":\"buenas\"}\n"))
        setContent { TestStudio(studio, UiState(Screen.Data), platform = platform) }
        onNodeWithTag("new-dataset").performClick()
        onNodeWithTag("source-Text").performClick()
        onNodeWithTag("dataset-name").performTextInput("mis frases")
        onNodeWithTag("dataset-text").performTextInput("el gato duerme\nel perro corre\n")
        onNodeWithTag("create-dataset-ok").performClick()
        waitUntil { api.bodies.any { it is CreateDataset } }
        assertEquals(DatasetSource.Text("el gato duerme\nel perro corre\n"), api.bodies.filterIsInstance<CreateDataset>().single().source)

        waitUntil { !exists("create-dataset") }
        onNodeWithTag("new-dataset").performClick()
        onNodeWithTag("kind-Pairs").performClick()
        onNodeWithTag("source-Files").performClick()
        onNodeWithTag("pick-files").performClick()
        waitFor("picked-0")
        onNodeWithTag("create-dataset-ok").performClick()
        waitUntil { api.bodies.filterIsInstance<CreateDataset>().size == 2 }
        val file = api.bodies.filterIsInstance<CreateDataset>().last()
        assertEquals(DatasetKind.Pairs, file.kind)
        assertEquals("faq", file.name)
        assertEquals(listOf("faq.jsonl"), assertIs<DatasetSource.Files>(file.source).files.map { it.name })
    }

    @Test
    fun buildAnArchitectureWithLiveAnalysis() = runDesktopComposeUiTest(1440, 920) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api)
        val platform = FakePlatform()
        setContent { TestStudio(studio, UiState(Screen.Architectures), platform = platform) }
        // the first template is loaded and analyzed
        waitFor("block-0")
        waitFor("analysis-params")
        // word2vec at its reference vocabulary (412 words): 2 × 412 × 64
        onNodeWithTag("analysis-params").assertTextContains("52.7 K")
        // the catalog: the sentence encoder, opened in the editor
        onNodeWithTag("arch-template").performClick()
        waitFor("template-picker-item-sentence-encoder")
        onNodeWithTag("template-picker-item-sentence-encoder").performClick()
        waitFor("template-use")
        onNodeWithTag("template-use").performClick()
        waitUntil { !exists("template-picker") }
        waitFor("block-5")
        // add a dropout after the last block, move it up, remove the LayerNorm
        onNodeWithTag("palette-dropout").performClick()
        waitFor("block-6")
        onNodeWithTag("up-6").performScrollTo().performClick()
        onNodeWithTag("remove-4").performScrollTo().performClick()
        waitUntil(timeoutMillis = 5_000) {
            api.bodies.filterIsInstance<com.bitlakelab.cavstudio.model.AnalyzeRequest>().lastOrNull()?.spec?.layers ==
                listOf(Layer.Embedding(64), Layer.MeanPool, Layer.Linear(64), Layer.Activation(com.bitlakelab.cavstudio.model.ActivationFunction.Gelu), Layer.Dropout(0.1f), Layer.L2Normalize)
        }
        waitFor("analysis-valid")
        // share and save
        onNodeWithTag("arch-copy").performClick()
        assertTrue(platform.clipboard.orEmpty().contains("\"type\": \"dropout\""), platform.clipboard)
        onNodeWithTag("arch-name").performTextClearance()
        onNodeWithTag("arch-name").performTextInput("mi codificador")
        onNodeWithTag("arch-save").performClick()
        waitUntil { api.bodies.any { it is CreateArchitecture } }
        assertEquals("mi codificador", api.bodies.filterIsInstance<CreateArchitecture>().single().name)

        // paste a shared spec
        platform.clipboard = """{"schema":1,"name":"pegado","task":"embedding_sgns","layers":[{"type":"embedding","dim":32}]}"""
        onNodeWithTag("arch-paste").performClick()
        waitUntil { !exists("block-1") }
        assertTrue(hasTextNode("pegado"))
    }

    @Test
    fun invalidArchitecturesShowTheErrors() = runDesktopComposeUiTest(1440, 920) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api)
        setContent { TestStudio(studio, UiState(Screen.Architectures)) }
        waitFor("block-0")
        onNodeWithTag("palette-linear").performClick()
        waitUntil(timeoutMillis = 5_000) { exists("analysis-issue") }
        assertTrue(hasTextNode("word2vec takes exactly one Embedding block"))
    }

    @Test
    fun guidedWizardCreatesARun() = runDesktopComposeUiTest(1440, 920) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api)
        val ui = UiState(Screen.Runs)
        setContent { TestStudio(studio, ui) }
        onNodeWithTag("new-run").performClick()
        waitFor("run-wizard")
        waitFor("goal-word2vec")
        onNodeWithTag("goal-word2vec").performClick()
        onNodeWithTag("wizard-next").performClick()
        // data: semantic_toy, then its "noisy x2" version, both from pickers
        waitFor("wizard-dataset")
        onNodeWithTag("wizard-dataset").performClick()
        waitFor("dataset-picker-item-d_toy")
        onNodeWithTag("dataset-picker-item-d_toy").performClick()
        waitUntil { !exists("dataset-picker") }
        onNodeWithTag("wizard-version").performClick()
        waitFor("version-picker-item-v_toy3")
        onNodeWithTag("version-picker-item-v_toy3").performClick()
        waitUntil { !exists("version-picker") }
        onNodeWithTag("wizard-next").performClick()
        onNodeWithTag("preset-quick").performClick()
        onNodeWithTag("wizard-next").performClick()
        // pick instances by hand
        onNodeWithTag("wizard-auto").performClick()
        onNodeWithTag("wizard-next").assertIsNotEnabled()
        onNodeWithTag("wizard-nodes").performClick()
        waitFor("node-picker-item-n_gpu")
        onNodeWithTag("node-picker-item-n_gpu").performClick()
        onNodeWithTag("node-picker-item-n_mbp").performClick()
        onNodeWithTag("node-picker-confirm").performClick()
        waitFor("chosen-n_mbp")
        onNodeWithTag("wizard-next").assertIsEnabled()
        onNodeWithTag("wizard-next").performClick()
        onNodeWithTag("run-name").performTextInput("prueba rápida")
        onNodeWithTag("run-hypothesis").performTextInput("el ruido ayuda")
        onNodeWithTag("wizard-create").performClick()
        waitUntil { api.bodies.any { it is CreateRun } }
        val run = api.bodies.filterIsInstance<CreateRun>().single()
        assertEquals("prueba rápida", run.name)
        assertEquals("v_toy3", run.datasetVersion)
        assertEquals(ArchitectureRef.Template("word2vec"), run.architecture)
        assertEquals(8, run.recipe.rounds)
        assertEquals(setOf("n_gpu", "n_mbp"), run.nodes.ids.toSet())
        assertEquals(false, run.nodes.auto)
        assertEquals("el ruido ayuda", run.hypothesis)
        waitUntil { ui.screen is Screen.RunDetail }
    }

    @Test
    fun expertTabExposesTheRecipe() = runDesktopComposeUiTest(1440, 920) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api)
        setContent { TestStudio(studio, UiState(Screen.Runs), settings = AppSettings(expert = true)) }
        onNodeWithTag("new-run").performClick()
        waitFor("recipe-form")
        // a default: the newest text dataset at its latest version
        waitUntil { onAllNodesWithTag("wizard-version").fetchSemanticsNodes().isNotEmpty() && hasTextNode("tinystories") }
        onNodeWithTag("recipe-rounds").performTextClearance()
        onNodeWithTag("recipe-rounds").performTextInput("33")
        onNodeWithTag("wizard-create").performClick()
        waitUntil { api.bodies.any { it is CreateRun } }
        val run = api.bodies.filterIsInstance<CreateRun>().single()
        assertEquals(33, run.recipe.rounds)
        assertEquals("v_story1", run.datasetVersion)
        assertTrue(run.nodes.auto)
    }

    @Test
    fun runDetailControlsMembersCheckpointsAndForks() = runDesktopComposeUiTest(1440, 920) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api)
        val ui = UiState(Screen.RunDetail("r_embed"))
        val platform = FakePlatform()
        setContent { TestStudio(studio, ui, platform = platform) }
        waitFor("chart-train-loss")
        onNodeWithTag("run-round").assertTextContains("Ronda 12/20")
        assertTrue(exists("hint-StragglerEqual"))
        assertTrue(hasTextNode("entra en la siguiente ronda"), "n_gpu joins at the next round")

        // remove docker-b: pending until the next round
        onNodeWithTag("remove-member-n_dock2").performScrollTo().performClick()
        waitUntil { api.bodies.any { it is MembershipChange } }
        assertEquals(MembershipChange(remove = listOf("n_dock2")), api.bodies.filterIsInstance<MembershipChange>().last())
        waitUntil { hasTextNode("sale en la siguiente ronda") }

        // add the old laptop? it is offline, so only the GPU box is offered once it is a member: none left
        onNodeWithTag("run-pause").performClick()
        waitUntil { studio.runs.run("r_embed")?.state == RunState.Paused }
        onNodeWithTag("run-resume").performClick()
        waitUntil { studio.runs.run("r_embed")?.state == RunState.Running }

        onNodeWithTag("promote-11").performScrollTo().performClick()
        waitUntil { api.bodies.any { it is Promote } }
        assertEquals(Promote(11), api.bodies.filterIsInstance<Promote>().single())

        onNodeWithTag("fork-7").performScrollTo().performClick()
        waitFor("run-wizard")
        assertEquals(WizardSeed(ParentRef("r_embed", 7)), ui.wizard)
        assertTrue(hasTextNode("checkpoint de la ronda 7"))
    }

    @Test
    fun aRunStartsFromAnImportedModel() = runDesktopComposeUiTest(1440, 920) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api)
        val ui = UiState(Screen.Runs)
        setContent { TestStudio(studio, ui) }
        onNodeWithTag("new-run").performClick()
        waitFor("wizard-bases")
        onNodeWithTag("wizard-bases").performClick()
        waitFor("base-picker-item-ba_mm")
        // import another one from a folder, delete the old one, choose the new one
        onNodeWithTag("base-import").performClick()
        waitFor("import-base")
        onNodeWithTag("import-base-ok").assertIsNotEnabled()
        onNodeWithTag("base-path").performTextInput("/models/xlm-roberta")
        onNodeWithTag("import-base-ok").performClick()
        waitUntil { api.bases.size == 2 && !exists("import-base") }
        assertEquals(CreateBase("xlm-roberta", BaseSource.Path("/models/xlm-roberta")), api.bodies.filterIsInstance<CreateBase>().single())
        val imported = api.bases.last().id
        waitFor("base-picker-item-$imported")
        onNodeWithTag("base-delete-ba_mm").performClick()
        waitFor("confirm")
        onNodeWithTag("confirm").performClick()
        waitUntil { api.bases.size == 1 && !exists("base-picker-item-ba_mm") }
        onNodeWithTag("base-picker-item-$imported").performClick()
        waitFor("wizard-chosen-base")
        assertTrue(hasTextNode("drop, keep"))
        // it will be a sentence encoder
        onNodeWithTag("base-task").performClick()
        waitFor("base-task-1")
        onNodeWithTag("base-task-1").performClick()
        onNodeWithTag("wizard-next").performClick()
        waitFor("wizard-dataset")
        waitUntil { runCatching { onNodeWithTag("wizard-next").assertIsEnabled() }.isSuccess }
        repeat(3) { onNodeWithTag("wizard-next").performClick() }
        onNodeWithTag("wizard-create").performClick()
        waitUntil { api.bodies.any { it is CreateRun } }
        val run = api.bodies.filterIsInstance<CreateRun>().single()
        assertEquals(ArchitectureRef.Pretrained(imported, Task.EmbeddingContrastive, 512), run.architecture)
        assertEquals(TokenizerKind.Pretrained, run.recipe.tokenizer.kind)
        assertEquals(3e-5, run.recipe.innerLr)
        waitFor("run-base")
        assertTrue(hasTextNode("desde xlm-roberta"))
    }

    @Test
    fun aBranchGoesOnAsAnotherTask() = runDesktopComposeUiTest(1440, 920) {
        val encoder = Samples.running.copy(architecture = Samples.specEncoder.copy(task = Task.EmbeddingContrastive))
        val api = FakeStudioApi(runs = listOf(encoder))
        runBlocking { api.createDataset(CreateDataset("labeled", DatasetKind.Labeled, DatasetSource.Jsonl("{}"))) }
        val studio = loadedStudio(api)
        val ui = UiState(Screen.RunDetail("r_embed"))
        setContent { TestStudio(studio, ui) }
        waitFor("fork-7")
        onNodeWithTag("fork-7").performScrollTo().performClick()
        waitFor("parent-task")
        onNodeWithTag("parent-task").performClick()
        waitFor("parent-task-1")
        onNodeWithTag("parent-task-1").performClick()
        waitUntil { runCatching { onNodeWithTag("wizard-next").assertIsEnabled() }.isSuccess }
        repeat(3) { onNodeWithTag("wizard-next").performClick() }
        onNodeWithTag("wizard-create").performClick()
        waitUntil { api.bodies.any { it is CreateRun } }
        val run = api.bodies.filterIsInstance<CreateRun>().single()
        assertEquals(ArchitectureRef.Parent(Task.Classifier), run.architecture)
        assertEquals(ParentRef("r_embed", 7, resetHead = true), run.parent)
    }

    @Test
    fun pausedRunExplainsTheRedoneRound() = runDesktopComposeUiTest(1440, 920) {
        val api = FakeStudioApi(runs = listOf(Samples.running.copy(state = RunState.Paused)))
        val studio = loadedStudio(api)
        setContent { TestStudio(studio, UiState(Screen.RunDetail("r_embed"))) }
        waitFor("paused-note")
        assertTrue(hasTextNode("se repite la ronda 13"))
        assertTrue(exists("checkpoint-0"))
        assertTrue(hasTextNode("pesos iniciales"))
    }

    @Test
    fun aNodeAddedBackShowsOnce() = runDesktopComposeUiTest(1440, 920) {
        // one Member per membership stretch: docker-a left at round 4 and came back at round 6
        val members = Samples.running.members.filter { it.nodeId != "n_dock1" } +
            com.bitlakelab.cavstudio.model.Member("n_dock1", 1, leftRound = 4) + com.bitlakelab.cavstudio.model.Member("n_dock1", 6)
        val api = FakeStudioApi(runs = listOf(Samples.running.copy(members = members)))
        val studio = loadedStudio(api)
        setContent { TestStudio(studio, UiState(Screen.RunDetail("r_embed"))) }
        waitFor("member-n_dock1")
        assertEquals(1, onAllNodesWithTag("member-n_dock1").fetchSemanticsNodes().size)
        assertTrue(hasTextNode("volvió en la ronda 6"))
        assertTrue(exists("remove-member-n_dock1"))
    }

    @Test
    fun addAMemberToARun() = runDesktopComposeUiTest(1440, 920) {
        val run = Samples.running.copy(members = Samples.running.members.filter { it.nodeId != "n_gpu" })
        val api = FakeStudioApi(runs = listOf(run))
        val studio = loadedStudio(api)
        setContent { TestStudio(studio, UiState(Screen.RunDetail("r_embed"))) }
        waitFor("member-add")
        onNodeWithTag("member-add").performScrollTo().performClick()
        waitFor("node-picker-item-n_gpu")
        assertTrue(!exists("node-picker-item-n_mbp"), "members are not offered")
        onNodeWithTag("node-picker-item-n_gpu").performClick()
        onNodeWithTag("node-picker-confirm").performClick()
        waitUntil { api.bodies.any { it is MembershipChange } }
        assertEquals(MembershipChange(add = listOf("n_gpu")), api.bodies.filterIsInstance<MembershipChange>().single())
    }

    @Test
    fun playgroundAsksTheModel() = runDesktopComposeUiTest(1440, 920) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api)
        val ui = UiState(Screen.Playground)
        setContent { TestStudio(studio, ui) }
        waitFor("projection-chart")
        waitUntil { api.bodies.any { it is InferRequest && it.op is InferOp.Project } }
        // ungrouped frequent words come back in the first projection: it projects the grouped ones alone
        waitUntil { api.bodies.any { it is InferRequest && (it.op as? InferOp.Project)?.words == Samples.categories.keys.toList() } }
        onNodeWithTag("neighbors-query").performTextInput("cat")
        onNodeWithTag("neighbors-go").performClick()
        waitUntil { hasTextNode("horse") }
        assertEquals(InferRequest(null, InferOp.Neighbors("cat", 8)), api.bodies.filterIsInstance<InferRequest>().last())
        onNodeWithTag("sim-a").performTextInput("cat")
        onNodeWithTag("sim-b").performTextInput("dog")
        onNodeWithTag("sim-go").performClick()
        waitFor("sim-score")
        onNodeWithTag("sim-score").assertTextContains("0.820")
    }

    @Test
    fun tryingACheckpointOpensThePlaygroundOnIt() = runDesktopComposeUiTest(1440, 920) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api)
        val ui = UiState(Screen.RunDetail("r_embed"))
        setContent { TestStudio(studio, ui) }
        waitFor("try-4")
        onNodeWithTag("try-4").performScrollTo().performClick()
        waitFor("projection-chart")
        waitUntil { api.bodies.any { it is InferRequest } }
        assertEquals(4, api.bodies.filterIsInstance<InferRequest>().first().round)
    }

    @Test
    fun settingsSwitchModeAndLanguage() = runDesktopComposeUiTest(1440, 920) {
        val studio = loadedStudio()
        var saved = AppSettings()
        setContent {
            var settings by remember { mutableStateOf(AppSettings()) }
            TestStudio(studio, UiState(Screen.Settings), settings = settings, onSettings = { t -> settings = t(settings); saved = settings })
        }
        onNodeWithTag("settings-expert").performClick()
        waitUntil { saved.expert }
        onNodeWithTag("mode-Remote").performClick()
        onNodeWithTag("settings-url").performTextInput("http://lab:7700")
        onNodeWithTag("settings-token").performTextInput("abc")
        onNodeWithTag("settings-apply").performClick()
        waitUntil { saved.remoteUrl == "http://lab:7700" }
        assertEquals("abc", saved.remoteToken)
        onNodeWithTag("lang-en").performClick()
        waitUntil { saved.language == "en" }
    }

    @Test
    fun englishStrings() = runDesktopComposeUiTest(1440, 920) {
        useLanguage("en")
        try {
            val studio = loadedStudio()
            setContent { TestStudio(studio, UiState(Screen.Panel)) }
            waitUntil { hasTextNode("Training now") }
            assertTrue(hasTextNode("Instances"))
        } finally {
            useLanguage("es")
        }
    }
}
