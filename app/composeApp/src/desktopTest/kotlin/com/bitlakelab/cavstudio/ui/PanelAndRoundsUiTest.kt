package com.bitlakelab.cavstudio.ui

import androidx.compose.material3.SnackbarHostState
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.getBoundsInRoot
import androidx.compose.ui.test.hasAnyAncestor
import androidx.compose.ui.test.hasTestTag
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextClearance
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.runDesktopComposeUiTest
import com.bitlakelab.cavstudio.app.LocalPlatform
import com.bitlakelab.cavstudio.model.ActivityItem
import com.bitlakelab.cavstudio.model.Aggregation
import com.bitlakelab.cavstudio.model.BestBy
import com.bitlakelab.cavstudio.model.CombineRule
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.Recipes
import com.bitlakelab.cavstudio.model.Rejection
import com.bitlakelab.cavstudio.model.Selection
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.model.Weighting
import com.bitlakelab.cavstudio.testing.FakeStudioApi
import com.bitlakelab.cavstudio.testing.Samples
import com.bitlakelab.cavstudio.ui.screens.RecipeForm
import com.bitlakelab.cavstudio.ui.theme.CavStudioTheme
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put

/** The Panel's counts and capacity, its activity lines, and what the run page says about aggregation. */
@OptIn(ExperimentalTestApi::class)
class PanelAndRoundsUiTest {
    @BeforeTest
    fun spanish() = useLanguage("es")

    private fun revoked(id: String) = Samples.nodes.first { it.id == "n_nuc" }.copy(id = id, name = "gone-$id", state = NodeState.Revoked, work = null)

    @Test
    fun revokedNodesAreNotCountedInTheFleet() = runDesktopComposeUiTest(1440, 920) {
        // 7 nodes (6 at work, 1 offline) and 2 revoked ones: the fleet is 7
        val api = FakeStudioApi(nodes = Samples.nodes + revoked("n_r1") + revoked("n_r2"))
        val studio = loadedStudio(api)
        setContent { TestStudio(studio, UiState(Screen.Panel)) }
        waitUntil { hasTextNode("6 / 7", substring = false) }
        assertTrue(!hasTextNode("6 / 9", substring = false))
        assertTrue(api.queries.any { (route, q) -> route == "nodes" && q.limit == 1 && q.filters["state"] == listOf("online", "busy", "draining", "offline") })

        // a node revoked while the Panel is open leaves the count
        val gone = Samples.nodes.first { it.id == "n_dock2" }.copy(state = NodeState.Revoked, work = null)
        api.nodes = api.nodes.map { if (it.id == gone.id) gone else it }
        runBlocking { studio.apply(Event.NodeUpdated(gone)) }
        waitUntil(timeoutMillis = 5_000) { hasTextNode("6 / 6", substring = false) }
    }

    @Test
    fun capacityShowsCpuAndGpuApart() = runDesktopComposeUiTest(1440, 920) {
        val studio = loadedStudio(FakeStudioApi())
        setContent { TestStudio(studio, UiState(Screen.Panel)) }
        waitFor("capacity-gpu")
        // CPU from the calibrations, GPU from the RTX 3060 (12.7) and the M4 GPU (4.3)
        assertTrue(figure("capacity-cpu", "CPU GFLOPS") && figure("capacity-cpu", "950"))
        assertTrue(figure("capacity-gpu", "GPU TFLOPS") && figure("capacity-gpu", "17"))
    }

    private fun androidx.compose.ui.test.ComposeUiTest.figure(tag: String, text: String) =
        onAllNodes(hasText(text, substring = false) and hasAnyAncestor(hasTestTag(tag)), useUnmergedTree = true).fetchSemanticsNodes().isNotEmpty()

    @Test
    fun bothFiguresFitTheTileAtTheSmallestWindow() = runDesktopComposeUiTest(1100, 720) {
        val studio = loadedStudio(FakeStudioApi())
        setContent { TestStudio(studio, UiState(Screen.Panel)) }
        waitFor("capacity-gpu")
        val tile = onNodeWithTag("panel-capacity", useUnmergedTree = true).getBoundsInRoot()
        val gpu = onNodeWithTag("capacity-gpu", useUnmergedTree = true).getBoundsInRoot()
        assertTrue(gpu.right <= tile.right, "GPU figure ends at ${gpu.right}, the tile at ${tile.right}")
    }

    @Test
    fun capacityWithoutAcceleratorsIsOneFigure() = runDesktopComposeUiTest(1440, 920) {
        val cpuOnly = Samples.nodes.filter { it.id != "n_gpu" && it.id != "n_mini" }
        val studio = loadedStudio(FakeStudioApi(nodes = cpuOnly))
        setContent { TestStudio(studio, UiState(Screen.Panel)) }
        waitFor("panel-capacity")
        waitUntil { hasTextNode("378 GFLOPS", substring = false) }
        assertTrue(!exists("capacity-gpu"))
    }

    private fun short(seq: Long, round: Int, usable: Int, quorum: Int, attempt: Int, retrying: Boolean) = ActivityItem(
        seq, Samples.NOW - 1_000, "round_short", "r_embed", runName = "word2vec semantic_toy",
        data = buildJsonObject {
            put("round", round); put("usable", usable); put("quorum", quorum); put("attempt", attempt); put("retrying", retrying)
            put("reason", "round $round: $usable usable results, the recipe's quorum is $quorum")
        },
    )

    private val shortLines = listOf(
        short(103, 4, 2, 3, 1, true),
        short(102, 5, 1, 3, 3, false),
        short(101, 6, 3, 2, 2, true),
    )

    @Test
    fun aShortRoundHasItsOwnLine() = runDesktopComposeUiTest(1440, 920) {
        val studio = loadedStudio(FakeStudioApi(activityItems = shortLines + Samples.activity))
        setContent { TestStudio(studio, UiState(Screen.Panel)) }
        waitFor("activity-103")
        assertTrue(hasTextNode("«word2vec semantic_toy»: la ronda 4 no llegó al mínimo (2 de 3 resultados válidos), intento 1 de 3; se repite", substring = false))
        assertTrue(hasTextNode("«word2vec semantic_toy»: la ronda 5 no llegó al mínimo (1 de 3 resultados válidos) 3 veces seguidas; el entrenamiento se detiene", substring = false))
        // enough for the quorum, too few for a trimmed mean
        assertTrue(hasTextNode("la ronda 6 no llegó al mínimo (3 resultados válidos, pocos para la media recortada), intento 2 de 3"))
        assertTrue(!hasTextNode("round_short"), "not the generic line")
    }

    @Test
    fun aShortRoundInEnglish() = runDesktopComposeUiTest(1440, 920) {
        useLanguage("en")
        try {
            val studio = loadedStudio(FakeStudioApi(activityItems = shortLines + Samples.activity))
            setContent { TestStudio(studio, UiState(Screen.Panel)) }
            waitFor("activity-103")
            assertTrue(hasTextNode("“word2vec semantic_toy”: round 4 fell short (2 of 3 usable results), attempt 1 of 3; running it again", substring = false))
            assertTrue(hasTextNode("“word2vec semantic_toy”: round 5 fell short (1 of 3 usable results) 3 times in a row; the run stops", substring = false))
        } finally {
            useLanguage("es")
        }
    }

    @Test
    fun aCustomAggregationIsShownWithTheRecipe() = runDesktopComposeUiTest(1440, 920) {
        val aggregation = Aggregation(Weighting.Uniform, maxWeight = 0.5, rule = CombineRule.TrimmedMean(1), quorum = 2, maxDistanceRatio = 2.5)
        val run = Samples.running.copy(recipe = Samples.running.recipe.copy(aggregation = aggregation))
        val studio = loadedStudio(FakeStudioApi(runs = listOf(run)))
        setContent { TestStudio(studio, UiState(Screen.RunDetail("r_embed"))) }
        waitFor("recipe-aggregation")
        assertTrue(hasTextNode("media recortada (1 por extremo) · pesos iguales · peso máx. 50 % · quórum 2 · distancia máx. 2.5× la mediana", substring = false))
    }

    @Test
    fun aClassifierRecipeAsksForTheLabelItLooksFor() = runDesktopComposeUiTest(1440, 920) {
        var recipe by mutableStateOf(Recipes.default(Task.Classifier))
        var task by mutableStateOf(Task.Classifier)
        setContent {
            val scope = rememberCoroutineScope()
            CompositionLocalProvider(
                LocalPlatform provides remember { FakePlatform() },
                LocalNotifier provides remember { Notifier(SnackbarHostState(), scope) },
                LocalExpert provides false,
            ) { CavStudioTheme { RecipeForm(recipe, task, { recipe = it }, full = false) } }
        }
        waitFor("recipe-positive")
        onNodeWithTag("recipe-positive").performTextInput("yes")
        onNodeWithTag("recipe-top-k").performTextClearance()
        onNodeWithTag("recipe-top-k").performTextInput("8")
        onNodeWithTag("recipe-best-by").performClick()
        onNodeWithTag("recipe-best-by-${BestBy.TopK.ordinal}").performClick()
        waitUntil { recipe.selection == Selection(BestBy.TopK, "yes", 8) }
        // the others show it only among all the fields
        task = Task.EmbeddingSgns
        waitUntil { !exists("recipe-selection-row") }
    }

    @Test
    fun theDefaultAggregationIsNotShown() = runDesktopComposeUiTest(1440, 920) {
        val studio = loadedStudio(FakeStudioApi())
        setContent { TestStudio(studio, UiState(Screen.RunDetail("r_embed"))) }
        waitFor("members")
        waitFor("round-12")
        assertTrue(!exists("recipe-aggregation"))
        // rounds recorded without weights say nothing about them
        assertTrue(!exists("member-share-n_mbp"))
    }

    @Test
    fun membersShowTheirWeightAndDriftAndRejectedResultsAreMarked() = runDesktopComposeUiTest(1440, 920) {
        val last = Samples.rounds.last()
        val weighed = last.copy(
            members = last.members.map { m ->
                when (m.nodeId) {
                    "n_mbp" -> m.copy(weight = 0.5, drift = 0.0123)
                    "n_dock1" -> m.copy(weight = 0.5, drift = 0.02)
                    else -> m.copy(weight = 0.0, drift = 4.5, rejected = Rejection.TooFar)
                }
            },
        )
        val api = FakeStudioApi(roundsByRun = mutableMapOf("r_embed" to Samples.rounds.dropLast(1) + weighed))
        val studio = loadedStudio(api)
        setContent { TestStudio(studio, UiState(Screen.RunDetail("r_embed"))) }
        waitFor("member-share-n_mbp")
        assertTrue(hasTextNode("peso 50 % · deriva 0.0123", substring = false))
        assertTrue(hasTextNode("descartado: demasiado lejos", substring = false))
        waitFor("round-member-12-n_dock2")
        waitUntil { hasTextNode("✕ docker-b", substring = false) }
        assertEquals(false, hasTextNode("✕ docker-a", substring = false))
    }
}
