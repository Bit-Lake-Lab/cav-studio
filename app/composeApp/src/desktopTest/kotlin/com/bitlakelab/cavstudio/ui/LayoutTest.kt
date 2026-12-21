package com.bitlakelab.cavstudio.ui

import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.getBoundsInRoot
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.performTextReplacement
import androidx.compose.ui.test.runDesktopComposeUiTest
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.DpRect
import androidx.compose.ui.unit.dp
import com.bitlakelab.cavstudio.app.AppSettings
import com.bitlakelab.cavstudio.model.ArchitectureRef
import com.bitlakelab.cavstudio.model.CreateRun
import com.bitlakelab.cavstudio.model.InferOp
import com.bitlakelab.cavstudio.model.InferRequest
import com.bitlakelab.cavstudio.testing.FakeStudioApi
import com.bitlakelab.cavstudio.ui.components.FieldBoxHeight
import com.bitlakelab.cavstudio.ui.components.FieldLabelSlot
import kotlin.math.abs
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Fields side by side line up: a dropdown or a picker next to a text input has the same top and
 * the same height, and a button beside them sits on the middle of the field box.
 */
@OptIn(ExperimentalTestApi::class)
class LayoutTest {
    @BeforeTest
    fun spanish() = useLanguage("es")

    private fun androidx.compose.ui.test.ComposeUiTest.bounds(tag: String): DpRect = onNodeWithTag(tag, useUnmergedTree = true).getBoundsInRoot()

    private fun assertSameBox(a: DpRect, b: DpRect, what: String) {
        assertTrue(abs((a.top - b.top).value) < 0.5f, "$what: tops ${a.top} and ${b.top}")
        assertTrue(abs((a.bottom - a.top - (b.bottom - b.top)).value) < 0.5f, "$what: heights ${a.bottom - a.top} and ${b.bottom - b.top}")
    }

    private fun assertCentredOnTheBox(field: DpRect, other: DpRect, what: String) {
        val box = field.top + FieldLabelSlot + FieldBoxHeight / 2
        val centre: Dp = (other.top + other.bottom) / 2
        assertTrue(abs((centre - box).value) < 1f, "$what: centre $centre, field box centre $box")
    }

    @Test
    fun addInstanceLinesUpTheDropdownAndTheNumber() = runDesktopComposeUiTest(1440, 920) {
        val studio = loadedStudio(FakeStudioApi())
        setContent { TestStudio(studio, UiState(Screen.Instances)) }
        onNodeWithTag("add-instance").performClick()
        waitFor("enroll-dialog")
        val ttl = bounds("enroll-ttl")
        val uses = bounds("enroll-uses")
        assertSameBox(ttl, uses, "valid for / uses")
        assertTrue(ttl.right <= uses.left, "side by side")
        assertTrue(ttl.bottom - ttl.top >= FieldLabelSlot + FieldBoxHeight, "the dropdown is a whole field: ${ttl.bottom - ttl.top}")
    }

    @Test
    fun theRecipeScheduleLinesUpWithItsDecay() = runDesktopComposeUiTest(1440, 920) {
        val studio = loadedStudio(FakeStudioApi())
        setContent { TestStudio(studio, UiState(Screen.Runs), settings = AppSettings(expert = true)) }
        onNodeWithTag("new-run").performClick()
        waitFor("recipe-schedule")
        onNodeWithTag("recipe-schedule").performScrollTo().performClick()
        onNodeWithTag("recipe-schedule-2").performClick()
        waitFor("recipe-decay")
        assertSameBox(bounds("recipe-schedule"), bounds("recipe-decay"), "schedule / decay")
    }

    @Test
    fun aPickerAndAButtonShareTheFieldLine() = runDesktopComposeUiTest(1440, 920) {
        val studio = loadedStudio(FakeStudioApi())
        setContent { TestStudio(studio, UiState(Screen.Runs), settings = AppSettings(expert = true)) }
        onNodeWithTag("new-run").performClick()
        waitFor("wizard-arch")
        assertCentredOnTheBox(bounds("wizard-arch"), bounds("wizard-saved"), "architecture picker / saved button")
    }

    @Test
    fun theGenerateRowLinesUp() = runDesktopComposeUiTest(1440, 920) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api)
        val ui = UiState(Screen.Panel).apply { openPlayground("r_lm", null) }
        setContent { TestStudio(studio, ui) }
        waitFor("generate-row")
        val temperature = bounds("generate-temperature")
        listOf("generate-top-k", "generate-max-tokens", "generate-seed").forEach { assertSameBox(temperature, bounds(it), "temperature / $it") }
        assertCentredOnTheBox(temperature, bounds("generate-go"), "generate button")
        // and it works
        onNodeWithTag("generate-prompt").performTextInput("Había una vez")
        onNodeWithTag("generate-go").performClick()
        waitFor("generate-stats")
        val op = api.bodies.filterIsInstance<InferRequest>().last().op as InferOp.Generate
        assertEquals("Había una vez", op.prompt)
    }

    @Test
    fun thePlaygroundPickersLineUp() = runDesktopComposeUiTest(1440, 920) {
        val studio = loadedStudio(FakeStudioApi())
        val ui = UiState(Screen.Panel).apply { openPlayground("r_lm", null) }
        setContent { TestStudio(studio, ui) }
        waitFor("play-checkpoint")
        assertSameBox(bounds("play-run"), bounds("play-checkpoint"), "run / checkpoint")
    }
}

/** The template catalog: search, family chips, the trainable switch, sort, pages and the detail. */
@OptIn(ExperimentalTestApi::class)
class TemplateCatalogTest {
    @BeforeTest
    fun spanish() = useLanguage("es")

    @Test
    fun searchFilterAndUseATemplate() = runDesktopComposeUiTest(1440, 920) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api)
        setContent { TestStudio(studio, UiState(Screen.Architectures)) }
        waitFor("block-0")
        onNodeWithTag("arch-template").performClick()
        waitFor("template-picker-item-word2vec")
        // every family by default, in catalog order
        assertTrue(exists("template-picker-item-ddpm-unet") || hasTextNode("9"), "the whole catalog")
        // the LLM family chip asks the control
        onNodeWithTag("template-picker-filter-family-llm").performClick()
        waitFor("template-picker-item-llama-tiny")
        assertTrue(!exists("template-picker-item-word2vec"))
        assertEquals(listOf("llm"), api.queries.last { it.first == "templates" }.second.filters["family"])
        // the detail pane shows what the template is, and "use" opens it under a new name
        onNodeWithTag("template-picker-item-llama-tiny").performClick()
        waitFor("template-detail")
        assertTrue(hasTextNode("grouped-query attention", substring = true))
        onNodeWithTag("template-name").performTextReplacement("mi llama")
        onNodeWithTag("template-use").performClick()
        waitUntil { !exists("template-picker") }
        waitFor("block-1.0.1")
        assertTrue(hasTextNode("mi llama"))
    }

    @Test
    fun onlyTrainableTemplatesInTheWizard() = runDesktopComposeUiTest(1440, 920) {
        val api = FakeStudioApi()
        val studio = loadedStudio(api)
        val ui = UiState(Screen.Runs)
        setContent { TestStudio(studio, ui) }
        onNodeWithTag("new-run").performClick()
        waitFor("goal-word2vec")
        onNodeWithTag("wizard-catalog").performClick()
        waitFor("template-picker-item-word2vec")
        assertEquals(listOf("true"), api.queries.last { it.first == "templates" }.second.filters["trainable"])
        assertTrue(!exists("template-picker-item-ddpm-unet"), "designs that cannot train are not offered")
        onNodeWithTag("template-picker-search").performTextInput("llama")
        waitFor("template-picker-item-llama-tiny")
        onNodeWithTag("template-picker-item-llama-tiny").performClick()
        waitFor("template-use")
        onNodeWithTag("template-use").performClick()
        waitUntil { !exists("template-picker") }
        onNodeWithTag("wizard-tab-Expert").performClick()
        waitFor("wizard-create")
        // the default text dataset fits a language model
        waitUntil { hasTextNode("tinystories") }
        onNodeWithTag("wizard-create").performClick()
        waitUntil { api.bodies.any { it is CreateRun } }
        assertEquals(ArchitectureRef.Template("llama-tiny"), api.bodies.filterIsInstance<CreateRun>().single().architecture)
    }
}
