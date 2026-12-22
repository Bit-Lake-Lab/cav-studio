package com.bitlakelab.cavstudio.ui

import androidx.compose.ui.input.key.Key
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertTextEquals
import androidx.compose.ui.test.onChildren
import androidx.compose.ui.test.filterToOne
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performKeyInput
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.pressKey
import androidx.compose.ui.test.runDesktopComposeUiTest
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.model.Page
import com.bitlakelab.cavstudio.data.PagedList
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.testing.FakeStudioApi
import com.bitlakelab.cavstudio.testing.Samples
import com.bitlakelab.cavstudio.ui.components.ListFilter
import com.bitlakelab.cavstudio.ui.components.PickerDialog
import com.bitlakelab.cavstudio.ui.components.PickerRow
import com.bitlakelab.cavstudio.ui.components.PickerState
import com.bitlakelab.cavstudio.ui.theme.CavStudioTheme
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** The picker's model: the highlight the keys move, and the choices kept across pages. */
class PickerStateTest {
    private val many = Samples.manyNodes(130)

    @Test
    fun theHighlightMovesWithinThePageAndStartsOverOnASearch() = runTest {
        val api = FakeStudioApi(nodes = many)
        val state = PickerState<Node>(backgroundScope, ListQuery(sort = "name"), key = { it.id }, multi = false) { api.nodes(it) }
        state.start()
        runCurrent()
        assertEquals("worker-0000", state.highlighted()?.name)
        state.move(1)
        state.move(1)
        assertEquals("worker-0002", state.highlighted()?.name)
        state.move(-10)
        assertEquals(0, state.highlight.value, "never above the first row")
        state.move(500)
        assertEquals(49, state.highlight.value, "never below the last row of the page")
        state.nextPage()
        runCurrent()
        assertEquals(0, state.highlight.value)
        assertEquals("worker-0050", state.highlighted()?.name)
        state.move(3)
        state.search("worker-012")
        assertEquals(0, state.highlight.value)
        advanceTimeBy(PagedList.SEARCH_DEBOUNCE_MS + 1)
        runCurrent()
        assertEquals((120..129).map { "worker-%04d".format(it) }, state.list.items.map { it.name })

        // a click while the search is still pending, then a shorter page: the highlight stays on a row
        state.search("worker-0129")
        state.highlightAt(7)
        advanceTimeBy(PagedList.SEARCH_DEBOUNCE_MS + 1)
        runCurrent()
        assertEquals("worker-0129", state.highlighted()?.name)
        state.move(1)
        assertEquals(0, state.highlight.value)
    }

    @Test
    fun aSingleChoiceReplacesAndManyAreKeptAcrossPages() = runTest {
        val api = FakeStudioApi(nodes = many)
        val single = PickerState<Node>(backgroundScope, ListQuery(sort = "name"), key = { it.id }, multi = false) { api.nodes(it) }
        single.start()
        runCurrent()
        single.toggle(single.list.items[0])
        single.toggle(single.list.items[1])
        assertEquals(listOf("worker-0001"), single.chosen().map { it.name })

        val multi = PickerState<Node>(backgroundScope, ListQuery(sort = "name"), key = { it.id }, multi = true, selected = listOf(many[7])) { api.nodes(it) }
        multi.start()
        runCurrent()
        assertTrue(multi.isSelected(multi.list.items[7]), "chosen before opening")
        multi.toggle(multi.list.items[0])
        multi.nextPage()
        runCurrent()
        multi.toggle(multi.list.items[0])
        multi.toggle(multi.list.items[1])
        multi.toggle(multi.list.items[1])
        assertEquals(listOf("worker-0007", "worker-0000", "worker-0050"), multi.chosen().map { it.name })
    }

    @Test
    fun anEmptyPageHasNothingToHighlight() = runTest {
        val state = PickerState<Node>(backgroundScope, ListQuery(), key = { it.id }, multi = false) { Page(emptyList(), null, 0) }
        state.start()
        runCurrent()
        state.move(1)
        assertNull(state.highlighted())
    }
}

/** The picker modal on screen: pages, search, filters, keys, many choices, empty and error. */
@OptIn(ExperimentalTestApi::class)
class PickerUiTest {
    @BeforeTest
    fun spanish() = useLanguage("es")

    private val stateFilter = ListFilter("state", "Estado", listOf("online" to "En línea", "offline" to "Desconectada"))

    @Test
    fun pagesForwardAndBackWithTheRange() = runDesktopComposeUiTest(900, 760) {
        val api = FakeStudioApi(nodes = Samples.manyNodes(130))
        setContent {
            CavStudioTheme {
                PickerDialog<Node>("Instancias", { it.id }, { api.nodes(it) }, {}, {}, { n, _ -> PickerRow(n.name) }, initial = ListQuery(sort = "name"))
            }
        }
        waitFor("picker-item-n_0000")
        onNodeWithTag("picker-range").assertTextEquals("1–50 de 130")
        onNodeWithTag("picker-prev").assertIsNotEnabled()
        onNodeWithTag("picker-next").performClick()
        waitFor("picker-item-n_0050")
        onNodeWithTag("picker-range").assertTextEquals("51–100 de 130")
        onNodeWithTag("picker-next").performClick()
        waitFor("picker-item-n_0100")
        onNodeWithTag("picker-range").assertTextEquals("101–130 de 130")
        onNodeWithTag("picker-next").assertIsNotEnabled()
        onNodeWithTag("picker-prev").assertIsEnabled()
        onNodeWithTag("picker-prev").performClick()
        waitFor("picker-item-n_0050")
        assertEquals(listOf(null, "50", "100", "50"), api.queries.map { it.second.cursor })
    }

    @Test
    fun theKeysMoveChooseAndClose() = runDesktopComposeUiTest(900, 760) {
        val api = FakeStudioApi(nodes = Samples.manyNodes(130))
        var picked: List<Node> = emptyList()
        var dismissed = 0
        setContent {
            CavStudioTheme {
                PickerDialog<Node>("Instancias", { it.id }, { api.nodes(it) }, { dismissed++ }, { picked = it }, { n, _ -> PickerRow(n.name) }, initial = ListQuery(sort = "name"))
            }
        }
        waitFor("picker-item-n_0000")
        onNodeWithTag("picker-search").performKeyInput {
            pressKey(Key.DirectionDown)
            pressKey(Key.DirectionDown)
            pressKey(Key.DirectionDown)
            pressKey(Key.DirectionUp)
            pressKey(Key.Enter)
        }
        waitUntil { picked.isNotEmpty() }
        assertEquals(listOf("worker-0002"), picked.map { it.name })
        assertEquals(1, dismissed, "a single choice closes the picker")
        onNodeWithTag("picker-search").performKeyInput { pressKey(Key.Escape) }
        waitUntil { dismissed == 2 }
    }

    @Test
    fun theSearchIsDebouncedAndTheFiltersReachTheControl() = runDesktopComposeUiTest(900, 760) {
        val api = FakeStudioApi(nodes = Samples.manyNodes(130))
        setContent {
            CavStudioTheme {
                PickerDialog<Node>("Instancias", { it.id }, { api.nodes(it) }, {}, {}, { n, _ -> PickerRow(n.name) }, filters = listOf(stateFilter))
            }
        }
        waitFor("picker-item-n_0000")
        mainClock.autoAdvance = false
        onNodeWithTag("picker-search").performTextInput("worker")
        mainClock.advanceTimeBy(100)
        onNodeWithTag("picker-search").performTextInput("-00")
        mainClock.advanceTimeBy(100)
        onNodeWithTag("picker-search").performTextInput("7")
        assertEquals(1, api.queries.size, "still typing: nothing sent")
        mainClock.advanceTimeBy(PagedList.SEARCH_DEBOUNCE_MS + 50)
        mainClock.autoAdvance = true
        waitFor("picker-item-n_0070")
        assertEquals(listOf("", "worker-007"), api.queries.map { it.second.q })
        onNodeWithTag("picker-range").assertTextEquals("1–10 de 10")

        // a filter reloads at once, with the search kept
        onNodeWithTag("picker-filter-state-offline").performClick()
        waitUntil { api.queries.size == 3 }
        val last = api.queries.last().second
        assertEquals("worker-007", last.q)
        assertEquals(mapOf("state" to listOf("offline")), last.filters)
        waitFor("picker-item-n_0070")
        onNodeWithTag("picker-range").assertTextEquals("1–2 de 2")
    }

    @Test
    fun manyChoicesAreConfirmedTogether() = runDesktopComposeUiTest(900, 760) {
        val api = FakeStudioApi(nodes = Samples.manyNodes(130))
        var picked: List<Node> = emptyList()
        setContent {
            CavStudioTheme {
                PickerDialog<Node>("Instancias", { it.id }, { api.nodes(it) }, {}, { picked = it }, { n, _ -> PickerRow(n.name) }, multi = true, initial = ListQuery(sort = "name"))
            }
        }
        waitFor("picker-item-n_0001")
        onNodeWithTag("picker-item-n_0001").performClick()
        onNodeWithTag("picker-search").performKeyInput {
            pressKey(Key.DirectionDown)
            pressKey(Key.DirectionDown)
            pressKey(Key.Enter)
        }
        onNodeWithTag("picker-next").performClick()
        waitFor("picker-item-n_0050")
        onNodeWithTag("picker-item-n_0050").performClick()
        assertTrue(picked.isEmpty(), "nothing is chosen until confirmed")
        onNodeWithTag("picker-confirm").performClick()
        waitUntil { picked.isNotEmpty() }
        assertEquals(listOf("worker-0001", "worker-0003", "worker-0050"), picked.map { it.name })
    }

    @Test
    fun emptyAndFailedLoadsSaySo() = runDesktopComposeUiTest(900, 760) {
        var fail = true
        var calls = 0
        setContent {
            CavStudioTheme {
                PickerDialog<Node>("Instancias", { it.id }, { q ->
                    calls++
                    if (fail) throw IllegalStateException("control busy")
                    Page(if (q.q.isEmpty()) Samples.nodes.take(2) else emptyList(), null, null)
                }, {}, {}, { n, _ -> PickerRow(n.name) })
            }
        }
        waitFor("list-error")
        assertTrue(hasTextNode("control busy"))
        fail = false
        onNodeWithTag("list-error").onChildren().filterToOne(androidx.compose.ui.test.hasClickAction()).performClick()
        waitFor("picker-item-${Samples.nodes[0].id}")
        onNodeWithTag("picker-search").performTextInput("nada")
        waitFor("list-empty-search")
        assertEquals(3, calls)
    }
}
