package com.bitlakelab.cavstudio.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.KeyboardArrowLeft
import androidx.compose.material.icons.automirrored.outlined.KeyboardArrowRight
import androidx.compose.material.icons.outlined.CheckBox
import androidx.compose.material.icons.outlined.CheckBoxOutlineBlank
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.UnfoldMore
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.withFrameNanos
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.onPreviewKeyEvent
import androidx.compose.ui.input.key.type
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.data.PagedList
import com.bitlakelab.cavstudio.model.Page
import com.bitlakelab.cavstudio.resources.Res
import com.bitlakelab.cavstudio.resources.action_cancel
import com.bitlakelab.cavstudio.resources.picker_confirm
import com.bitlakelab.cavstudio.resources.picker_empty
import com.bitlakelab.cavstudio.resources.picker_keys
import com.bitlakelab.cavstudio.resources.picker_keep_looking
import com.bitlakelab.cavstudio.resources.picker_none
import com.bitlakelab.cavstudio.resources.picker_search
import com.bitlakelab.cavstudio.resources.picker_selected
import com.bitlakelab.cavstudio.resources.picker_sort
import com.bitlakelab.cavstudio.resources.page_next
import com.bitlakelab.cavstudio.resources.page_prev
import com.bitlakelab.cavstudio.ui.theme.Brand
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import org.jetbrains.compose.resources.stringResource

/**
 * The state of a picker: one page of results at a time ([PagedList] in page mode, server-side
 * search and filters), the highlighted row for the keyboard, and the rows chosen.
 */
class PickerState<T>(
    scope: CoroutineScope,
    initial: ListQuery,
    val key: (T) -> String,
    val multi: Boolean,
    selected: List<T> = emptyList(),
    debounceMs: Long = PagedList.SEARCH_DEBOUNCE_MS,
    loader: suspend (ListQuery) -> Page<T>,
) {
    val list = PagedList(scope, initial, key, maxLoaded = Int.MAX_VALUE, debounceMs = debounceMs, loader = loader)

    private val _highlight = MutableStateFlow(0)
    val highlight: StateFlow<Int> = _highlight.asStateFlow()

    private val _selected = MutableStateFlow<Map<String, T>>(LinkedHashMap(selected.associateBy(key)))
    /** Chosen rows by key, in the order chosen (they stay chosen across pages and searches). */
    val selected: StateFlow<Map<String, T>> = _selected.asStateFlow()

    fun start() = list.start()

    fun search(q: String) {
        _highlight.value = 0
        list.search(q)
    }

    fun setFilter(key: String, values: List<String>) {
        _highlight.value = 0
        list.setFilter(key, values)
    }

    fun setSort(sort: String?) {
        _highlight.value = 0
        list.setSort(sort)
    }

    fun nextPage() {
        _highlight.value = 0
        list.nextPage()
    }

    fun prevPage() {
        _highlight.value = 0
        list.prevPage()
    }

    /** Moves the highlight by [delta] rows, within the page. */
    fun move(delta: Int) {
        val n = list.items.size
        if (n == 0) return
        _highlight.value = (highlightIndex() + delta).coerceIn(0, n - 1)
    }

    /** The highlighted row, kept within the page shown (a page that loads late may be shorter). */
    fun highlightIndex(): Int = _highlight.value.coerceAtMost(list.items.size - 1).coerceAtLeast(0)

    fun highlightAt(index: Int) {
        _highlight.value = index.coerceIn(0, (list.items.size - 1).coerceAtLeast(0))
    }

    fun highlighted(): T? = list.items.getOrNull(highlightIndex())

    fun isSelected(item: T): Boolean = key(item) in _selected.value

    /** Multi: adds or removes [item]. Single: makes it the only choice. */
    fun toggle(item: T) {
        val k = key(item)
        val next = LinkedHashMap(_selected.value)
        if (multi) {
            if (k in next) next.remove(k) else next[k] = item
        } else {
            next.clear()
            next[k] = item
        }
        _selected.value = next
    }

    fun chosen(): List<T> = _selected.value.values.toList()
}

/**
 * The field of a choice from a list that can grow: it looks like every other field and opens a
 * [PickerDialog] on click.
 */
@Composable
fun PickerField(
    label: String,
    value: String?,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    tag: String? = null,
    supporting: String? = null,
    placeholder: String? = null,
) {
    ChoiceField(
        label = label,
        value = value ?: "",
        onClick = onClick,
        modifier = modifier,
        enabled = enabled,
        tag = tag,
        supporting = supporting,
        placeholder = placeholder ?: stringResource(Res.string.picker_none),
        icon = Icons.Outlined.UnfoldMore,
    )
}

/**
 * A modal to choose from a list of any size: a debounced search sent to the control, filter
 * chips, a sort, one page at a time ("1–50 of N", or "of many"), ↑/↓ to move, Enter to choose
 * (or to tick, with [multi]), Esc to close, and loading, error and empty states.
 *
 * With [detail], the highlighted row is described in a pane on the right; with [pickOnClick]
 * false a click only highlights and the pane (or Enter) chooses.
 */
@Composable
fun <T> PickerDialog(
    title: String,
    key: (T) -> String,
    load: suspend (ListQuery) -> Page<T>,
    onDismiss: () -> Unit,
    onPick: (List<T>) -> Unit,
    row: @Composable (item: T, highlighted: Boolean) -> Unit,
    tag: String = "picker",
    multi: Boolean = false,
    selected: List<T> = emptyList(),
    filters: List<ListFilter> = emptyList(),
    sorts: List<Pair<String?, String>> = emptyList(),
    initial: ListQuery = ListQuery(),
    searchPlaceholder: String? = null,
    width: Dp = 620.dp,
    height: Dp = 600.dp,
    pickOnClick: Boolean = true,
    subtitle: String? = null,
    extra: (@Composable (PickerState<T>) -> Unit)? = null,
    detail: (@Composable (state: PickerState<T>, item: T?) -> Unit)? = null,
) {
    val scope = rememberCoroutineScope()
    val state = remember { PickerState(scope, initial, key, multi, selected, loader = load) }
    LaunchedEffect(state) { state.start() }
    val page by state.list.state.collectAsState()
    val highlight by state.highlight.collectAsState()
    val chosen by state.selected.collectAsState()
    var q by remember { mutableStateOf(initial.q) }
    val focus = remember { FocusRequester() }
    // the search takes the keys from the start (the dialog's window is ready a few frames later)
    LaunchedEffect(Unit) {
        repeat(10) {
            withFrameNanos { }
            if (runCatching { focus.requestFocus() }.isSuccess) return@LaunchedEffect
        }
    }

    fun choose(item: T) {
        if (multi) {
            state.toggle(item)
        } else {
            onPick(listOf(item))
            onDismiss()
        }
    }

    Dialog(onDismissRequest = onDismiss, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Column(
            Modifier.width(width).height(height).clip(RoundedCornerShape(16.dp)).background(Brand.SurfaceHigh)
                .border(1.dp, Brand.BorderStrong, RoundedCornerShape(16.dp))
                .onPreviewKeyEvent { e ->
                    if (e.type != KeyEventType.KeyDown) return@onPreviewKeyEvent false
                    when (e.key) {
                        Key.DirectionDown -> { state.move(1); true }
                        Key.DirectionUp -> { state.move(-1); true }
                        Key.PageDown -> { state.nextPage(); true }
                        Key.PageUp -> { state.prevPage(); true }
                        Key.Enter, Key.NumPadEnter -> {
                            state.highlighted()?.let { choose(it) }
                            true
                        }
                        Key.Escape -> { onDismiss(); true }
                        else -> false
                    }
                }
                .testTag(tag),
        ) {
            // title
            Row(Modifier.fillMaxWidth().padding(start = 22.dp, end = 12.dp, top = 16.dp, bottom = 8.dp), verticalAlignment = Alignment.Top) {
                Column(Modifier.weight(1f).padding(top = 4.dp)) {
                    Text(title, style = MaterialTheme.typography.titleLarge, color = Brand.Text)
                    if (subtitle != null) Text(subtitle, style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
                }
                SmallIconButton(Icons.Outlined.Close, "close", onDismiss, Modifier.testTag("$tag-close"))
            }
            // search, sort, filters
            Column(Modifier.fillMaxWidth().padding(horizontal = 22.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    SearchBar(
                        q, { q = it; state.search(it) },
                        searchPlaceholder ?: stringResource(Res.string.picker_search),
                        Modifier.weight(1f), tag = "$tag-search", focus = focus,
                    )
                    if (sorts.isNotEmpty()) {
                        SortMenu(sorts, page.query.sort, { state.setSort(it) }, tag = "$tag-sort")
                    }
                }
                FilterChips(filters, page.query, { k, v -> state.setFilter(k, v) }, tagPrefix = "$tag-filter")
                extra?.invoke(state)
            }
            Spacer(Modifier.height(8.dp))
            // results (and the detail pane)
            Row(Modifier.weight(1f).fillMaxWidth().padding(horizontal = 14.dp)) {
                val listState = rememberLazyListState()
                LaunchedEffect(highlight) { if (page.items.isNotEmpty()) listState.animateScrollToItem(highlight.coerceAtMost(page.items.size - 1)) }
                Box(Modifier.weight(1f).fillMaxHeight()) {
                    if (page.items.isEmpty() && page.loaded && !page.loading && page.error == null && page.nextCursor != null) {
                        // the control read a stretch with no match and has more to read
                        Column(Modifier.fillMaxWidth().padding(20.dp).testTag("$tag-keep-looking"), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                            Text(stringResource(Res.string.picker_keep_looking), style = MaterialTheme.typography.bodyMedium, color = Brand.TextDim)
                            SecondaryButton(stringResource(Res.string.page_next), { state.nextPage() })
                        }
                    } else if (page.items.isEmpty()) {
                        ListStatus(page, { state.list.refresh() }) {
                            Text(stringResource(Res.string.picker_empty), Modifier.padding(20.dp).testTag("$tag-empty"), style = MaterialTheme.typography.bodyMedium, color = Brand.TextDim)
                        }
                    } else {
                        LazyColumn(state = listState, modifier = Modifier.fillMaxWidth().testTag("$tag-list")) {
                            itemsIndexed(page.items, key = { _, it -> key(it) }) { index, item ->
                                val on = index == highlight.coerceAtMost(page.items.size - 1)
                                val ticked = key(item) in chosen
                                Row(
                                    Modifier.fillMaxWidth().padding(vertical = 1.dp).clip(RoundedCornerShape(9.dp))
                                        .background(if (on) Brand.SurfaceHigher else Color.Transparent)
                                        .border(1.dp, if (on) Brand.Accent.copy(alpha = 0.5f) else Color.Transparent, RoundedCornerShape(9.dp))
                                        .clickable {
                                            state.highlightAt(index)
                                            if (pickOnClick || multi) choose(item)
                                        }
                                        .testTag("$tag-item-${key(item)}")
                                        .padding(horizontal = 10.dp, vertical = 8.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    if (multi) {
                                        Icon(
                                            if (ticked) Icons.Outlined.CheckBox else Icons.Outlined.CheckBoxOutlineBlank, null,
                                            Modifier.size(18.dp), tint = if (ticked) Brand.Accent else Brand.TextDim,
                                        )
                                        Spacer(Modifier.width(10.dp))
                                    }
                                    Box(Modifier.weight(1f)) { row(item, on) }
                                }
                            }
                        }
                    }
                    if (page.loading && page.items.isNotEmpty()) {
                        CircularProgressIndicator(Modifier.align(Alignment.TopEnd).padding(6.dp).size(16.dp), strokeWidth = 2.dp, color = Brand.Accent)
                    }
                }
                if (detail != null) {
                    Spacer(Modifier.width(12.dp))
                    Box(Modifier.weight(1.1f).fillMaxHeight()) { detail(state, state.highlighted()) }
                }
            }
            // pages and confirmation
            Row(
                Modifier.fillMaxWidth().padding(horizontal = 22.dp, vertical = 12.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                SmallIconButton(Icons.AutoMirrored.Outlined.KeyboardArrowLeft, stringResource(Res.string.page_prev), { state.prevPage() }, Modifier.testTag("$tag-prev"), enabled = page.hasPrev && !page.loading)
                Text(
                    if (page.items.isEmpty()) "" else rangeText(page.firstIndex, page.lastIndex, page.knownTotal),
                    Modifier.testTag("$tag-range"), style = MaterialTheme.typography.labelMedium, color = Brand.TextDim,
                )
                SmallIconButton(Icons.AutoMirrored.Outlined.KeyboardArrowRight, stringResource(Res.string.page_next), { state.nextPage() }, Modifier.testTag("$tag-next"), enabled = page.nextCursor != null && !page.loading)
                Spacer(Modifier.weight(1f))
                if (multi) {
                    Text(stringResource(Res.string.picker_selected, chosen.size), style = MaterialTheme.typography.labelMedium, color = Brand.TextDim)
                    SecondaryButton(stringResource(Res.string.action_cancel), onDismiss)
                    PrimaryButton(stringResource(Res.string.picker_confirm), { onPick(state.chosen()); onDismiss() }, Modifier.testTag("$tag-confirm"))
                } else {
                    Text(stringResource(Res.string.picker_keys), style = MaterialTheme.typography.labelSmall, color = Brand.TextFaint)
                }
            }
        }
    }
}

/** A compact sort menu for list toolbars. */
@Composable
fun SortMenu(options: List<Pair<String?, String>>, selected: String?, onSelect: (String?) -> Unit, modifier: Modifier = Modifier, tag: String? = null) {
    var open by remember { mutableStateOf(false) }
    Box(modifier) {
        Row(
            Modifier.height(40.dp).clip(RoundedCornerShape(9.dp)).background(Brand.Panel).border(1.dp, Brand.Border, RoundedCornerShape(9.dp))
                .clickable { open = true }.let { if (tag != null) it.testTag(tag) else it }.padding(horizontal = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(stringResource(Res.string.picker_sort) + " ", style = MaterialTheme.typography.labelSmall, color = Brand.TextFaint)
            Text(
                options.firstOrNull { it.first == selected }?.second ?: options.first().second,
                style = MaterialTheme.typography.labelLarge, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis,
            )
            Icon(Icons.Outlined.UnfoldMore, null, Modifier.size(15.dp), tint = Brand.TextDim)
        }
        androidx.compose.material3.DropdownMenu(open, { open = false }, Modifier.background(Brand.SurfaceHigh)) {
            options.forEachIndexed { i, (value, label) ->
                androidx.compose.material3.DropdownMenuItem(
                    text = { Text(label, style = MaterialTheme.typography.bodyMedium) },
                    onClick = { open = false; onSelect(value) },
                    modifier = if (tag != null) Modifier.testTag("$tag-$i") else Modifier,
                )
            }
        }
    }
}

/** The usual row of a picker: a title, a line of secondary facts, something on the right. */
@Composable
fun PickerRow(title: String, subtitle: String? = null, modifier: Modifier = Modifier, trailing: (@Composable () -> Unit)? = null) {
    Row(modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.bodyMedium, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
            if (!subtitle.isNullOrBlank()) Text(subtitle, style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
        if (trailing != null) {
            Spacer(Modifier.width(8.dp))
            trailing()
        }
    }
}
