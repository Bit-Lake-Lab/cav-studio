package com.bitlakelab.cavstudio.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.State
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.data.PagedList
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.domain.Fmt
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.Page
import com.bitlakelab.cavstudio.resources.Res
import com.bitlakelab.cavstudio.resources.action_retry
import com.bitlakelab.cavstudio.resources.list_capped
import com.bitlakelab.cavstudio.resources.list_count
import com.bitlakelab.cavstudio.resources.list_count_many
import com.bitlakelab.cavstudio.resources.list_empty_search
import com.bitlakelab.cavstudio.resources.list_load_more
import com.bitlakelab.cavstudio.resources.list_loading
import com.bitlakelab.cavstudio.resources.list_new
import com.bitlakelab.cavstudio.resources.list_new_one
import com.bitlakelab.cavstudio.resources.list_range
import com.bitlakelab.cavstudio.resources.list_range_many
import com.bitlakelab.cavstudio.ui.theme.Brand
import org.jetbrains.compose.resources.stringResource

/**
 * A [PagedList] owned by the composition: created once per [keys], first page read when it
 * enters, read again when the studio reconnects.
 */
@Composable
fun <T> rememberPagedList(
    vararg keys: Any?,
    studio: Studio? = null,
    initial: ListQuery = ListQuery(),
    maxLoaded: Int = PagedList.MAX_LOADED,
    key: (T) -> String,
    loader: suspend (ListQuery) -> Page<T>,
): PagedList<T> {
    val scope = rememberCoroutineScope()
    val list = remember(*keys) { PagedList(scope, initial, key, maxLoaded = maxLoaded, loader = loader) }
    LaunchedEffect(list) { list.start() }
    if (studio != null) {
        val reloads by studio.reloads.collectAsState()
        LaunchedEffect(list, reloads) { if (list.state.value.loaded) list.refresh() }
    }
    return list
}

/** Runs [onEvent] for every event the studio applies, while in the composition. */
@Composable
fun OnEvents(studio: Studio, vararg keys: Any?, onEvent: suspend (Event) -> Unit) {
    LaunchedEffect(studio, *keys) { studio.events.collect { onEvent(it) } }
}

@Composable
fun <T> PagedList<T>.collect(): State<PagedList.State<T>> = state.collectAsState()

/** A compact search box for list toolbars and pickers. */
@Composable
fun SearchBar(
    value: String,
    onChange: (String) -> Unit,
    placeholder: String,
    modifier: Modifier = Modifier,
    tag: String? = null,
    focus: FocusRequester? = null,
) {
    Row(
        modifier.height(40.dp).clip9().background(Brand.Panel).border(1.dp, Brand.Border, RoundedCornerShape(9.dp)).padding(horizontal = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(Icons.Outlined.Search, null, Modifier.size(17.dp), tint = Brand.TextDim)
        Spacer(Modifier.width(8.dp))
        Box(Modifier.weight(1f), contentAlignment = Alignment.CenterStart) {
            if (value.isEmpty()) Text(placeholder, style = MaterialTheme.typography.bodyMedium, color = Brand.TextFaint, maxLines = 1, overflow = TextOverflow.Ellipsis)
            BasicTextField(
                value, onChange,
                Modifier.fillMaxWidth().let { if (focus != null) it.focusRequester(focus) else it }.let { if (tag != null) it.testTag(tag) else it },
                singleLine = true,
                textStyle = MaterialTheme.typography.bodyMedium.copy(color = Brand.Text),
                cursorBrush = SolidColor(Brand.Accent),
            )
        }
        if (value.isNotEmpty()) {
            Icon(
                Icons.Outlined.Close, null,
                Modifier.size(16.dp).clip(CircleShape).clickable { onChange("") }.let { if (tag != null) it.testTag("$tag-clear") else it },
                tint = Brand.TextDim,
            )
        }
    }
}

private fun Modifier.clip9() = clipRounded(9)

private fun Modifier.clipRounded(radius: Int) = clip(RoundedCornerShape(radius.dp))

/** A filter chip: toggles one value of a filter. */
@Composable
fun FilterChip(label: String, selected: Boolean, onClick: () -> Unit, modifier: Modifier = Modifier, tag: String? = null, color: Color = Brand.Accent) {
    Text(
        label,
        modifier.clipRounded(14)
            .background(if (selected) color.copy(alpha = 0.16f) else Brand.Panel)
            .border(1.dp, if (selected) color.copy(alpha = 0.6f) else Brand.Border, RoundedCornerShape(14.dp))
            .clickable(onClick = onClick)
            .let { if (tag != null) it.testTag(tag) else it }
            .padding(horizontal = 11.dp, vertical = 5.dp),
        style = MaterialTheme.typography.labelMedium,
        color = if (selected) Brand.Text else Brand.TextDim,
        maxLines = 1,
    )
}

/** One filter of a list: a key of the API and the values it offers. */
data class ListFilter(
    val key: String,
    val label: String,
    val options: List<Pair<String, String>>,
    /** Several values at once (comma-separated), or one. */
    val multi: Boolean = true,
)

/** Filter chips for [filters], reading and writing the values in [query]. */
@Composable
fun FilterChips(
    filters: List<ListFilter>,
    query: ListQuery,
    onChange: (key: String, values: List<String>) -> Unit,
    modifier: Modifier = Modifier,
    tagPrefix: String = "filter",
) {
    if (filters.isEmpty()) return
    androidx.compose.foundation.layout.FlowRow(
        modifier,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        filters.forEach { filter ->
            if (filter.label.isNotEmpty()) {
                Text(filter.label, Modifier.padding(top = 5.dp, end = 2.dp), style = MaterialTheme.typography.labelSmall, color = Brand.TextFaint)
            }
            val current = query.filter(filter.key)
            filter.options.forEach { (value, label) ->
                val on = value in current
                FilterChip(label, on, {
                    val next = when {
                        on -> current - value
                        filter.multi -> current + value
                        else -> listOf(value)
                    }
                    onChange(filter.key, next)
                }, tag = "$tagPrefix-${filter.key}-$value")
            }
        }
    }
}

/** "1–50 of 1 234" (or "of many" when the control cannot count). */
@Composable
fun rangeText(first: Long, last: Long, total: Long?): String =
    if (last < first) {
        ""
    } else if (total != null) {
        stringResource(Res.string.list_range, Fmt.int(first), Fmt.int(last), Fmt.int(total))
    } else {
        stringResource(Res.string.list_range_many, Fmt.int(first), Fmt.int(last))
    }

/** The end of an appended list: how many are shown, and the next page. */
@Composable
fun <T> ListFooter(state: PagedList.State<T>, onMore: () -> Unit, modifier: Modifier = Modifier, tag: String = "list-more") {
    Column(modifier.fillMaxWidth().padding(vertical = 10.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        if (state.items.isNotEmpty()) {
            val shown = state.items.size.toLong()
            Text(
                state.knownTotal?.let { stringResource(Res.string.list_count, Fmt.int(shown), Fmt.int(it)) } ?: stringResource(Res.string.list_count_many, Fmt.int(shown)),
                style = MaterialTheme.typography.labelSmall, color = Brand.TextFaint,
            )
        }
        when {
            state.loadingMore -> {
                Spacer(Modifier.height(6.dp))
                CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp, color = Brand.Accent)
            }
            state.capped -> {
                Spacer(Modifier.height(6.dp))
                Text(stringResource(Res.string.list_capped, Fmt.int(state.items.size.toLong())), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
            }
            state.hasMore -> {
                Spacer(Modifier.height(6.dp))
                SecondaryButton(stringResource(Res.string.list_load_more), onMore, Modifier.testTag(tag))
            }
        }
    }
}

/** Asks for the next page when it is composed (the end of a lazy list came into view). */
@Composable
fun <T> LoadMoreTrigger(list: PagedList<T>) {
    val state by list.collect()
    LaunchedEffect(state.items.size, state.nextCursor) { if (state.hasMore && !state.loadingMore && !state.loading) list.loadMore() }
}

/** "N new — refresh": rows that appeared since the list was read, not inserted. */
@Composable
fun NewItemsBanner(count: Int, onRefresh: () -> Unit, modifier: Modifier = Modifier, tag: String = "new-banner") {
    if (count <= 0) return
    Row(
        modifier.clipRounded(9).background(Brand.Accent.copy(alpha = 0.12f)).border(1.dp, Brand.Accent.copy(alpha = 0.4f), RoundedCornerShape(9.dp))
            .clickable(onClick = onRefresh).testTag(tag).padding(horizontal = 12.dp, vertical = 7.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(Icons.Outlined.Refresh, null, Modifier.size(15.dp), tint = Brand.Accent)
        Spacer(Modifier.width(7.dp))
        Text(if (count == 1) stringResource(Res.string.list_new_one) else stringResource(Res.string.list_new, count), style = MaterialTheme.typography.labelMedium, color = Brand.Text)
    }
}

/**
 * What a list says when it has no rows to show: loading, an error with a retry, nothing found for
 * the reader's search or filters, or [empty] when what the screen lists is empty (a screen's own
 * filter, like the Panel's active runs, is not a search). Nothing when there are rows.
 */
@Composable
fun <T> ListStatus(state: PagedList.State<T>, onRetry: () -> Unit, modifier: Modifier = Modifier, empty: @Composable () -> Unit = {}) {
    when {
        state.items.isNotEmpty() -> state.error?.let { ErrorLine(it, onRetry, modifier) }
        state.loading || !state.loaded -> Row(modifier.fillMaxWidth().padding(20.dp), horizontalArrangement = Arrangement.Center, verticalAlignment = Alignment.CenterVertically) {
            CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp, color = Brand.Accent)
            Spacer(Modifier.width(10.dp))
            Text(stringResource(Res.string.list_loading), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
        }
        state.error != null -> ErrorLine(state.error, onRetry, modifier)
        state.narrowed -> Text(
            stringResource(Res.string.list_empty_search), modifier.fillMaxWidth().padding(20.dp).testTag("list-empty-search"),
            style = MaterialTheme.typography.bodyMedium, color = Brand.TextDim,
        )
        else -> empty()
    }
}

@Composable
private fun ErrorLine(message: String, onRetry: () -> Unit, modifier: Modifier) {
    Row(modifier.fillMaxWidth().padding(10.dp).testTag("list-error"), verticalAlignment = Alignment.CenterVertically) {
        Text(message, Modifier.weight(1f), style = MaterialTheme.typography.bodySmall, color = Brand.Bad)
        SecondaryButton(stringResource(Res.string.action_retry), onRetry)
    }
}
