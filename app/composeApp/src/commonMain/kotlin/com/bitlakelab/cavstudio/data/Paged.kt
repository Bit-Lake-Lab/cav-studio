package com.bitlakelab.cavstudio.data

import com.bitlakelab.cavstudio.api.ApiException
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.model.Page
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

/**
 * One list read page by page from the control, never whole. Two ways to move through it:
 *
 * - **append** ([loadMore]): screens with a lazy list add the next page at the end, up to
 *   [maxLoaded] rows; past that the list says so and asks for a narrower search, so memory stays
 *   bounded however large the collection is;
 * - **pages** ([nextPage] / [prevPage]): pickers show one page at a time, keeping only the cursors
 *   of the pages already visited.
 *
 * The control may answer a short page, even an empty one, that still has a `next_cursor` (a
 * filter checked on the rows as they are read): a load keeps following the cursor until it has a
 * full page, the list ends, or [MAX_HOPS] more requests were made. A cursor belongs to its query,
 * so any change of search, filter or sort starts again from the first page.
 *
 * The search text is debounced ([debounceMs]); filters and sort reload at once. Events patch the
 * rows already loaded ([patch], [remove]); a row that is not loaded is never inserted where it
 * may not belong (and a recency list does not jump under the reader): it is counted in
 * [State.newCount] for a "N new — refresh" banner ([offer]).
 */
class PagedList<T>(
    private val scope: CoroutineScope,
    initial: ListQuery = ListQuery(),
    val key: (T) -> String,
    private val maxLoaded: Int = MAX_LOADED,
    private val debounceMs: Long = SEARCH_DEBOUNCE_MS,
    private val loader: suspend (ListQuery) -> Page<T>,
) {
    data class State<T>(
        val query: ListQuery,
        val items: List<T> = emptyList(),
        val nextCursor: String? = null,
        val total: Long? = null,
        val loading: Boolean = false,
        val loadingMore: Boolean = false,
        val error: String? = null,
        /** A first answer arrived (empty or not). */
        val loaded: Boolean = false,
        /** Page mode: the page shown, from 0. */
        val page: Int = 0,
        /** Page mode: rows before the page shown (pages may be short). */
        val offset: Long = 0,
        /** Rows that appeared since the last load and are not shown. */
        val newCount: Int = 0,
        /** Append mode stopped at the bound: narrow the search to see the rest. */
        val capped: Boolean = false,
        /** The query the list opened with: the screen's own filters, not the reader's. */
        val base: ListQuery = query,
    ) {
        /** The reader searched or changed the filters (an empty answer is then "nothing matches"). */
        val narrowed: Boolean
            get() = query.q.isNotBlank() || query.filters.filterValues { it.isNotEmpty() } != base.filters.filterValues { it.isNotEmpty() }

        val hasMore: Boolean get() = nextCursor != null && !capped
        val hasPrev: Boolean get() = page > 0

        /** 1-based index of the first row shown, in page mode. */
        val firstIndex: Long get() = offset + 1
        val lastIndex: Long get() = firstIndex + items.size - 1

        /** [total], or the rows seen once the last page is reached (the control may not count them). */
        val knownTotal: Long? get() = total ?: if (loaded && nextCursor == null) offset + items.size else null
    }

    private val _state = MutableStateFlow(State<T>(initial))
    val state: StateFlow<State<T>> = _state.asStateFlow()

    private var job: Job? = null
    private var searchJob: Job? = null

    /** Cursor that opens each visited page (page mode); page 0 opens with none. */
    private val cursors = mutableListOf<String?>(null)

    /** Rows before each visited page (page mode). */
    private val offsets = mutableListOf(0L)

    val items: List<T> get() = _state.value.items

    /** The first load; later calls do nothing. */
    fun start() {
        if (!_state.value.loaded && job == null) reload()
    }

    fun search(q: String) {
        if (q == _state.value.query.q) return
        _state.update { it.copy(query = it.query.copy(q = q, cursor = null)) }
        searchJob?.cancel()
        searchJob = scope.launch {
            delay(debounceMs)
            reload()
        }
    }

    fun setFilter(key: String, values: List<String>) = setQuery { it.withFilter(key, values) }

    fun setSort(sort: String?) = setQuery { it.copy(sort = sort, cursor = null) }

    fun setQuery(transform: (ListQuery) -> ListQuery) {
        val next = transform(_state.value.query).copy(cursor = null)
        if (next == _state.value.query && _state.value.loaded) return
        searchJob?.cancel()
        _state.update { it.copy(query = next) }
        reload()
    }

    /** Reads the first page again with the current query (also clears the "new" count). */
    fun refresh() = reload()

    private fun reload() {
        cursors.clear()
        cursors += null
        offsets.clear()
        offsets += 0L
        load(cursor = null, page = 0, offset = 0, append = false)
    }

    /** Append mode: the next page at the end, while under the bound. */
    fun loadMore() {
        val s = _state.value
        if (s.nextCursor == null || s.loading || s.loadingMore || s.capped) return
        if (s.items.size >= maxLoaded) {
            _state.update { it.copy(capped = true) }
            return
        }
        load(cursor = s.nextCursor, page = s.page, offset = s.offset, append = true)
    }

    /** Page mode: the page after the one shown. */
    fun nextPage() {
        val s = _state.value
        val cursor = s.nextCursor ?: return
        if (s.loading) return
        val page = s.page + 1
        val offset = s.offset + s.items.size
        if (cursors.size <= page) cursors += cursor else cursors[page] = cursor
        if (offsets.size <= page) offsets += offset else offsets[page] = offset
        load(cursor = cursor, page = page, offset = offset, append = false)
    }

    /** Page mode: the page before the one shown. */
    fun prevPage() {
        val s = _state.value
        if (s.page == 0 || s.loading) return
        val page = s.page - 1
        load(cursor = cursors[page], page = page, offset = offsets[page], append = false)
    }

    private fun load(cursor: String?, page: Int, offset: Long, append: Boolean) {
        job?.cancel()
        _state.update { if (append) it.copy(loadingMore = true, error = null) else it.copy(loading = true, error = null) }
        job = scope.launch {
            val query = _state.value.query.copy(cursor = cursor)
            try {
                var answer = loader(query)
                // a short page with a cursor is not the end: follow it (a few times) to fill the page
                var hops = 0
                while (answer.items.size < query.limit && answer.nextCursor != null && hops < MAX_HOPS) {
                    val more = loader(query.copy(cursor = answer.nextCursor))
                    answer = Page(answer.items + more.items, more.nextCursor, answer.total ?: more.total)
                    hops++
                }
                _state.update { s ->
                    val rows = if (append) (s.items + answer.items).distinctBy(key) else answer.items
                    s.copy(
                        items = rows,
                        nextCursor = answer.nextCursor,
                        total = answer.total,
                        offset = offset,
                        loading = false,
                        loadingMore = false,
                        loaded = true,
                        page = page,
                        newCount = if (append) s.newCount else 0,
                        capped = append && answer.nextCursor != null && rows.size >= maxLoaded,
                        error = null,
                    )
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                val message = (e as? ApiException)?.let { "${it.message} (${it.code})" } ?: e.message ?: e::class.simpleName.orEmpty()
                _state.update { it.copy(loading = false, loadingMore = false, loaded = true, error = message) }
            }
        }
    }

    /** Replaces a loaded row with the same key; true when it was there. */
    fun patch(item: T): Boolean {
        val k = key(item)
        var found = false
        _state.update { s ->
            if (s.items.none { key(it) == k }) {
                s
            } else {
                found = true
                s.copy(items = s.items.map { if (key(it) == k) item else it })
            }
        }
        return found
    }

    /** Patches every loaded row [transform] changes (returns non-null for). */
    fun patchAll(transform: (T) -> T?) {
        _state.update { s -> s.copy(items = s.items.map { transform(it) ?: it }) }
    }

    fun remove(key: String) {
        _state.update { s ->
            val rows = s.items.filterNot { this.key(it) == key }
            if (rows.size == s.items.size) s else s.copy(items = rows, total = s.total?.let { (it - 1).coerceAtLeast(0) })
        }
    }

    /**
     * A row from an event: patched when loaded, else counted as new (the banner offers a refresh).
     * An empty list has nothing to jump under the reader, so it reads itself again instead.
     */
    fun offer(item: T) {
        if (patch(item)) return
        if (!_state.value.loaded) return
        if (showsNothing()) refreshSoon() else _state.update { it.copy(newCount = it.newCount + 1) }
    }

    /** Counts rows that appeared without having them (a creation seen only as an activity line). */
    fun noteNew(count: Int = 1) {
        if (showsNothing()) refreshSoon() else _state.update { it.copy(newCount = it.newCount + count) }
    }

    /**
     * Reads the first page again shortly; calls in the meantime share that one read, so a burst of
     * events costs at most one request per [REFRESH_SOON_MS].
     */
    fun refreshSoon() {
        if (soonJob?.isActive == true) return
        soonJob = scope.launch {
            delay(REFRESH_SOON_MS)
            reload()
        }
    }

    private var soonJob: Job? = null

    private fun showsNothing(): Boolean = _state.value.let { it.loaded && it.items.isEmpty() && it.page == 0 && it.error == null }

    companion object {
        const val MAX_LOADED = 1_000
        const val SEARCH_DEBOUNCE_MS = 250L

        /** Extra requests one load may make to fill a short page. */
        const val MAX_HOPS = 8

        /** How long [refreshSoon] gathers events before it reads. */
        const val REFRESH_SOON_MS = 1_000L
    }
}
