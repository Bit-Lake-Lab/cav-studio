package com.bitlakelab.cavstudio.data

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * The rows of one kind the app has seen lately, by id: what a screen needs to name a node in a
 * run's member list or show a run it links to, without reading the whole collection. Rows come
 * from the pages screens load, from events and, when missing, from `GET /…/{id}` ([ensure]).
 * At most [capacity] rows are kept; the least recently touched go first.
 */
class Directory<T>(
    private val capacity: Int,
    private val key: (T) -> String,
    private val fetch: suspend (String) -> T,
) {
    /** The rows in touch order, oldest first (the source of truth; [rows] publishes copies). */
    private val order = LinkedHashMap<String, T>()

    private val _rows = MutableStateFlow<Map<String, T>>(emptyMap())
    val rows: StateFlow<Map<String, T>> = _rows.asStateFlow()

    /** Ids asked for that the control does not know (deleted): not asked again. */
    private val missing = mutableSetOf<String>()

    operator fun get(id: String): T? = _rows.value[id]

    fun put(item: T) = putAll(listOf(item))

    fun putAll(items: Collection<T>) {
        if (items.isEmpty()) return
        synchronized(order) {
            for (item in items) {
                val k = key(item)
                order.remove(k)
                order[k] = item
                missing -= k
            }
            while (order.size > capacity) order.remove(order.keys.first())
            _rows.value = LinkedHashMap(order)
        }
    }

    fun remove(id: String) {
        synchronized(order) {
            if (order.remove(id) != null) _rows.value = LinkedHashMap(order)
        }
    }

    /** Fetches the [ids] not known yet (at most [max] per call), one by one. */
    suspend fun ensure(ids: Collection<String>, max: Int = 64) {
        val wanted = ids.filter { it !in _rows.value && it !in missing }.distinct().take(max)
        for (id in wanted) {
            runCatching { fetch(id) }
                .onSuccess { put(it) }
                .onFailure { e -> if (e is com.bitlakelab.cavstudio.api.ApiException && e.isNotFound) missing += id }
        }
    }

    /** Reads [id] again from the control. */
    suspend fun reload(id: String): T? = runCatching { fetch(id) }.getOrNull()?.also { put(it) }

    val size: Int get() = _rows.value.size
}
