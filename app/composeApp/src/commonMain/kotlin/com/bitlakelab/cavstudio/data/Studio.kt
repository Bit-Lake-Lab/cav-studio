package com.bitlakelab.cavstudio.data

import com.bitlakelab.cavstudio.api.StudioApi
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.Status
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

/**
 * Everything the app knows about one control: the repositories, the live link and the status.
 * No list is held whole: screens page their lists and follow [events] to patch the rows they
 * show; after a reconnect [reloads] ticks so they read their first page again.
 */
class Studio(
    val api: StudioApi,
    private val scope: CoroutineScope,
    private val clock: () -> Long,
) {
    val hub = EventHub(api)
    val fleet = FleetRepository(api) { emit(it) }
    val runs = RunsRepository(api, scope) { emit(it) }
    val catalog = CatalogRepository(api)

    val link: StateFlow<LinkState> get() = hub.state

    private val _status = MutableStateFlow<Status?>(null)
    val status: StateFlow<Status?> = _status.asStateFlow()

    private val _events = MutableSharedFlow<Event>(extraBufferCapacity = 512)
    /** Every event after it was applied, and the results of the app's own actions. */
    val events: SharedFlow<Event> = _events.asSharedFlow()

    private val _reloads = MutableStateFlow(0)
    /** Ticks on every (re)connection: what screens loaded may be stale. */
    val reloads: StateFlow<Int> = _reloads.asStateFlow()

    private var job: Job? = null
    private var statusJob: Job? = null

    fun now(): Long = clock()

    fun start(): Job = job ?: scope.launch {
        runCatching { refreshAll() }
        hub.run(onOpen = { refreshAll() }, onEvent = { apply(it) })
    }.also { job = it }

    fun stop() {
        job?.cancel()
        job = null
    }

    /** Reads the status again and tells the screens to reload what they show. */
    suspend fun refreshAll() {
        runCatching { _status.value = api.status() }
        _reloads.value += 1
    }

    suspend fun apply(event: Event) {
        when (event) {
            is Event.NodeUpdated, is Event.NodeRemoved -> {
                fleet.apply(event)
                statusSoon()
            }
            is Event.RunUpdated -> {
                runs.apply(event)
                statusSoon()
            }
            is Event.RoundCompleted, is Event.Metrics -> runs.apply(event)
            is Event.EnrollCodeUsed, is Event.Activity -> Unit
        }
        _events.emit(event)
    }

    private suspend fun emit(event: Event) {
        _events.emit(event)
    }

    /** The counters of the status changed: read them again, at most twice a second. */
    private fun statusSoon() {
        if (statusJob?.isActive == true) return
        statusJob = scope.launch {
            delay(STATUS_THROTTLE_MS)
            runCatching { _status.value = api.status() }
        }
    }

    companion object {
        const val STATUS_THROTTLE_MS = 500L
    }
}
