package com.bitlakelab.cavstudio.data

import com.bitlakelab.cavstudio.api.StudioApi
import com.bitlakelab.cavstudio.model.Event
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlin.math.min

enum class LinkState { Connecting, Live, Reconnecting }

/**
 * Keeps one live `/v1/events` stream: reconnects with a growing pause (1, 2, 4, 8, 10 s…) when it
 * ends or breaks. [run] calls `onOpen` on every (re)connection — the moment to re-read the REST
 * snapshots, since events sent while disconnected are lost — and `onEvent` for each event, in order.
 */
class EventHub(
    private val api: StudioApi,
    private val retryDelayMs: (attempt: Int) -> Long = { attempt -> min(10_000L, 1_000L shl min(attempt, 4)) },
) {
    private val _state = MutableStateFlow(LinkState.Connecting)
    val state: StateFlow<LinkState> = _state.asStateFlow()

    private val _lastError = MutableStateFlow<String?>(null)
    val lastError: StateFlow<String?> = _lastError.asStateFlow()

    suspend fun run(onOpen: suspend () -> Unit, onEvent: suspend (Event) -> Unit) {
        var attempt = 0
        while (currentCoroutineContext().isActive) {
            try {
                api.events(onOpen = {
                    attempt = 0
                    _state.value = LinkState.Live
                    _lastError.value = null
                    onOpen()
                }).collect { onEvent(it) }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _lastError.value = e.message ?: e::class.simpleName
            }
            _state.value = LinkState.Reconnecting
            delay(retryDelayMs(attempt++))
        }
    }
}
