package com.bitlakelab.cavstudio.app

import com.bitlakelab.cavstudio.api.StudioApi
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.model.API_MAJOR
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.flow.updateAndGet
import kotlinx.coroutines.launch

/** Where a control answers and the token it takes. */
data class Connection(
    val url: String,
    val token: String,
    /** True when this app started it. */
    val local: Boolean,
    val dataDir: String? = null,
    val binary: String? = null,
)

/** Starts a local control or reaches a remote one (desktop: [ControlLauncher]). */
interface ControlConnector {
    /** [log] gets progress lines for the start screen. */
    suspend fun connect(settings: AppSettings, log: (String) -> Unit): Connection

    /** Stops the local control this connector started, if any. */
    fun disconnect()
}

sealed interface ConnectionState {
    data class Starting(val mode: ControlMode, val log: List<String>) : ConnectionState
    data class Ready(val studio: Studio, val connection: Connection) : ConnectionState
    data class Failed(val mode: ControlMode, val message: String, val log: List<String>) : ConnectionState
}

/**
 * The app's link to its control: connects with the current settings, builds the [Studio] for it,
 * and connects again when a setting that names the control changes.
 */
class AppController(
    private val store: SettingsStore,
    private val connector: ControlConnector,
    private val apiFactory: (Connection) -> StudioApi,
    private val scope: CoroutineScope,
    private val clock: () -> Long,
) {
    private val _settings = MutableStateFlow(store.load())
    val settings: StateFlow<AppSettings> = _settings.asStateFlow()

    private val _state = MutableStateFlow<ConnectionState>(ConnectionState.Starting(_settings.value.mode, emptyList()))
    val state: StateFlow<ConnectionState> = _state.asStateFlow()

    private var job: Job? = null
    private var studioScope: Job? = null

    fun start() = connect()

    fun updateSettings(transform: (AppSettings) -> AppSettings) {
        val old = _settings.value
        val new = transform(old)
        if (new == old) return
        _settings.value = new
        store.save(new)
        if (new.controlDiffers(old)) connect()
    }

    fun connect() {
        job?.cancel()
        teardown()
        val settings = _settings.value
        // the launcher logs from its own thread: keep the lines in a flow, updated atomically
        val log = MutableStateFlow<List<String>>(emptyList())
        _state.value = ConnectionState.Starting(settings.mode, emptyList())
        job = scope.launch {
            try {
                val connection = connector.connect(settings) { line ->
                    val lines = log.updateAndGet { (it + line).takeLast(LOG_MAX) }
                    _state.update { s -> if (s is ConnectionState.Starting) s.copy(log = lines) else s }
                }
                val api = apiFactory(connection)
                val status = api.status()
                if (status.apiVersion.substringBefore('.') != API_MAJOR) {
                    throw IllegalStateException("API ${status.apiVersion} (this app speaks $API_MAJOR.x)")
                }
                val child = Job(scope.coroutineContext[Job])
                studioScope = child
                val studio = Studio(api, CoroutineScope(scope.coroutineContext + child), clock)
                studio.start()
                _state.value = ConnectionState.Ready(studio, connection)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _state.value = ConnectionState.Failed(settings.mode, e.message ?: e::class.simpleName.orEmpty(), log.value)
            }
        }
    }

    private fun teardown() {
        (state.value as? ConnectionState.Ready)?.let { ready ->
            ready.studio.stop()
            (ready.studio.api as? AutoCloseable)?.close()
        }
        studioScope?.cancel()
        studioScope = null
        connector.disconnect()
    }

    /** Stops everything this app started: call on exit. */
    fun shutdown() {
        job?.cancel()
        teardown()
    }

    private companion object {
        const val LOG_MAX = 300
    }
}
