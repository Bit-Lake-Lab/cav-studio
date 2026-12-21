package com.bitlakelab.cavstudio.data

import com.bitlakelab.cavstudio.api.StudioApi
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.NodeId
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.RunId
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.model.Status
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

/** One line of the Panel's activity feed. */
sealed interface Activity {
    val t: Long

    data class NodeJoined(override val t: Long, val nodeId: NodeId, val name: String) : Activity
    data class NodeStateChanged(override val t: Long, val nodeId: NodeId, val name: String, val state: NodeState) : Activity
    data class NodeRemoved(override val t: Long, val nodeId: NodeId, val name: String) : Activity
    data class RunStateChanged(override val t: Long, val runId: RunId, val name: String, val state: RunState) : Activity
    data class RoundDone(
        override val t: Long,
        val runId: RunId,
        val runName: String,
        /** 1-based, as people count. */
        val number: Int,
        val total: Int,
        val durationMs: Long,
        val members: Int,
        val holdoutLoss: Double?,
    ) : Activity
    data class CodeUsed(override val t: Long, val code: String, val nodeId: NodeId, val nodeName: String?) : Activity
}

/**
 * Everything the app knows about one control: the repositories, the live link and the activity
 * feed. [start] reads the snapshots and follows `/v1/events` until the scope ends.
 */
class Studio(
    val api: StudioApi,
    private val scope: CoroutineScope,
    private val clock: () -> Long,
) {
    val hub = EventHub(api)
    val fleet = FleetRepository(api)
    val runs = RunsRepository(api)
    val catalog = CatalogRepository(api)

    val link: StateFlow<LinkState> get() = hub.state

    private val _status = MutableStateFlow<Status?>(null)
    val status: StateFlow<Status?> = _status.asStateFlow()

    private val _activity = MutableStateFlow<List<Activity>>(emptyList())
    /** Newest first, at most [ACTIVITY_MAX]. */
    val activity: StateFlow<List<Activity>> = _activity.asStateFlow()

    private val _events = MutableSharedFlow<Event>(extraBufferCapacity = 256)
    /** Every event after it was applied, for screens that react to one (the enrollment dialog). */
    val events: SharedFlow<Event> = _events.asSharedFlow()

    private var job: Job? = null

    fun start(): Job = job ?: scope.launch {
        runCatching { refreshAll() }
        hub.run(onOpen = { refreshAll() }, onEvent = { apply(it) })
    }.also { job = it }

    fun stop() {
        job?.cancel()
        job = null
    }

    /** Re-reads every snapshot; a part that fails leaves the others current. */
    suspend fun refreshAll() {
        runCatching { _status.value = api.status() }
        runCatching { fleet.refresh() }
        runCatching { runs.refresh() }
        runCatching { catalog.refresh() }
    }

    suspend fun apply(event: Event) {
        when (event) {
            is Event.NodeUpdated -> {
                val before = fleet.apply(event)
                val node = event.node
                when {
                    before == null -> log(Activity.NodeJoined(clock(), node.id, node.name))
                    // online ⇄ busy flips every round: the feed keeps only the changes people act on
                    before.state != node.state && !(before.state.idleOrBusy && node.state.idleOrBusy) ->
                        log(Activity.NodeStateChanged(clock(), node.id, node.name, node.state))
                }
            }
            is Event.NodeRemoved -> {
                val before = fleet.apply(event)
                log(Activity.NodeRemoved(clock(), event.nodeId, before?.name ?: event.nodeId))
            }
            is Event.RunUpdated -> {
                val before = runs.apply(event)
                val run = event.run
                if (before == null || before.state != run.state) log(Activity.RunStateChanged(clock(), run.id, run.name, run.state))
            }
            is Event.RoundCompleted -> {
                val run = runs.apply(event)
                val r = event.round
                log(
                    Activity.RoundDone(
                        t = r.endedAt.takeIf { it > 0 } ?: clock(),
                        runId = event.runId,
                        runName = run?.name ?: event.runId,
                        number = r.round,
                        total = run?.recipe?.rounds ?: 0,
                        durationMs = r.endedAt - r.startedAt,
                        members = r.members.size,
                        holdoutLoss = r.eval?.holdoutLoss,
                    ),
                )
                if (runs.isWatched(event.runId)) runCatching { runs.refreshCheckpoints(event.runId) }
            }
            is Event.Metrics -> runs.apply(event)
            is Event.EnrollCodeUsed -> {
                fleet.codeUsed(event.code, event.nodeId)
                log(Activity.CodeUsed(clock(), event.code, event.nodeId, fleet.node(event.nodeId)?.name))
            }
        }
        if (event is Event.NodeUpdated || event is Event.NodeRemoved || event is Event.RunUpdated) refreshCounts()
        _events.emit(event)
    }

    private fun refreshCounts() {
        _status.update { s ->
            s?.copy(
                nodesOnline = fleet.nodes.value.count { it.state == NodeState.Online || it.state == NodeState.Busy || it.state == NodeState.Draining },
                runsActive = runs.runs.value.count { it.state == RunState.Running },
            )
        }
    }

    private fun log(entry: Activity) {
        _activity.update { (listOf(entry) + it).take(ACTIVITY_MAX) }
    }

    companion object {
        const val ACTIVITY_MAX = 200
    }
}

private val com.bitlakelab.cavstudio.model.NodeState.idleOrBusy: Boolean
    get() = this == com.bitlakelab.cavstudio.model.NodeState.Online || this == com.bitlakelab.cavstudio.model.NodeState.Busy
