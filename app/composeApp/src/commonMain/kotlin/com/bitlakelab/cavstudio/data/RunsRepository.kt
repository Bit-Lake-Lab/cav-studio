package com.bitlakelab.cavstudio.data

import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.api.StudioApi
import com.bitlakelab.cavstudio.model.CreateRun
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.InferRequest
import com.bitlakelab.cavstudio.model.InferResponse
import com.bitlakelab.cavstudio.model.MembershipChange
import com.bitlakelab.cavstudio.model.MetricNames
import com.bitlakelab.cavstudio.model.NodeId
import com.bitlakelab.cavstudio.model.Promote
import com.bitlakelab.cavstudio.model.RoundRecord
import com.bitlakelab.cavstudio.model.Run
import com.bitlakelab.cavstudio.model.RunId
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

/**
 * Runs. Lists are paged by the screens; this keeps the runs seen lately by id ([known]) and, for
 * the runs on screen ([watch] / [unwatch]), their latest rounds and their bounded chart data,
 * read from REST and then followed through events.
 */
class RunsRepository(
    private val api: StudioApi,
    private val scope: CoroutineScope? = null,
    private val publish: suspend (Event) -> Unit = {},
) {
    val known = Directory<Run>(capacity = RUNS_KEPT, key = { it.id }, fetch = { api.run(it) })

    private val _rounds = MutableStateFlow<Map<RunId, List<RoundRecord>>>(emptyMap())
    /** The latest rounds (at most [ROUNDS_KEPT], oldest first) of every run watched. */
    val rounds: StateFlow<Map<RunId, List<RoundRecord>>> = _rounds.asStateFlow()

    private val _charts = MutableStateFlow<Map<RunId, RunChartData>>(emptyMap())
    /** Bounded chart data of the runs watched with charts. */
    val charts: StateFlow<Map<RunId, RunChartData>> = _charts.asStateFlow()

    private val _liveStep = MutableStateFlow<Map<RunId, Long>>(emptyMap())
    /** The highest global training step reported per run: progress inside the current round. */
    val liveStep: StateFlow<Map<RunId, Long>> = _liveStep.asStateFlow()

    /** Watchers per run (screens and cards come and go independently). */
    private val watchers = mutableMapOf<RunId, Int>()
    private val refetch = mutableMapOf<RunId, Job>()

    fun run(id: RunId): Run? = known[id]

    fun seen(runs: List<Run>) = known.putAll(runs)

    /** Loads what a screen shows of the run and keeps it current until [unwatch]. */
    suspend fun watch(id: RunId, charts: Boolean = true, rounds: Int = ROUNDS_KEPT) {
        watchers[id] = (watchers[id] ?: 0) + 1
        runCatching { known.put(api.run(id)) }
        runCatching { loadRounds(id, rounds) }
        if (charts) loadCharts(id)
    }

    fun unwatch(id: RunId) {
        val left = (watchers[id] ?: 1) - 1
        if (left > 0) {
            watchers[id] = left
            return
        }
        watchers -= id
        _rounds.update { it - id }
        _charts.update { it - id }
        refetch.remove(id)?.cancel()
    }

    fun isWatched(id: RunId) = id in watchers

    /** The latest [limit] rounds, newest first from the control, kept oldest first. */
    suspend fun loadRounds(id: RunId, limit: Int = ROUNDS_KEPT) {
        val page = api.rounds(id, ListQuery(sort = "-round", limit = limit.coerceIn(1, ListQuery.MAX_LIMIT)))
        _rounds.update { it + (id to page.items.sortedBy { r -> r.round }) }
    }

    suspend fun loadCharts(id: RunId) {
        val data = _charts.value[id] ?: RunChartData(id, api, PER_NODE, RUN_WIDE).also { d -> _charts.update { it + (id to d) } }
        runCatching { data.load() }
        data.byNode(MetricNames.TRAIN_LOSS).values.mapNotNull { it.lastStep }.maxOrNull()?.let { step ->
            _liveStep.update { it + (id to maxOf(step, it[id] ?: 0)) }
        }
    }

    /** Applies an event; returns the run as it was before. */
    fun apply(event: Event): Run? = when (event) {
        is Event.RunUpdated -> {
            val before = known[event.run.id]
            known.put(event.run)
            before
        }
        is Event.RoundCompleted -> {
            if (event.runId in watchers) {
                _rounds.update { all ->
                    val list = (all[event.runId].orEmpty().filterNot { it.round == event.round.round } + event.round).sortedBy { it.round }
                    all + (event.runId to list.takeLast(ROUNDS_KEPT))
                }
            }
            known[event.runId]
        }
        is Event.Metrics -> {
            val byRun = event.points.groupBy { it.runId }
            for ((runId, points) in byRun) {
                val data = _charts.value[runId] ?: continue
                if (data.append(points)) scheduleRefetch(runId)
            }
            if (byRun.keys.any { it in _charts.value }) _charts.update { it.toMap() }
            _liveStep.update { steps ->
                var next = steps
                for ((runId, points) in byRun) {
                    val max = points.filter { it.name == MetricNames.TRAIN_LOSS }.maxOfOrNull { it.step } ?: continue
                    next = next + (runId to maxOf(max, next[runId] ?: 0))
                }
                // bounded: only runs still known or watched keep a live step
                if (next.size > RUNS_KEPT) next.filterKeys { it in watchers || known[it] != null } else next
            }
            null
        }
        else -> null
    }

    /** A line went past its bound: read the run's series again, coarser, once things settle. */
    private fun scheduleRefetch(id: RunId) {
        val scope = scope ?: return
        if (refetch[id]?.isActive == true) return
        refetch[id] = scope.launch {
            delay(REFETCH_DELAY_MS)
            _charts.value[id]?.let { runCatching { it.load() } }
        }
    }

    suspend fun create(request: CreateRun): Run = changed(api.createRun(request))
    suspend fun pause(id: RunId) = changed(api.pauseRun(id))
    suspend fun resume(id: RunId) = changed(api.resumeRun(id))
    suspend fun stop(id: RunId) = changed(api.stopRun(id))

    suspend fun delete(id: RunId) {
        api.deleteRun(id)
        known.remove(id)
        watchers -= id
        _rounds.update { it - id }
        _charts.update { it - id }
    }

    suspend fun addMembers(id: RunId, nodes: List<NodeId>) = changed(api.changeMembers(id, MembershipChange(add = nodes)))
    suspend fun removeMembers(id: RunId, nodes: List<NodeId>) = changed(api.changeMembers(id, MembershipChange(remove = nodes)))
    suspend fun promote(id: RunId, round: Int?) = changed(api.promote(id, Promote(round)))
    suspend fun infer(id: RunId, request: InferRequest): InferResponse = api.infer(id, request)
    suspend fun export(id: RunId, round: Int?): ByteArray = api.export(id, round)

    private suspend fun changed(run: Run): Run {
        val event = Event.RunUpdated(run)
        apply(event)
        publish(event)
        return run
    }

    companion object {
        const val RUNS_KEPT = 500
        /** Rounds kept per watched run: the timeline, the hints and the ETA need only the latest. */
        const val ROUNDS_KEPT = 200
        const val REFETCH_DELAY_MS = 2_000L

        val PER_NODE = listOf(
            MetricNames.TRAIN_LOSS, MetricNames.TRAIN_LR, MetricNames.TRAIN_EXAMPLES_PER_SEC,
            MetricNames.TRAIN_TOKENS_PER_SEC, MetricNames.SYS_CPU_PCT,
        )
        val RUN_WIDE = listOf(
            MetricNames.EVAL_HOLDOUT_LOSS, MetricNames.EVAL_NEIGHBOR_ACCURACY, MetricNames.EVAL_ACCURACY,
            MetricNames.EVAL_F1, MetricNames.EVAL_TOP_K,
            MetricNames.EVAL_PERPLEXITY, MetricNames.ROUND_TRAIN_LOSS, MetricNames.ROUND_OUTER_UPDATE_NORM,
        )
    }
}
