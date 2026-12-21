package com.bitlakelab.cavstudio.data

import com.bitlakelab.cavstudio.api.StudioApi
import com.bitlakelab.cavstudio.model.Checkpoint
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
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

/**
 * Runs, and for each run its rounds, checkpoints and metric series. Rounds are kept for every
 * active run (the ETA needs them); checkpoints and metrics only for the runs on screen
 * ([watch] / [unwatch]), loaded from REST and then followed through events.
 */
class RunsRepository(private val api: StudioApi) {
    private val _runs = MutableStateFlow<List<Run>>(emptyList())
    /** Newest first. */
    val runs: StateFlow<List<Run>> = _runs.asStateFlow()

    private val _rounds = MutableStateFlow<Map<RunId, List<RoundRecord>>>(emptyMap())
    val rounds: StateFlow<Map<RunId, List<RoundRecord>>> = _rounds.asStateFlow()

    private val _checkpoints = MutableStateFlow<Map<RunId, List<Checkpoint>>>(emptyMap())
    val checkpoints: StateFlow<Map<RunId, List<Checkpoint>>> = _checkpoints.asStateFlow()

    private val _metrics = MutableStateFlow<Map<RunId, RunSeries>>(emptyMap())
    val metrics: StateFlow<Map<RunId, RunSeries>> = _metrics.asStateFlow()

    private val _liveStep = MutableStateFlow<Map<RunId, Long>>(emptyMap())
    /** The highest global training step reported per run: progress inside the current round. */
    val liveStep: StateFlow<Map<RunId, Long>> = _liveStep.asStateFlow()

    private val watched = MutableStateFlow<Set<RunId>>(emptySet())

    fun run(id: RunId): Run? = _runs.value.firstOrNull { it.id == id }

    suspend fun refresh() {
        val runs = api.runs()
        _runs.value = runs.sortedByDescending { it.createdAt }
        val wanted = runs.filter { it.state.active }.map { it.id }.toSet() + watched.value
        for (id in wanted) runCatching { loadRounds(id) }
        for (id in watched.value) runCatching { loadDetail(id) }
    }

    /** Loads what the run's page shows and keeps it current until [unwatch]. */
    suspend fun watch(id: RunId) {
        watched.update { it + id }
        runCatching { upsert(api.run(id)) }
        loadRounds(id)
        loadDetail(id)
    }

    fun unwatch(id: RunId) {
        watched.update { it - id }
        _metrics.update { it - id }
        _checkpoints.update { it - id }
    }

    private suspend fun loadRounds(id: RunId) {
        val rounds = api.rounds(id).sortedBy { it.round }
        _rounds.update { it + (id to rounds) }
    }

    private suspend fun loadDetail(id: RunId) {
        _checkpoints.update { it + (id to api.checkpoints(id).sortedBy { c -> c.round }) }
        // every metric of the run, page after page
        var since = 0L
        var series = RunSeries()
        var pages = 0
        while (pages++ < MAX_PAGES) {
            val page = api.metrics(id, since)
            series = series.add(page.points)
            if (page.points.isEmpty() || page.nextSeq <= since) break
            since = page.nextSeq
        }
        val upTo = series.maxSeq
        _metrics.update { all ->
            val live = all[id]
            all + (id to if (live == null) series else series.add(live.after(upTo, id)))
        }
        series.maxStep(MetricNames.TRAIN_LOSS)?.let { step -> _liveStep.update { it + (id to maxOf(step, it[id] ?: 0)) } }
    }

    /** Applies an event; returns the run as it was before, for the activity feed. */
    fun apply(event: Event): Run? = when (event) {
        is Event.RunUpdated -> {
            val before = run(event.run.id)
            upsert(event.run)
            before
        }
        is Event.RoundCompleted -> {
            _rounds.update { all ->
                val list = all[event.runId].orEmpty().filterNot { it.round == event.round.round } + event.round
                all + (event.runId to list.sortedBy { it.round })
            }
            run(event.runId)
        }
        is Event.Metrics -> {
            val byRun = event.points.groupBy { it.runId }
            val watchedNow = watched.value
            _metrics.update { all ->
                var next = all
                for ((runId, points) in byRun) {
                    if (runId !in watchedNow) continue
                    next = next + (runId to (next[runId] ?: RunSeries()).add(points))
                }
                next
            }
            _liveStep.update { steps ->
                var next = steps
                for ((runId, points) in byRun) {
                    val max = points.filter { it.name == MetricNames.TRAIN_LOSS }.maxOfOrNull { it.step } ?: continue
                    next = next + (runId to maxOf(max, next[runId] ?: 0))
                }
                next
            }
            null
        }
        else -> null
    }

    /** A round closed: its checkpoint (if any) is new. */
    suspend fun refreshCheckpoints(id: RunId) {
        if (id in watched.value) _checkpoints.update { it + (id to api.checkpoints(id).sortedBy { c -> c.round }) }
    }

    fun isWatched(id: RunId) = id in watched.value

    private fun upsert(run: Run) {
        _runs.update { list -> (list.filterNot { it.id == run.id } + run).sortedByDescending { it.createdAt } }
    }

    suspend fun create(request: CreateRun): Run = api.createRun(request).also(::upsert)
    suspend fun pause(id: RunId) = upsert(api.pauseRun(id))
    suspend fun resume(id: RunId) = upsert(api.resumeRun(id))
    suspend fun stop(id: RunId) = upsert(api.stopRun(id))

    suspend fun delete(id: RunId) {
        api.deleteRun(id)
        _runs.update { list -> list.filterNot { it.id == id } }
        _rounds.update { it - id }
        unwatch(id)
    }

    suspend fun addMembers(id: RunId, nodes: List<NodeId>) = upsert(api.changeMembers(id, MembershipChange(add = nodes)))
    suspend fun removeMembers(id: RunId, nodes: List<NodeId>) = upsert(api.changeMembers(id, MembershipChange(remove = nodes)))
    suspend fun promote(id: RunId, round: Int?) = upsert(api.promote(id, Promote(round)))
    suspend fun infer(id: RunId, request: InferRequest): InferResponse = api.infer(id, request)
    suspend fun export(id: RunId, round: Int?): ByteArray = api.export(id, round)

    private companion object {
        const val MAX_PAGES = 200
    }
}
