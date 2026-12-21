package com.bitlakelab.cavstudio.domain

import com.bitlakelab.cavstudio.model.Balance
import com.bitlakelab.cavstudio.model.MemberOutcome
import com.bitlakelab.cavstudio.model.NodeId
import com.bitlakelab.cavstudio.model.RoundRecord
import com.bitlakelab.cavstudio.model.Run
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.model.Task

/** How far a run is: rounds done, the share of the current round, and an estimate of what is left. */
data class Progress(
    val done: Int,
    val total: Int,
    /** 0..1 over the whole run, the current round's steps included. */
    val fraction: Double,
    val etaMs: Long?,
)

object Insights {
    /**
     * [run]'s progress. Inside the current round the share comes from the highest global step
     * reported ([liveStep]); the ETA is the mean duration of the last rounds (at most 5) times the
     * rounds left, minus the time the current round has already run.
     */
    fun progress(run: Run, rounds: List<RoundRecord>, liveStep: Long?, now: Long): Progress {
        val total = run.recipe.rounds.coerceAtLeast(1)
        val done = run.round.coerceIn(0, total)
        val inner = run.recipe.innerSteps.coerceAtLeast(1)
        val inRound = if (run.state == RunState.Running && liveStep != null && done < total) {
            ((liveStep - done.toLong() * inner).toDouble() / inner).coerceIn(0.0, 1.0)
        } else 0.0
        val fraction = if (run.state == RunState.Completed) 1.0 else ((done + inRound) / total).coerceIn(0.0, 1.0)
        val recent = rounds.sortedBy { it.round }.takeLast(5).map { it.endedAt - it.startedAt }.filter { it > 0 }
        val eta = if (run.state == RunState.Running && recent.isNotEmpty()) {
            val mean = recent.average()
            val sinceLast = rounds.maxByOrNull { it.round }?.let { now - it.endedAt } ?: 0L
            ((total - done) * mean - sinceLast.coerceAtLeast(0)).toLong().coerceAtLeast(0)
        } else null
        return Progress(done, total, fraction, eta)
    }

    /** Members of [round] whose part took more than 1.5× the median: the stragglers. */
    fun stragglers(round: RoundRecord): List<NodeId> {
        val durations = round.members.filter { it.outcome == MemberOutcome.Done }.map { it.durationMs }.sorted()
        if (durations.size < 2) return emptyList()
        val median = durations[durations.size / 2].toDouble()
        return round.members.filter { it.outcome == MemberOutcome.Done && it.durationMs > median * 1.5 }.map { it.nodeId }
    }

    /** Plain-language readings of a run's curves, most important first. */
    fun hints(run: Run, rounds: List<RoundRecord>): List<Hint> {
        val out = mutableListOf<Hint>()
        val sorted = rounds.sortedBy { it.round }
        val evals = sorted.mapNotNull { r -> r.eval?.let { r to it } }
        val trainLosses = sorted.mapNotNull { r -> r.trainLoss?.let { r.round to it } }

        if (run.state == RunState.Failed) out += Hint(HintKind.Failed, Severity.Bad, text = run.error)

        if (sorted.any { r -> r.trainLoss?.let { it.isNaN() || it.isInfinite() } == true }) {
            out += Hint(HintKind.Diverged, Severity.Bad)
        }

        if (evals.size < 3) {
            if (run.state == RunState.Running || run.state == RunState.Queued) out += Hint(HintKind.Warming, Severity.Info, count = evals.size)
        } else {
            val last = evals.takeLast(4)
            val holdout = last.map { it.second.holdoutLoss }
            val best = evals.minBy { it.second.holdoutLoss }
            val trainAtEvals = last.mapNotNull { it.first.trainLoss }
            val holdoutRising = holdout.zipWithNext().count { (a, b) -> b > a } >= 2 && holdout.last() > best.second.holdoutLoss * 1.02
            val trainFalling = trainAtEvals.size >= 2 && trainAtEvals.last() < trainAtEvals.first()
            val change = relChange(holdout.first(), holdout.last())
            when {
                holdoutRising && trainFalling -> out += Hint(HintKind.Overfitting, Severity.Warn, round = best.first.round)
                holdoutRising -> out += Hint(HintKind.Unstable, Severity.Warn)
                kotlin.math.abs(change) < 0.01 && run.round < run.recipe.rounds - 1 -> out += Hint(HintKind.Plateau, Severity.Warn, value = change)
                kotlin.math.abs(change) < 0.01 -> out += Hint(HintKind.Converged, Severity.Good)
                change < 0 -> out += Hint(HintKind.Improving, Severity.Good, value = -change, count = last.size)
            }
            if (run.state == RunState.Completed && run.round >= run.recipe.rounds && change < -0.02) {
                out += Hint(HintKind.MoreRounds, Severity.Info)
            }
        }

        // the scores the run reports, against chance
        val lastEval = evals.lastOrNull()?.second ?: run.lastEval
        lastEval?.neighborAccuracy?.let { acc ->
            out += Hint(if (acc >= 0.5) HintKind.NeighborsGood else HintKind.NeighborsWeak, if (acc >= 0.5) Severity.Good else Severity.Info, value = acc)
        }
        if (run.architecture.task == Task.Classifier) lastEval?.accuracy?.let { out += Hint(HintKind.Accuracy, Severity.Info, value = it) }

        // the fleet's side: failures and stragglers in the last round
        sorted.lastOrNull()?.let { r ->
            val failed = r.members.filter { it.outcome == MemberOutcome.Failed || it.outcome == MemberOutcome.Timeout }
            if (failed.isNotEmpty()) out += Hint(HintKind.MemberFailed, Severity.Warn, round = r.round, nodes = failed.map { it.nodeId })
            val slow = stragglers(r)
            if (slow.isNotEmpty()) {
                out += Hint(if (run.recipe.balance == Balance.Equal) HintKind.StragglerEqual else HintKind.StragglerBySpeed, Severity.Info, round = r.round, nodes = slow)
            }
        }
        if (trainLosses.isEmpty() && run.state == RunState.Running && run.members.isEmpty()) out += Hint(HintKind.NoMembers, Severity.Warn)
        return out
    }

    private fun relChange(from: Double, to: Double): Double = if (from == 0.0) 0.0 else (to - from) / kotlin.math.abs(from)
}

enum class Severity { Good, Info, Warn, Bad }

enum class HintKind {
    Warming, Improving, Plateau, Converged, Overfitting, Unstable, Diverged, MoreRounds,
    NeighborsGood, NeighborsWeak, Accuracy, MemberFailed, StragglerEqual, StragglerBySpeed, NoMembers, Failed,
}

/** One reading; the UI words it from [kind] and the values it carries. */
data class Hint(
    val kind: HintKind,
    val severity: Severity,
    val value: Double? = null,
    val round: Int? = null,
    val count: Int? = null,
    val nodes: List<NodeId> = emptyList(),
    val text: String? = null,
)
