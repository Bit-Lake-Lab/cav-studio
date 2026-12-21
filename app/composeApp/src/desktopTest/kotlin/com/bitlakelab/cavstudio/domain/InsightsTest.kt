package com.bitlakelab.cavstudio.domain

import com.bitlakelab.cavstudio.model.Balance
import com.bitlakelab.cavstudio.model.EvalReport
import com.bitlakelab.cavstudio.model.MemberOutcome
import com.bitlakelab.cavstudio.model.RoundMember
import com.bitlakelab.cavstudio.model.RoundRecord
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.testing.Samples
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class InsightsTest {
    private val run = Samples.running

    private fun round(r: Int, train: Double?, holdout: Double?, durations: List<Long> = listOf(10_000, 10_000), start: Long = r * 12_000L) =
        RoundRecord(
            r, start, start + durations.max(),
            durations.mapIndexed { i, d -> RoundMember("n_$i", MemberOutcome.Done, 100, 50, 64, train, d, 1, 640.0) },
            train, holdout?.let { EvalReport(r, it, null, null) }, 0.1, 0.01,
        )

    private fun kinds(train: List<Double>, holdout: List<Double>, state: RunState = RunState.Running, roundsDone: Int = train.size) =
        Insights.hints(run.copy(state = state, round = roundsDone, lastEval = null), train.indices.map { round(it, train[it], holdout[it]) }).map { it.kind }

    @Test
    fun overfittingOnlyWhenHeldOutRisesWhileTrainFalls() {
        val train = listOf(3.0, 2.6, 2.3, 2.1, 1.9, 1.7, 1.5)
        val holdout = listOf(3.1, 2.8, 2.6, 2.55, 2.6, 2.7, 2.8)
        assertTrue(HintKind.Overfitting in kinds(train, holdout))
        val hint = Insights.hints(run.copy(lastEval = null), train.indices.map { round(it, train[it], holdout[it]) }).first { it.kind == HintKind.Overfitting }
        assertEquals(3, hint.round, "the best held-out round")
        // both rising is instability, not overfitting
        val rising = listOf(3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6)
        val k = kinds(rising, holdout)
        assertFalse(HintKind.Overfitting in k)
        assertTrue(HintKind.Unstable in k)
    }

    @Test
    fun plateauSuggestsMoreAndConvergedAtTheEnd() {
        val train = List(8) { 2.0 - it * 0.001 }
        val holdout = List(8) { 2.1 - it * 0.0005 }
        assertTrue(HintKind.Plateau in kinds(train, holdout, roundsDone = 8))
        assertTrue(HintKind.Converged in kinds(train, holdout, state = RunState.Completed, roundsDone = 20))
    }

    @Test
    fun improvingAndMoreRoundsWhenFinishedStillImproving() {
        val train = List(6) { 3.0 - it * 0.3 }
        val holdout = List(6) { 3.1 - it * 0.3 }
        val running = Insights.hints(run.copy(round = 6, lastEval = null), train.indices.map { round(it, train[it], holdout[it]) })
        val improving = running.first { it.kind == HintKind.Improving }
        assertNotNull(improving.value)
        assertTrue(improving.value!! > 0.1)
        assertTrue(HintKind.MoreRounds in kinds(train, holdout, state = RunState.Completed, roundsDone = 20))
    }

    @Test
    fun warmingWithFewEvaluations() {
        assertEquals(listOf(HintKind.Warming), kinds(listOf(3.0, 2.8), listOf(3.1, 2.9)))
    }

    @Test
    fun divergedOnNan() {
        assertTrue(HintKind.Diverged in kinds(listOf(3.0, Double.NaN, 2.0), listOf(3.0, 3.0, 3.0)))
    }

    @Test
    fun stragglersAreSlowerThanOneAndAHalfMedians() {
        val r = round(0, 2.0, null, listOf(10_000, 11_000, 18_000))
        assertEquals(listOf("n_2"), Insights.stragglers(r))
        assertEquals(emptyList(), Insights.stragglers(round(0, 2.0, null, listOf(10_000, 14_000))))
        val equal = Insights.hints(run.copy(lastEval = null), listOf(r)).first { it.kind == HintKind.StragglerEqual }
        assertEquals(listOf("n_2"), equal.nodes)
        val bySpeed = Insights.hints(run.copy(lastEval = null, recipe = run.recipe.copy(balance = Balance.BySpeed)), listOf(r))
        assertTrue(bySpeed.any { it.kind == HintKind.StragglerBySpeed })
    }

    @Test
    fun failuresAndScores() {
        val hints = Insights.hints(Samples.running, Samples.rounds)
        assertTrue(hints.any { it.kind == HintKind.NeighborsGood })
        assertTrue(hints.any { it.kind == HintKind.StragglerEqual && it.nodes == listOf("n_dock2") }, "docker-b straggled in the last round")
        val failed = Insights.hints(Samples.failed, emptyList())
        assertEquals(HintKind.Failed, failed.first().kind)
        assertEquals(Samples.failed.error, failed.first().text)
        val timeout = Insights.hints(Samples.running, Samples.rounds.take(6))
        assertTrue(timeout.any { it.kind == HintKind.MemberFailed && it.nodes == listOf("n_dock1") })
    }

    @Test
    fun progressAndEta() {
        val rounds = (0 until 4).map { round(it, 2.0, null, listOf(10_000), start = it * 10_000L) }
        val run = Samples.running.copy(round = 4, recipe = Samples.running.recipe.copy(rounds = 10, innerSteps = 50))
        // 4 rounds of 10 s done, the last ended at 40 s, now 43 s, in round 5 at step 225 (half of it)
        val p = Insights.progress(run, rounds, liveStep = 225, now = 43_000)
        assertEquals(4, p.done)
        assertEquals(10, p.total)
        assertEquals(0.45, p.fraction, 1e-9)
        assertEquals(6 * 10_000L - 3_000, p.etaMs)
        assertNull(Insights.progress(run.copy(state = RunState.Paused), rounds, 225, 43_000).etaMs)
        assertEquals(1.0, Insights.progress(run.copy(state = RunState.Completed), rounds, null, 0).fraction)
    }
}

class FormatTest {
    @Test
    fun numbers() {
        assertEquals("1\u2009234\u2009567", Fmt.int(1_234_567))
        assertEquals("52.7 K", Fmt.compact(52_736.0))
        assertEquals("1.23 M", Fmt.compact(1_234_567.0))
        assertEquals("71.5 %", Fmt.pct(0.715, 1))
        assertEquals("2.5000", Fmt.fixed(2.5, 4))
        assertEquals("r0", Fmt.round(0))
        assertEquals("r12", Fmt.round(12))
    }

    @Test
    fun bytesAndDurations() {
        assertEquals("1 KB", Fmt.bytes(1024))
        assertEquals("32 GB", Fmt.bytes(32L shl 30))
        assertEquals("12 s", Fmt.duration(12_000))
        assertEquals("3 min 05 s", Fmt.duration(185_000))
        assertEquals("9:59", Fmt.clock(599_000))
        assertEquals("1.5e-5", Fmt.num(0.000015))
    }

    @Test
    fun ticksAreNice() {
        assertEquals(listOf(0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0), niceTicks(0.1, 2.9, 6))
        val t = niceTicks(1_300.0, 9_800.0, 5)
        assertTrue(t.first() <= 1_300.0 && t.last() >= 9_800.0)
        assertTrue(t.zipWithNext().map { it.second - it.first }.distinct().size == 1)
    }

    @Test
    fun downsampleKeepsEnds() {
        val xs = (0 until 1000).map { it.toDouble() }
        val d = downsample(xs, 100) { it }
        assertTrue(d.size <= 102)
        assertEquals(0.0, d.first())
        assertEquals(999.0, d.last())
    }
}
