package com.bitlakelab.cavstudio.data

import com.bitlakelab.cavstudio.api.ApiException
import com.bitlakelab.cavstudio.api.StudioApi
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.MetricNames
import com.bitlakelab.cavstudio.model.MetricPoint
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.testing.FakeStudioApi
import com.bitlakelab.cavstudio.testing.Samples
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

@OptIn(ExperimentalCoroutinesApi::class)
class StudioStateTest {
    @Test
    fun refreshAllLoadsEverySnapshot() = runTest {
        val api = FakeStudioApi()
        val studio = Studio(api, backgroundScope) { Samples.NOW }
        studio.refreshAll()
        assertEquals(Samples.nodes.map { it.name }.sorted(), studio.fleet.nodes.value.map { it.name })
        assertEquals(Samples.runs.size, studio.runs.runs.value.size)
        assertEquals(Samples.datasets.toSet(), studio.catalog.datasets.value.toSet())
        assertEquals(Samples.templates, studio.catalog.templates.value)
        assertEquals(Samples.status, studio.status.value)
        // the active runs' rounds come with the snapshot
        assertEquals(12, studio.runs.rounds.value["r_embed"]?.size)
        // and the system history of the nodes
        assertTrue(studio.fleet.system.value["n_mbp"].orEmpty().isNotEmpty())
    }

    @Test
    fun aFailingPartLeavesTheOthers() = runTest {
        val api = object : StudioApi by FakeStudioApi() {
            override suspend fun datasets() = throw ApiException(500, "boom", "boom")
        }
        val studio = Studio(api, backgroundScope) { 0 }
        studio.refreshAll()
        assertTrue(studio.runs.runs.value.isNotEmpty())
        assertTrue(studio.catalog.datasets.value.isEmpty())
    }

    @Test
    fun eventsUpdateStateAndActivity() = runTest {
        val api = FakeStudioApi()
        val studio = Studio(api, backgroundScope) { Samples.NOW }
        studio.refreshAll()
        val gpu = Samples.nodes.first { it.id == "n_gpu" }

        studio.apply(Event.NodeUpdated(gpu.copy(state = NodeState.Draining)))
        assertEquals(NodeState.Draining, studio.fleet.node("n_gpu")?.state)
        assertIs<Activity.NodeStateChanged>(studio.activity.value.first())

        val fresh = gpu.copy(id = "n_new", name = "new-box")
        studio.apply(Event.NodeUpdated(fresh))
        assertEquals(Activity.NodeJoined(Samples.NOW, "n_new", "new-box"), studio.activity.value.first())
        assertEquals(5, studio.status.value?.nodesOnline, "online + busy + draining count as online")

        studio.apply(Event.NodeRemoved("n_new"))
        assertNull(studio.fleet.node("n_new"))
        assertEquals("new-box", (studio.activity.value.first() as Activity.NodeRemoved).name)

        val run = Samples.running.copy(state = RunState.Paused)
        studio.apply(Event.RunUpdated(run))
        assertEquals(RunState.Paused, studio.runs.run("r_embed")?.state)
        assertEquals(0, studio.status.value?.runsActive)

        // the same state again is not news
        val size = studio.activity.value.size
        studio.apply(Event.RunUpdated(run.copy(round = 13)))
        assertEquals(size, studio.activity.value.size)
        // nor a node going from idle to a round and back
        val mbp = Samples.nodes.first { it.id == "n_mbp" }
        studio.apply(Event.NodeUpdated(mbp.copy(state = NodeState.Online)))
        studio.apply(Event.NodeUpdated(mbp.copy(state = NodeState.Busy)))
        assertEquals(size, studio.activity.value.size)
        studio.apply(Event.NodeUpdated(mbp.copy(state = NodeState.Offline)))
        assertEquals(size + 1, studio.activity.value.size)
    }

    @Test
    fun roundCompletedAppendsTheRoundAndLogsIt() = runTest {
        val api = FakeStudioApi()
        val studio = Studio(api, backgroundScope) { Samples.NOW }
        studio.refreshAll()
        val next = Samples.rounds.last().let { it.copy(round = 13, startedAt = it.endedAt, endedAt = it.endedAt + 12_000) }
        studio.apply(Event.RoundCompleted("r_embed", next))
        assertEquals(13, studio.runs.rounds.value["r_embed"]?.size)
        val done = studio.activity.value.first() as Activity.RoundDone
        assertEquals(13, done.number)
        assertEquals(20, done.total)
        assertEquals(12_000, done.durationMs)
        // the same round twice replaces, not duplicates
        studio.apply(Event.RoundCompleted("r_embed", next))
        assertEquals(13, studio.runs.rounds.value["r_embed"]?.size)
    }

    @Test
    fun enrollCodeUsedMarksTheCode() = runTest {
        val api = FakeStudioApi()
        val studio = Studio(api, backgroundScope) { Samples.NOW }
        studio.refreshAll()
        studio.fleet.createCode(com.bitlakelab.cavstudio.model.CreateEnrollCode(maxUses = 2))
        studio.apply(Event.EnrollCodeUsed("BCDF-****", "n_gpu"))
        val code = studio.fleet.enrollCodes.value.single()
        assertEquals(1, code.uses)
        assertEquals(listOf("n_gpu"), code.usedBy)
        assertEquals("lab-rtx3060", (studio.activity.value.first() as Activity.CodeUsed).nodeName)
    }

    @Test
    fun watchingARunLoadsAllMetricPagesAndMergesLivePoints() = runTest {
        val api = FakeStudioApi()
        val studio = Studio(api, backgroundScope) { Samples.NOW }
        studio.refreshAll()
        studio.runs.watch("r_embed")
        val series = assertNotNull(studio.runs.metrics.value["r_embed"])
        val expected = Samples.metrics.count { it.name == MetricNames.TRAIN_LOSS && it.nodeId == "n_mbp" }
        assertEquals(expected, series.byNode(MetricNames.TRAIN_LOSS)["n_mbp"]?.size)
        assertTrue(api.calls.count { it.startsWith("GET runs/r_embed/metrics") } > 1, "several pages")
        assertEquals(Samples.checkpoints, studio.runs.checkpoints.value["r_embed"])

        // a live point: newer seq is added, an old one is a duplicate
        val last = Samples.metrics.last()
        val live = MetricPoint(last.seq + 1, "r_embed", "n_mbp", 12, 612, MetricNames.TRAIN_LOSS, 1.4, Samples.NOW)
        studio.apply(Event.Metrics(listOf(live, Samples.metrics.first())))
        assertEquals(expected + 1, studio.runs.metrics.value["r_embed"]?.byNode(MetricNames.TRAIN_LOSS)?.get("n_mbp")?.size)
        assertEquals(612, studio.runs.liveStep.value["r_embed"])

        studio.runs.unwatch("r_embed")
        assertNull(studio.runs.metrics.value["r_embed"])
    }

    @Test
    fun metricsOfUnwatchedRunsOnlyMoveTheLiveStep() = runTest {
        val studio = Studio(FakeStudioApi(), backgroundScope) { Samples.NOW }
        studio.refreshAll()
        studio.apply(Event.Metrics(listOf(MetricPoint(9_999, "r_embed", "n_mbp", 12, 640, MetricNames.TRAIN_LOSS, 1.3, Samples.NOW))))
        assertNull(studio.runs.metrics.value["r_embed"])
        assertEquals(640, studio.runs.liveStep.value["r_embed"])
    }

    @Test
    fun repositoryActionsCallTheApiAndUpdateState() = runTest {
        val api = FakeStudioApi()
        val studio = Studio(api, backgroundScope) { Samples.NOW }
        studio.refreshAll()
        studio.fleet.setDrain("n_gpu", true)
        assertEquals(NodeState.Draining, studio.fleet.node("n_gpu")?.state)
        studio.fleet.rename("n_gpu", "rtx")
        assertEquals("rtx", studio.fleet.node("n_gpu")?.name)
        studio.fleet.revoke("n_gpu")
        assertEquals(NodeState.Revoked, studio.fleet.node("n_gpu")?.state)

        studio.runs.addMembers("r_embed", listOf("n_old"))
        assertTrue(studio.runs.run("r_embed")!!.members.any { it.nodeId == "n_old" })
        studio.runs.pause("r_embed")
        assertEquals(RunState.Paused, studio.runs.run("r_embed")?.state)
        studio.runs.promote("r_embed", 11)
        assertEquals(11, studio.runs.run("r_embed")?.champion)
        studio.runs.delete("r_cls")
        assertNull(studio.runs.run("r_cls"))

        val v = studio.catalog.createVersion("d_toy", "v_toy1", listOf(com.bitlakelab.cavstudio.model.DatasetOp.Lowercase), "low")
        assertTrue(studio.catalog.datasets.value.first { it.id == "d_toy" }.versions.any { it.id == v.id })
        assertEquals("d_toy" to v.id, studio.catalog.version(v.id)?.let { it.first.id to it.second.id })
        assertEquals(
            listOf("PATCH nodes/n_gpu", "PATCH nodes/n_gpu", "DELETE nodes/n_gpu", "PUT runs/r_embed/members", "POST runs/r_embed/pause", "POST runs/r_embed/promote", "DELETE runs/r_cls"),
            api.calls.filter { it.startsWith("PATCH") || it.startsWith("DELETE") || it.startsWith("PUT") || (it.startsWith("POST runs/")) },
        )
    }

    @Test
    fun startFollowsEventsAndRefreshesOnOpen() = runTest {
        val api = FakeStudioApi()
        val studio = Studio(api, backgroundScope) { Samples.NOW }
        studio.start()
        runCurrent()
        assertEquals(LinkState.Live, studio.link.value)
        assertEquals(1, api.opened)
        api.emit(Event.NodeRemoved("n_old"))
        runCurrent()
        assertNull(studio.fleet.node("n_old"))
        studio.stop()
    }
}

@OptIn(ExperimentalCoroutinesApi::class)
class EventHubTest {
    @Test
    fun reconnectsWithBackoffAndResetsWhenOpen() = runTest {
        var attempts = 0
        val api = object : StudioApi by FakeStudioApi() {
            override fun events(onOpen: suspend () -> Unit): Flow<Event> = flow {
                attempts++
                if (attempts < 3) throw ApiException(502, "http_502", "down")
                onOpen()
                emit(Event.NodeRemoved("n_x"))
                throw ApiException(0, "io", "link lost")
            }
        }
        val delays = mutableListOf<Int>()
        val hub = EventHub(api) { attempt -> delays += attempt; 1_000L }
        val got = mutableListOf<Event>()
        var opens = 0
        val job = launch { hub.run(onOpen = { opens++ }, onEvent = { got += it }) }
        runCurrent()
        assertEquals(LinkState.Reconnecting, hub.state.value)
        assertEquals("down", hub.lastError.value)
        advanceTimeBy(2_500)
        runCurrent()
        assertEquals(3, attempts)
        assertEquals(1, opens)
        assertEquals(listOf<Event>(Event.NodeRemoved("n_x")), got)
        assertEquals(listOf(0, 1, 0), delays, "the attempt counter restarts after a successful open")
        job.cancelAndJoin()
    }

    @Test
    fun defaultBackoffCapsAtTenSeconds() = runTest {
        val api = object : StudioApi by FakeStudioApi() {
            override fun events(onOpen: suspend () -> Unit): Flow<Event> = flow { throw ApiException(0, "io", "x") }
        }
        var tries = 0
        val counting = object : StudioApi by api {
            override fun events(onOpen: suspend () -> Unit): Flow<Event> { tries++; return api.events(onOpen) }
        }
        val job = launch { EventHub(counting).run({}, {}) }
        // 1 + 2 + 4 + 8 + 10 + 10 s
        advanceTimeBy(35_000)
        runCurrent()
        assertEquals(7, tries)
        job.cancelAndJoin()
        advanceUntilIdle()
    }
}

class RunSeriesTest {
    private fun p(seq: Long, node: String?, step: Long, v: Double, name: String = MetricNames.TRAIN_LOSS) =
        MetricPoint(seq, "r", node, (step / 50).toInt(), step, name, v, seq)

    @Test
    fun dropsDuplicatesPerSeries() {
        val s = RunSeries().add(listOf(p(1, "a", 5, 3.0), p(2, "b", 5, 3.1), p(3, "a", 10, 2.9)))
        val again = s.add(listOf(p(2, "b", 5, 3.1), p(3, "a", 10, 2.9)))
        assertTrue(again === s, "nothing new keeps the same instance")
        val more = s.add(listOf(p(4, "b", 10, 2.8), p(1, "a", 5, 3.0)))
        assertEquals(listOf(5L, 10L), more.byNode(MetricNames.TRAIN_LOSS)["b"]?.map { it.step })
        assertEquals(2, more.byNode(MetricNames.TRAIN_LOSS)["a"]?.size)
        assertEquals(4, more.maxSeq)
    }

    @Test
    fun nodesInOrderOfFirstPointAndRunWide() {
        val s = RunSeries().add(listOf(p(5, "b", 5, 1.0), p(2, "a", 5, 1.0), p(9, null, 50, 2.0, MetricNames.EVAL_HOLDOUT_LOSS)))
        assertEquals(listOf("a", "b"), s.nodes)
        assertEquals(1, s.runWide(MetricNames.EVAL_HOLDOUT_LOSS).size)
        assertEquals(5L, s.maxStep(MetricNames.TRAIN_LOSS))
        assertEquals(listOf(9L), s.after(5, "r").map { it.seq })
    }
}
