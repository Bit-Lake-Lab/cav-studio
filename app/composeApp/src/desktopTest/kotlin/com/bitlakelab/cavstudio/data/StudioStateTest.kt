package com.bitlakelab.cavstudio.data

import com.bitlakelab.cavstudio.api.ApiException
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.api.StudioApi
import com.bitlakelab.cavstudio.model.DatasetOp
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.MetricNames
import com.bitlakelab.cavstudio.model.MetricPoint
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.model.Page
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.model.SeriesPoint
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
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

@OptIn(ExperimentalCoroutinesApi::class)
class StudioStateTest {
    @Test
    fun refreshAllReadsTheStatusAndAsksScreensToReload() = runTest {
        val api = FakeStudioApi()
        val studio = Studio(api, backgroundScope) { Samples.NOW }
        val before = studio.reloads.value
        studio.refreshAll()
        assertEquals(Samples.status, studio.status.value)
        assertEquals(before + 1, studio.reloads.value)
        // no list is read whole: the screens page them
        assertEquals(listOf("GET status"), api.calls)
    }

    @Test
    fun eventsPatchTheKnownRowsAndArePublished() = runTest {
        val studio = Studio(FakeStudioApi(), backgroundScope) { Samples.NOW }
        val got = mutableListOf<Event>()
        backgroundScope.launch { studio.events.collect { got += it } }
        runCurrent()
        val gpu = Samples.nodes.first { it.id == "n_gpu" }
        studio.apply(Event.NodeUpdated(gpu.copy(state = NodeState.Draining)))
        assertEquals(NodeState.Draining, studio.fleet.node("n_gpu")?.state)
        studio.apply(Event.NodeRemoved("n_gpu"))
        assertNull(studio.fleet.node("n_gpu"))
        studio.apply(Event.RunUpdated(Samples.running.copy(state = RunState.Paused)))
        assertEquals(RunState.Paused, studio.runs.run("r_embed")?.state)
        runCurrent()
        assertEquals(3, got.size, "every event reaches the screens, after it was applied")
    }

    @Test
    fun roundsAreKeptOnlyForWatchedRuns() = runTest {
        val api = FakeStudioApi()
        val studio = Studio(api, backgroundScope) { Samples.NOW }
        studio.runs.watch("r_embed", charts = false)
        assertEquals(12, studio.runs.rounds.value["r_embed"]?.size)
        assertTrue(api.calls.any { it.startsWith("GET runs/r_embed/rounds?") && "sort=-round" in it })
        val next = Samples.rounds.last().let { it.copy(round = 13, startedAt = it.endedAt, endedAt = it.endedAt + 12_000) }
        studio.apply(Event.RoundCompleted("r_embed", next))
        assertEquals(13, studio.runs.rounds.value["r_embed"]?.size)
        // the same round twice replaces, not duplicates
        studio.apply(Event.RoundCompleted("r_embed", next))
        assertEquals(13, studio.runs.rounds.value["r_embed"]?.size)
        // a run nobody watches keeps nothing
        studio.apply(Event.RoundCompleted("r_lm", Samples.lmRounds.last().copy(round = 7)))
        assertNull(studio.runs.rounds.value["r_lm"])
        studio.runs.unwatch("r_embed")
        assertNull(studio.runs.rounds.value["r_embed"])
    }

    @Test
    fun watchingARunReadsBoundedSeriesAndAppendsLivePoints() = runTest {
        val api = FakeStudioApi()
        val studio = Studio(api, backgroundScope) { Samples.NOW }
        studio.runs.watch("r_lm")
        val data = assertNotNull(studio.runs.charts.value["r_lm"])
        assertTrue(api.calls.any { it.startsWith("GET runs/r_lm/series?") && "node=all" in it && "max_points=600" in it })
        assertTrue(api.calls.any { it.startsWith("GET runs/r_lm/series?") && "node=run" in it })
        assertTrue(api.calls.none { it.startsWith("GET runs/r_lm/metrics") }, "charts never read raw points")
        val loss = data.byNode(MetricNames.TRAIN_LOSS)
        assertEquals(setOf("n_gpu", "n_mini", "n_nuc"), loss.keys)
        assertEquals(600, loss["n_gpu"]?.points?.size)
        assertEquals(6, data.byNode(MetricNames.EVAL_PERPLEXITY)[null]?.points?.size)
        assertEquals(600, studio.runs.liveStep.value["r_lm"])

        // a live point newer than the line is appended; one already in it is not
        val lastSeq = Samples.lmMetrics.maxOf { it.seq }
        val live = MetricPoint(lastSeq + 1, "r_lm", "n_gpu", 7, 601, MetricNames.TRAIN_LOSS, 2.3, Samples.NOW)
        studio.apply(Event.Metrics(listOf(live, Samples.lmMetrics.first())))
        val after = studio.runs.charts.value["r_lm"]!!.byNode(MetricNames.TRAIN_LOSS)["n_gpu"]!!
        assertEquals(601, after.points.size)
        assertEquals(601L, after.lastStep)
        assertEquals(601, studio.runs.liveStep.value["r_lm"])

        studio.runs.unwatch("r_lm")
        assertNull(studio.runs.charts.value["r_lm"])
    }

    @Test
    fun metricsOfUnwatchedRunsOnlyMoveTheLiveStep() = runTest {
        val studio = Studio(FakeStudioApi(), backgroundScope) { Samples.NOW }
        studio.apply(Event.Metrics(listOf(MetricPoint(9_999, "r_embed", "n_mbp", 12, 640, MetricNames.TRAIN_LOSS, 1.3, Samples.NOW))))
        assertNull(studio.runs.charts.value["r_embed"])
        assertEquals(640, studio.runs.liveStep.value["r_embed"])
    }

    @Test
    fun repositoryActionsCallTheApiAndPublishTheChange() = runTest {
        val api = FakeStudioApi()
        val studio = Studio(api, backgroundScope) { Samples.NOW }
        val got = mutableListOf<Event>()
        backgroundScope.launch { studio.events.collect { got += it } }
        runCurrent()
        studio.fleet.setDrain("n_gpu", true)
        assertEquals(NodeState.Draining, studio.fleet.node("n_gpu")?.state)
        studio.fleet.rename("n_gpu", "rtx")
        assertEquals("rtx", studio.fleet.node("n_gpu")?.name)
        studio.fleet.revoke("n_gpu")
        assertEquals(NodeState.Revoked, studio.fleet.node("n_gpu")?.state)

        studio.runs.addMembers("r_embed", listOf("n_nuc"))
        assertTrue(studio.runs.run("r_embed")!!.members.any { it.nodeId == "n_nuc" })
        studio.runs.pause("r_embed")
        assertEquals(RunState.Paused, studio.runs.run("r_embed")?.state)
        studio.runs.promote("r_embed", 11)
        assertEquals(11, studio.runs.run("r_embed")?.champion)
        studio.runs.delete("r_cls")
        assertNull(studio.runs.run("r_cls"))
        runCurrent()
        assertEquals(6, got.size, "each change reaches the lists on screen")

        val v = studio.catalog.createVersion("d_toy", "v_toy1", listOf(DatasetOp.Lowercase), "low")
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
        studio.fleet.seen(Samples.nodes)
        studio.start()
        runCurrent()
        assertEquals(LinkState.Live, studio.link.value)
        assertEquals(1, api.opened)
        assertEquals(Samples.status, studio.status.value)
        api.emit(Event.NodeRemoved("n_old"))
        runCurrent()
        assertNull(studio.fleet.node("n_old"))
        studio.stop()
    }
}

@OptIn(ExperimentalCoroutinesApi::class)
class DirectoryTest {
    @Test
    fun keepsTheMostRecentlyTouchedRows() {
        val d = Directory<String>(capacity = 3, key = { it }, fetch = { it })
        d.putAll(listOf("a", "b", "c"))
        d.put("a")
        d.put("d")
        assertEquals(setOf("a", "c", "d"), d.rows.value.keys)
        assertEquals(3, d.size)
    }

    @Test
    fun ensureFetchesWhatIsMissingAndRemembersWhatIsGone() = runTest {
        val fetched = mutableListOf<String>()
        val d = Directory<String>(capacity = 10, key = { it }, fetch = { id ->
            fetched += id
            if (id == "gone") throw ApiException(404, "not_found", "no $id") else id
        })
        d.put("a")
        d.ensure(listOf("a", "b", "gone", "b"))
        assertEquals(listOf("b", "gone"), fetched)
        d.ensure(listOf("gone"))
        assertEquals(listOf("b", "gone"), fetched, "a 404 is not asked again")
        d.ensure((1..100).map { "x$it" }, max = 5)
        assertEquals(7, fetched.size, "at most max per call")
    }
}

@OptIn(ExperimentalCoroutinesApi::class)
class PagedListTest {
    private val many = Samples.manyNodes(1_200)

    @Test
    fun pagesForwardAndBackWithCursorsAndTotals() = runTest {
        val api = FakeStudioApi(nodes = many)
        val list = PagedList<Node>(backgroundScope, ListQuery(sort = "name"), key = { it.id }) { api.nodes(it) }
        list.start()
        runCurrent()
        var s = list.state.value
        assertEquals(50, s.items.size)
        assertEquals(1_200L, s.total)
        assertEquals("worker-0000", s.items.first().name)
        assertEquals(1L to 50L, s.firstIndex to s.lastIndex)
        list.nextPage()
        runCurrent()
        s = list.state.value
        assertEquals("worker-0050", s.items.first().name)
        assertEquals(51L to 100L, s.firstIndex to s.lastIndex)
        assertTrue(s.hasPrev)
        list.prevPage()
        runCurrent()
        assertEquals("worker-0000", list.state.value.items.first().name)
        assertEquals(listOf(null, "50", null), api.queries.map { it.second.cursor })
    }

    @Test
    fun appendingStopsAtTheBound() = runTest {
        val api = FakeStudioApi(nodes = many)
        val list = PagedList<Node>(backgroundScope, ListQuery(), key = { it.id }, maxLoaded = 120) { api.nodes(it) }
        list.start()
        runCurrent()
        repeat(5) {
            list.loadMore()
            runCurrent()
        }
        val s = list.state.value
        assertTrue(s.capped, "capped: narrow the search to see the rest")
        assertFalse(s.hasMore)
        assertEquals(150, s.items.size, "never more than the bound and one page")
        assertEquals(3, api.queries.size)
    }

    @Test
    fun shortAndEmptyPagesWithACursorAreFollowed() = runTest {
        // as the control does for a filter no index serves: 100 rows read per request, 1 in 60 matches
        val calls = mutableListOf<String?>()
        fun sparse(match: (Int) -> Boolean): suspend (ListQuery) -> Page<Int> = { q ->
            calls += q.cursor
            val from = q.cursor?.toInt() ?: 0
            val end = minOf(from + 100, 1_000)
            Page((from until end).filter(match).take(q.limit), if (end < 1_000) end.toString() else null, null)
        }
        val list = PagedList(backgroundScope, ListQuery(limit = 5), key = { it.toString() }, loader = sparse { it % 60 == 0 })
        list.start()
        runCurrent()
        assertEquals(listOf(0, 60, 120, 180, 240), list.items)
        assertEquals(listOf(null, "100", "200"), calls)
        assertEquals("300", list.state.value.nextCursor)
        list.nextPage()
        runCurrent()
        assertEquals(listOf(300, 360, 420, 480, 540), list.items)
        assertEquals(6L to 10L, list.state.value.firstIndex to list.state.value.lastIndex)
        list.prevPage()
        runCurrent()
        assertEquals(1L, list.state.value.firstIndex)

        // nothing matches: a bounded number of requests, then the list says it can go on
        calls.clear()
        val none = PagedList(backgroundScope, ListQuery(limit = 5), key = { it.toString() }, loader = sparse { false })
        none.start()
        runCurrent()
        assertEquals(1 + PagedList.MAX_HOPS, calls.size)
        assertTrue(none.state.value.items.isEmpty())
        assertTrue(none.state.value.hasMore, "an empty page with a cursor is not the end")
    }

    @Test
    fun searchIsDebouncedAndFiltersReloadAtOnce() = runTest {
        val api = FakeStudioApi(nodes = many)
        val list = PagedList<Node>(backgroundScope, ListQuery(), key = { it.id }) { api.nodes(it) }
        list.start()
        runCurrent()
        list.search("w")
        advanceTimeBy(100)
        list.search("worker-00")
        advanceTimeBy(100)
        list.search("worker-001")
        advanceTimeBy(PagedList.SEARCH_DEBOUNCE_MS - 1)
        runCurrent()
        assertEquals(1, api.queries.size, "nothing yet: still typing")
        advanceTimeBy(2)
        runCurrent()
        assertEquals(listOf("", "worker-001"), api.queries.map { it.second.q })
        assertEquals(10L, list.state.value.total)

        list.setFilter("state", listOf("offline"))
        runCurrent()
        assertEquals(3, api.queries.size)
        assertTrue(list.state.value.items.all { it.state == NodeState.Offline })
        list.setSort("-gflops")
        runCurrent()
        assertEquals("-gflops", api.queries.last().second.sort)
        assertEquals(listOf("offline"), api.queries.last().second.filter("state"))
    }

    @Test
    fun eventsPatchLoadedRowsAndCountTheOthers() = runTest {
        val api = FakeStudioApi(nodes = many)
        val list = PagedList<Node>(backgroundScope, ListQuery(sort = "name"), key = { it.id }) { api.nodes(it) }
        list.start()
        runCurrent()
        val first = list.state.value.items.first()
        list.offer(first.copy(name = "renamed"))
        assertEquals("renamed", list.state.value.items.first().name)
        assertEquals(0, list.state.value.newCount)
        list.offer(Samples.nodes.first())
        list.offer(Samples.nodes.last())
        assertEquals(2, list.state.value.newCount, "rows not loaded are not inserted: the banner counts them")
        assertEquals(50, list.state.value.items.size)
        list.remove(first.id)
        assertEquals(1_199L, list.state.value.total)
        list.refresh()
        runCurrent()
        assertEquals(0, list.state.value.newCount)
    }

    @Test
    fun anEmptyListReadsItselfAgainInsteadOfCounting() = runTest {
        // a list opened before anything existed: nothing on screen can jump, so no banner
        val rows = mutableListOf<String>()
        var reads = 0
        val list = PagedList(backgroundScope, ListQuery(limit = 10), key = { it }) { reads++; Page(rows.toList(), null, rows.size.toLong()) }
        list.start()
        runCurrent()
        assertTrue(list.items.isEmpty())
        rows += listOf("a", "b", "c")
        list.offer("a"); list.offer("b"); list.noteNew()
        runCurrent()
        assertEquals(1, reads, "the events of a burst wait for one read")
        advanceTimeBy(PagedList.REFRESH_SOON_MS + 1)
        runCurrent()
        assertEquals(2, reads)
        assertEquals(listOf("a", "b", "c"), list.items)
        assertEquals(0, list.state.value.newCount)
        // with rows on screen, a new one is counted again
        list.offer("d")
        assertEquals(1, list.state.value.newCount)

        // a filter the screen opened with is not the reader's search: its empty state is the screen's
        val active = PagedList(backgroundScope, ListQuery(filters = mapOf("state" to listOf("training"))), key = { it }) { Page(emptyList<String>(), null, 0) }
        assertTrue(!active.state.value.narrowed)
        active.setFilter("state", listOf("paused"))
        assertTrue(active.state.value.narrowed)
        active.setFilter("state", listOf("training"))
        active.search("llama")
        assertTrue(active.state.value.narrowed)
    }

    @Test
    fun anErrorShowsAndARetryRecovers() = runTest {
        val api = FakeStudioApi()
        api.failWith = ApiException(503, "busy", "control busy")
        val list = PagedList<Node>(backgroundScope, ListQuery(), key = { it.id }) { api.nodes(it) }
        list.start()
        runCurrent()
        assertEquals("control busy (busy)", list.state.value.error)
        api.failWith = null
        list.refresh()
        runCurrent()
        assertNull(list.state.value.error)
        assertEquals(Samples.nodes.size, list.state.value.items.size)
    }
}

class SeriesMathTest {
    private fun p(seq: Long, step: Long, v: Double, node: String? = "a") = MetricPoint(seq, "r", node, 1, step, MetricNames.TRAIN_LOSS, v, seq)

    @Test
    fun appendSkipsOldPointsAndReplacesARedoneStep() {
        val line = Line(listOf(SeriesPoint(5, 3.0, 3.0, 3.0), SeriesPoint(10, 2.9, 2.9, 2.9)), lastSeq = 4, total = 2)
        val next = SeriesMath.append(line, listOf(p(3, 15, 9.9), p(5, 15, 2.8), p(6, 10, 2.7)), cap = 100)
        assertEquals(listOf(5L, 10L), next.points.map { it.step }, "step 10 reported again: the newer value wins")
        assertEquals(2.7, next.points.last().value)
        assertEquals(6, next.lastSeq)
        assertTrue(SeriesMath.append(next, listOf(p(6, 20, 1.0)), cap = 100) === next, "nothing new keeps the line")
    }

    @Test
    fun compactKeepsTheExtremesOfEachPair() {
        val out = SeriesMath.compact(listOf(SeriesPoint(1, 1.0, 1.0, 1.0), SeriesPoint(2, 3.0, 3.0, 3.0), SeriesPoint(3, 5.0, 4.0, 6.0)))
        assertEquals(listOf(SeriesPoint(2, 2.0, 1.0, 3.0), SeriesPoint(3, 5.0, 4.0, 6.0)), out)
    }

    @Test
    fun aLongRunStaysBounded() {
        var line = Line()
        var seq = 0L
        repeat(100) { batch ->
            line = SeriesMath.append(line, (0 until 100).map { i -> p(++seq, batch * 100L + i, (batch * 100 + i).toDouble()) }, cap = 200)
            assertTrue(line.points.size <= 200)
        }
        assertTrue(line.downsampled)
        assertEquals(10_000, line.total)
        assertEquals(9_999L, line.lastStep)
        assertTrue(line.points.all { it.min <= it.value && it.value <= it.max })
        assertEquals(0.0, line.points.first().min, "the extremes survive compaction")
    }

    @Test
    fun aDownsampledReadCarriesBandsAndAppendingPastTheBoundAsksForACoarserOne() = kotlinx.coroutines.test.runTest {
        val api = FakeStudioApi()
        val data = RunChartData("r_lm", api, listOf(MetricNames.TRAIN_LOSS), listOf(MetricNames.EVAL_PERPLEXITY), maxPoints = 50)
        data.load()
        val line = data.byNode(MetricNames.TRAIN_LOSS)["n_gpu"]!!
        assertTrue(line.downsampled)
        assertEquals(50, line.points.size)
        assertEquals(600, line.total)
        assertTrue(line.points.any { it.max > it.min }, "buckets keep min and max")
        assertFalse(data.needsRefetch)
        var seq = Samples.lmMetrics.maxOf { it.seq }
        val grew = data.append((1..200).map { MetricPoint(++seq, "r_lm", "n_gpu", 7, 600L + it, MetricNames.TRAIN_LOSS, 2.0, Samples.NOW) })
        assertTrue(grew)
        assertTrue(data.needsRefetch)
        assertTrue(data.byNode(MetricNames.TRAIN_LOSS)["n_gpu"]!!.points.size <= 100)
        assertTrue(data.pointCount <= 3 * 100 + 6)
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
