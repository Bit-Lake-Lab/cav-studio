package com.bitlakelab.cavstudio.data

import com.bitlakelab.cavstudio.api.StudioApi
import com.bitlakelab.cavstudio.model.MetricPoint
import com.bitlakelab.cavstudio.model.NodeId
import com.bitlakelab.cavstudio.model.RunId
import com.bitlakelab.cavstudio.model.Series
import com.bitlakelab.cavstudio.model.SeriesPoint
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

/** One chart line: a metric name and the node it is of (`null` = run-wide). */
data class SeriesKey(val name: String, val node: NodeId?)

/**
 * One chart line held in memory: the points of `/series` (each a bucket of steps with its mean,
 * min and max when [downsampled]) plus the live points appended since ([lastSeq]).
 */
data class Line(
    val points: List<SeriesPoint> = emptyList(),
    val downsampled: Boolean = false,
    val lastSeq: Long = 0,
    /** Raw points the line stands for. */
    val total: Long = 0,
) {
    val lastStep: Long? get() = points.lastOrNull()?.step

    companion object {
        fun of(series: Series) = Line(series.points, series.downsampled, series.lastSeq, series.totalPoints)
    }
}

object SeriesMath {
    /**
     * [line] with the live [points] newer than its `lastSeq` appended (each a bucket of one), and
     * halved in resolution while longer than [cap]: memory stays bounded however long the run.
     */
    fun append(line: Line, points: List<MetricPoint>, cap: Int): Line {
        val fresh = points.filter { it.seq > line.lastSeq }.sortedBy { it.seq }
        if (fresh.isEmpty()) return line
        var out = line.points
        for (p in fresh) {
            val last = out.lastOrNull()
            out = if (last != null && p.step <= last.step && !line.downsampled) {
                // a step reported again (a redone round): the newer value wins
                out.dropLastWhile { it.step >= p.step } + SeriesPoint(p.step, p.value, p.value, p.value)
            } else {
                out + SeriesPoint(p.step, p.value, p.value, p.value)
            }
        }
        var downsampled = line.downsampled
        while (out.size > cap) {
            out = compact(out)
            downsampled = true
        }
        return Line(out, downsampled, fresh.last().seq, line.total + fresh.size)
    }

    /** Merges each pair of neighbours: mean value, extreme min and max, the later step. */
    fun compact(points: List<SeriesPoint>): List<SeriesPoint> =
        points.chunked(2).map { pair ->
            if (pair.size == 1) {
                pair[0]
            } else {
                val (a, b) = pair
                SeriesPoint(b.step, (a.value + b.value) / 2, minOf(a.min, b.min), maxOf(a.max, b.max))
            }
        }
}

/**
 * The bounded chart data of one run: per-node series ([perNode], read with `node=all`) and
 * run-wide ones ([runWide], `node=run`), at most [maxPoints] per line from the control, live
 * points appended from `metrics` events. A line that grew past twice [maxPoints] is compacted at
 * once and [needsRefetch] asks for a fresh, coarser read of the whole range.
 */
class RunChartData(
    val runId: RunId,
    private val api: StudioApi,
    val perNode: List<String>,
    val runWide: List<String>,
    val maxPoints: Int = DEFAULT_MAX_POINTS,
) {
    private val _lines = MutableStateFlow<Map<SeriesKey, Line>>(emptyMap())
    val lines: StateFlow<Map<SeriesKey, Line>> = _lines.asStateFlow()

    private val _loaded = MutableStateFlow(false)
    val loaded: StateFlow<Boolean> = _loaded.asStateFlow()

    /** Points that arrived while a read was in flight: appended once it lands. */
    private val pending = ArrayDeque<MetricPoint>()
    private var loading = false

    var needsRefetch: Boolean = false
        private set

    private val names = (perNode + runWide).toSet()

    suspend fun load() {
        loading = true
        try {
            val lines = mutableMapOf<SeriesKey, Line>()
            if (perNode.isNotEmpty()) {
                api.series(runId, perNode, node = "all", maxPoints = maxPoints).series.forEach { lines[SeriesKey(it.name, it.nodeId)] = Line.of(it) }
            }
            if (runWide.isNotEmpty()) {
                api.series(runId, runWide, node = "run", maxPoints = maxPoints).series.forEach { lines[SeriesKey(it.name, null)] = Line.of(it) }
            }
            _lines.value = lines
            needsRefetch = false
            _loaded.value = true
        } finally {
            loading = false
            if (pending.isNotEmpty()) {
                val buffered = pending.toList()
                pending.clear()
                append(buffered)
            }
        }
    }

    /** Appends the points of this run; true when a line asks for a coarser read. */
    fun append(points: List<MetricPoint>): Boolean {
        val mine = points.filter { it.runId == runId && it.name in names }
        if (mine.isEmpty()) return false
        if (loading) {
            mine.forEach { pending.addLast(it) }
            while (pending.size > PENDING_MAX) pending.removeFirst()
            return false
        }
        var grew = false
        _lines.update { all ->
            val next = all.toMutableMap()
            for ((key, group) in mine.groupBy { SeriesKey(it.name, if (it.name in runWide) null else it.nodeId) }) {
                val before = next[key] ?: Line()
                val after = SeriesMath.append(before, group, cap = maxPoints * 2)
                // compacted: fewer points than it had plus the new ones
                val fresh = group.count { it.seq > before.lastSeq }
                if (after.downsampled && after.points.size < before.points.size + fresh) grew = true
                next[key] = after
            }
            next
        }
        if (grew) needsRefetch = true
        return grew
    }

    /** Lines of [name] per node (`null` = run-wide). */
    fun byNode(name: String): Map<NodeId?, Line> = _lines.value.filterKeys { it.name == name }.mapKeys { it.key.node }

    /** Nodes with a line, in a stable order. */
    val nodes: List<NodeId> get() = _lines.value.keys.mapNotNull { it.node }.distinct().sorted()

    /** Every point held, all lines together: what the bound applies to. */
    val pointCount: Int get() = _lines.value.values.sumOf { it.points.size }

    companion object {
        const val DEFAULT_MAX_POINTS = 600
        private const val PENDING_MAX = 20_000
    }
}
