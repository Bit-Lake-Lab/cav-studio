package com.bitlakelab.cavstudio.data

import com.bitlakelab.cavstudio.model.MetricPoint
import com.bitlakelab.cavstudio.model.NodeId

/** One value of a series: its global step and round, and when it was measured. */
data class Sample(val seq: Long, val round: Int, val step: Long, val value: Double, val t: Long)

data class SeriesKey(val name: String, val node: NodeId?)

/**
 * The metric series of one run, per name and node, each ordered by `seq`. Points arrive from the
 * REST page (`GET /metrics`) and from `metrics` events; a point whose `seq` is not newer than the
 * last of its series is a duplicate and is dropped, so both sources can overlap.
 */
data class RunSeries(
    val series: Map<SeriesKey, List<Sample>> = emptyMap(),
    val maxSeq: Long = 0,
) {
    fun add(points: List<MetricPoint>): RunSeries {
        if (points.isEmpty()) return this
        val grouped = points.sortedBy { it.seq }.groupBy { SeriesKey(it.name, it.nodeId) }
        val next = series.toMutableMap()
        var changed = false
        var max = maxSeq
        for ((key, list) in grouped) {
            val old = next[key].orEmpty()
            val last = old.lastOrNull()?.seq ?: Long.MIN_VALUE
            val fresh = list.filter { it.seq > last }
            if (fresh.isEmpty()) continue
            changed = true
            next[key] = old + fresh.map { Sample(it.seq, it.round, it.step, it.value, it.t) }
            max = maxOf(max, fresh.last().seq)
        }
        return if (changed) RunSeries(next, max) else this
    }

    /** Points of this run newer than [seq], to merge into a snapshot read up to [seq]. */
    fun after(seq: Long, runId: String): List<MetricPoint> = series.flatMap { (key, samples) ->
        samples.filter { it.seq > seq }.map { MetricPoint(it.seq, runId, key.node, it.round, it.step, key.name, it.value, it.t) }
    }

    /** The series named [name], per node (`null` = run-wide). */
    fun byNode(name: String): Map<NodeId?, List<Sample>> =
        series.filterKeys { it.name == name }.mapKeys { it.key.node }

    fun runWide(name: String): List<Sample> = series[SeriesKey(name, null)].orEmpty()

    /** Nodes that reported anything, in order of their first point. */
    val nodes: List<NodeId>
        get() = series.entries.filter { it.key.node != null }
            .sortedBy { it.value.firstOrNull()?.seq ?: Long.MAX_VALUE }
            .mapNotNull { it.key.node }.distinct()

    /** The highest global step any node reported for [name]. */
    fun maxStep(name: String): Long? = byNode(name).values.mapNotNull { s -> s.maxOfOrNull { it.step } }.maxOrNull()
}
