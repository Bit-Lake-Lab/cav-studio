package com.bitlakelab.cavstudio.domain

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.log10
import kotlin.math.pow

/** Axis ticks at "nice" values (1, 2, 5 × 10ⁿ) covering [min]..[max] with about [count] ticks. */
fun niceTicks(min: Double, max: Double, count: Int = 5): List<Double> {
    if (min.isNaN() || max.isNaN()) return emptyList()
    var lo = min
    var hi = max
    if (lo == hi) {
        val pad = if (lo == 0.0) 1.0 else abs(lo) * 0.1
        lo -= pad
        hi += pad
    }
    if (lo > hi) lo = hi.also { hi = lo }
    val step = niceStep((hi - lo) / count.coerceAtLeast(1))
    val start = floor(lo / step) * step
    val end = ceil(hi / step) * step
    val ticks = mutableListOf<Double>()
    var v = start
    var guard = 0
    while (v <= end + step * 1e-9 && guard++ < 100) {
        ticks += if (abs(v) < step * 1e-9) 0.0 else v
        v += step
    }
    return ticks
}

/** The nice step (1, 2, 2.5 or 5 × 10ⁿ) nearest above [raw]. */
fun niceStep(raw: Double): Double {
    if (raw <= 0.0 || raw.isNaN()) return 1.0
    val exp = floor(log10(raw))
    val base = 10.0.pow(exp)
    val f = raw / base
    val nice = when {
        f <= 1.0 -> 1.0
        f <= 2.0 -> 2.0
        f <= 2.5 -> 2.5
        f <= 5.0 -> 5.0
        else -> 10.0
    }
    return nice * base
}

/**
 * At most [max] points of a series for drawing: keeps the first and last and, per bucket, the
 * lowest and highest value, so spikes survive.
 */
fun <T> downsample(points: List<T>, max: Int, value: (T) -> Double): List<T> {
    if (points.size <= max || max < 4) return points
    val buckets = max / 2
    val size = points.size.toDouble() / buckets
    val out = ArrayList<T>(max + 2)
    for (b in 0 until buckets) {
        val from = (b * size).toInt()
        val to = ((b + 1) * size).toInt().coerceAtMost(points.size)
        if (from >= to) continue
        val slice = points.subList(from, to)
        val lo = slice.minBy(value)
        val hi = slice.maxBy(value)
        val iLo = slice.indexOf(lo)
        val iHi = slice.indexOf(hi)
        if (iLo <= iHi) { out += lo; if (hi !== lo) out += hi } else { out += hi; out += lo }
    }
    if (out.first() !== points.first()) out.add(0, points.first())
    if (out.last() !== points.last()) out += points.last()
    return out
}
