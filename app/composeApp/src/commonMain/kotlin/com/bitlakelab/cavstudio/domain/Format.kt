package com.bitlakelab.cavstudio.domain

import com.bitlakelab.cavstudio.model.BestBy
import com.bitlakelab.cavstudio.model.EvalReport
import com.bitlakelab.cavstudio.model.Selection
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.log10
import kotlin.math.pow
import kotlin.math.roundToLong

/** Number formatting without platform locales: `.` decimals, thin grouping for large integers. */
object Fmt {
    /** [value] with exactly [decimals] decimals. */
    fun fixed(value: Double, decimals: Int): String {
        if (value.isNaN()) return "NaN"
        if (value.isInfinite()) return if (value > 0) "∞" else "-∞"
        val factor = 10.0.pow(decimals)
        val scaled = (abs(value) * factor).roundToLong()
        val intPart = scaled / factor.toLong()
        val frac = scaled % factor.toLong()
        val sign = if (value < 0 && scaled != 0L) "-" else ""
        return if (decimals == 0) "$sign$intPart" else "$sign$intPart.${frac.toString().padStart(decimals, '0')}"
    }

    /** About [significant] significant digits, no exponent for everyday magnitudes. */
    fun num(value: Double, significant: Int = 3): String {
        if (value == 0.0) return "0"
        if (value.isNaN() || value.isInfinite()) return fixed(value, 0)
        val magnitude = floor(log10(abs(value))).toInt()
        if (magnitude >= 6 || magnitude < -4) return sci(value, significant)
        val decimals = (significant - 1 - magnitude).coerceIn(0, 6)
        return fixed(value, decimals).let { if ('.' in it) it.trimEnd('0').trimEnd('.') else it }
    }

    private fun sci(value: Double, significant: Int): String {
        val exp = floor(log10(abs(value))).toInt()
        val mantissa = value / 10.0.pow(exp)
        return fixed(mantissa, (significant - 1).coerceAtLeast(0)).trimEnd('0').trimEnd('.') + "e" + exp
    }

    /** 1 234 567 with thin spaces. */
    fun int(value: Long): String {
        val s = abs(value).toString()
        val grouped = s.reversed().chunked(3).joinToString("\u2009").reversed()
        return if (value < 0) "-$grouped" else grouped
    }

    /** 12.3 K, 4.56 M, 7.8 B. */
    fun compact(value: Double): String {
        val a = abs(value)
        return when {
            a >= 1e12 -> num(value / 1e12) + " T"
            a >= 1e9 -> num(value / 1e9) + " B"
            a >= 1e6 -> num(value / 1e6) + " M"
            a >= 1e4 -> num(value / 1e3) + " K"
            else -> num(value)
        }
    }

    fun bytes(value: Long): String {
        val units = listOf("B", "KB", "MB", "GB", "TB")
        var v = value.toDouble()
        var i = 0
        while (abs(v) >= 1024 && i < units.lastIndex) {
            v /= 1024
            i++
        }
        return if (i == 0) "$value B" else num(v) + " " + units[i]
    }

    fun pct(fraction: Double, decimals: Int = 0): String = fixed(fraction * 100, decimals) + " %"

    /** 45 ms, 12.3 s, 4 min 05 s, 2 h 03 min. */
    fun duration(ms: Long): String {
        val a = abs(ms)
        return when {
            a < 1_000 -> "$a ms"
            a < 60_000 -> num(a / 1000.0) + " s"
            a < 3_600_000 -> "${a / 60_000} min ${((a % 60_000) / 1000).toString().padStart(2, '0')} s"
            else -> "${a / 3_600_000} h ${((a % 3_600_000) / 60_000).toString().padStart(2, '0')} min"
        }
    }

    /** m:ss for countdowns. */
    fun clock(ms: Long): String {
        val s = (ms.coerceAtLeast(0) + 999) / 1000
        return if (s >= 3600) "${s / 3600}:${((s % 3600) / 60).toString().padStart(2, '0')}:${(s % 60).toString().padStart(2, '0')}"
        else "${s / 60}:${(s % 60).toString().padStart(2, '0')}"
    }

    /** HH:mm:ss of a Unix time in UTC shifted by [offsetMs] (the platform's zone). */
    fun timeOfDay(t: Long, offsetMs: Long): String {
        val day = 86_400_000L
        val ms = ((t + offsetMs) % day + day) % day
        val h = ms / 3_600_000
        val m = (ms % 3_600_000) / 60_000
        val s = (ms % 60_000) / 1000
        return "${h.toString().padStart(2, '0')}:${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}"
    }

    /** The first 8 characters of an id after its prefix (`v_0123abcd…` → `0123abcd`). */
    fun shortId(id: String): String = id.substringAfter('_').take(8)

    /** A round or checkpoint: rounds start at 1, checkpoint r holds the weights after round r and checkpoint 0 the initial ones. */
    fun round(round: Int): String = "r$round"

    /**
     * The control's best round with the score it was picked by: the figure the recipe asks for,
     * or neighbor accuracy or accuracy when the model has one (higher is better), the perplexity
     * of a language model, else the held-out loss (lower is better).
     */
    fun bestEval(e: EvalReport, by: Selection = Selection()): String {
        val score = when (by.bestBy) {
            BestBy.Auto -> (e.neighborAccuracy ?: e.accuracy)?.let { pct(it, 1) } ?: e.perplexity?.let { "ppl " + num(it) }
            BestBy.Loss -> null
            BestBy.Accuracy -> e.accuracy?.let { pct(it, 1) }
            BestBy.F1 -> e.f1?.let { "F1 " + pct(it, 1) }
            BestBy.TopK -> e.topK?.let { "top ${by.topK} " + pct(it, 1) }
        }
        return round(e.round) + " · " + (score ?: fixed(e.holdoutLoss, 4))
    }
}
