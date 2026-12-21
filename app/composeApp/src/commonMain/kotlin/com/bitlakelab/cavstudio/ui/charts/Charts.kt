package com.bitlakelab.cavstudio.ui.charts

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.TextMeasurer
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.bitlakelab.cavstudio.domain.Fmt
import com.bitlakelab.cavstudio.domain.downsample
import com.bitlakelab.cavstudio.domain.niceTicks
import com.bitlakelab.cavstudio.ui.components.Dot
import com.bitlakelab.cavstudio.ui.theme.Brand
import com.bitlakelab.cavstudio.ui.theme.LocalMono
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/** A value; [lo] and [hi] bound a bucket of values (min and max) when the series is downsampled. */
data class ChartPoint(val x: Double, val y: Double, val lo: Double? = null, val hi: Double? = null)

data class ChartSeries(
    val name: String,
    val color: Color,
    val points: List<ChartPoint>,
    val dashed: Boolean = false,
    val dots: Boolean = false,
    /** A jump in x larger than this starts a new stroke (a gap in the data), when set. */
    val gapAbove: Double? = null,
    /** Draws the min–max band of downsampled points under the line. */
    val band: Boolean = false,
)

private val gridColor = Brand.Border.copy(alpha = 0.7f)

/** Pointer position over a canvas, null when outside. */
private fun Modifier.hover(onHover: (Offset?) -> Unit) = pointerInput(Unit) {
    awaitPointerEventScope {
        while (true) {
            val event = awaitPointerEvent()
            when (event.type) {
                PointerEventType.Exit -> onHover(null)
                else -> event.changes.firstOrNull()?.let { onHover(it.position) }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun Legend(items: List<Pair<String, Color>>, hidden: Set<String>, onToggle: ((String) -> Unit)?) {
    FlowRow(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        items.forEach { (name, color) ->
            val off = name in hidden
            Row(
                Modifier.clip(RoundedCornerShape(5.dp)).let { if (onToggle != null) it.clickable { onToggle(name) } else it }.padding(horizontal = 2.dp, vertical = 1.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Dot(if (off) Brand.TextFaint else color, 8.dp)
                Spacer(Modifier.width(5.dp))
                Text(name, style = MaterialTheme.typography.labelMedium, color = if (off) Brand.TextFaint else Brand.TextDim, maxLines = 1)
            }
        }
    }
}

/**
 * Lines over a shared x axis: nice-tick axes and grid, a legend that hides a series on click, and
 * a tooltip with every series' value at the x under the pointer.
 */
@Composable
fun LineChart(
    series: List<ChartSeries>,
    modifier: Modifier = Modifier,
    emptyText: String = "",
    xFormat: (Double) -> String = { Fmt.num(it) },
    yFormat: (Double) -> String = { Fmt.num(it) },
    xTitle: String? = null,
    includeZero: Boolean = false,
    yMaxFixed: Double? = null,
    legend: Boolean = true,
    tag: String? = null,
) {
    var hidden by remember { mutableStateOf(emptySet<String>()) }
    var pointer by remember { mutableStateOf<Offset?>(null) }
    val measurer = rememberTextMeasurer()
    val mono = LocalMono.current
    val label = TextStyle(fontFamily = mono, fontSize = 10.5.sp, color = Brand.TextFaint)
    val tip = TextStyle(fontFamily = mono, fontSize = 11.sp, color = Brand.Text)
    val visible = series.filter { it.name !in hidden && it.points.isNotEmpty() }
    Column(modifier.let { if (tag != null) it.testTag(tag) else it }) {
        if (legend && series.size > 1) {
            Legend(series.map { it.name to it.color }, hidden) { name -> hidden = if (name in hidden) hidden - name else hidden + name }
            Spacer(Modifier.height(8.dp))
        }
        Box(Modifier.fillMaxWidth().weight(1f)) {
            if (visible.isEmpty()) {
                Text(emptyText, Modifier.align(Alignment.Center), style = MaterialTheme.typography.bodySmall, color = Brand.TextFaint)
            }
            Canvas(Modifier.fillMaxSize().hover { pointer = it }) {
                if (visible.isEmpty()) return@Canvas
                val all = visible.flatMap { it.points }
                val xMin = all.minOf { it.x }
                var xMax = all.maxOf { it.x }
                if (xMax == xMin) xMax = xMin + 1
                val banded = visible.filter { it.band }.flatMap { it.points }
                var yLo = min(all.minOf { it.y }, banded.minOfOrNull { it.lo ?: it.y } ?: Double.MAX_VALUE)
                var yHi = yMaxFixed ?: max(all.maxOf { it.y }, banded.maxOfOrNull { it.hi ?: it.y } ?: -Double.MAX_VALUE)
                if (includeZero) { yLo = min(yLo, 0.0); yHi = max(yHi, 0.0) }
                val yTicks = niceTicks(yLo, yHi, 4)
                val y0 = yTicks.first()
                val y1 = yTicks.last().let { if (it == y0) y0 + 1 else it }
                val yLabels = yTicks.map { yFormat(it) }
                val leftPad = (yLabels.maxOf { measurer.measure(it, label).size.width } + 8).toFloat()
                val bottomPad = 18.dp.toPx()
                val plot = Rect(leftPad, 6f, size.width - 8f, size.height - bottomPad)
                fun px(x: Double) = plot.left + ((x - xMin) / (xMax - xMin)).toFloat() * plot.width
                fun py(y: Double) = plot.bottom - ((y - y0) / (y1 - y0)).toFloat() * plot.height

                yTicks.forEachIndexed { i, t ->
                    val y = py(t)
                    drawLine(gridColor, Offset(plot.left, y), Offset(plot.right, y), 1f)
                    val m = measurer.measure(yLabels[i], label)
                    drawText(m, topLeft = Offset(leftPad - 6 - m.size.width, y - m.size.height / 2))
                }
                niceTicks(xMin, xMax, 5).filter { it in xMin..xMax }.forEach { t ->
                    val x = px(t)
                    drawLine(gridColor.copy(alpha = 0.35f), Offset(x, plot.top), Offset(x, plot.bottom), 1f)
                    val m = measurer.measure(xFormat(t), label)
                    drawText(m, topLeft = Offset((x - m.size.width / 2).coerceIn(0f, size.width - m.size.width), plot.bottom + 4))
                }
                xTitle?.let {
                    val m = measurer.measure(it, label)
                    drawText(m, topLeft = Offset(plot.right - m.size.width, plot.bottom - m.size.height - 2))
                }

                clipRect(plot.left - 4, plot.top - 4, plot.right + 4, plot.bottom + 4) {
                    visible.filter { s -> s.band && s.points.any { it.lo != null } }.forEach { s ->
                        // min–max envelope of the buckets, under every line
                        val pts = s.points
                        val band = Path()
                        pts.forEachIndexed { i, p -> if (i == 0) band.moveTo(px(p.x), py(p.hi ?: p.y)) else band.lineTo(px(p.x), py(p.hi ?: p.y)) }
                        pts.asReversed().forEach { p -> band.lineTo(px(p.x), py(p.lo ?: p.y)) }
                        band.close()
                        drawPath(band, s.color.copy(alpha = 0.16f))
                    }
                    visible.forEach { s ->
                        val pts = downsample(s.points, (plot.width / 1.5f).toInt().coerceAtLeast(16)) { it.y }
                        if (pts.size == 1 || s.dots) pts.forEach { p -> drawCircle(s.color, 3.dp.toPx(), Offset(px(p.x), py(p.y))) }
                        if (pts.size > 1) {
                            val path = Path()
                            pts.forEachIndexed { i, p ->
                                val jump = i > 0 && s.gapAbove != null && p.x - pts[i - 1].x > s.gapAbove
                                if (i == 0 || jump) path.moveTo(px(p.x), py(p.y)) else path.lineTo(px(p.x), py(p.y))
                            }
                            drawPath(
                                path, s.color,
                                style = Stroke(
                                    width = 1.8.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round,
                                    pathEffect = if (s.dashed) PathEffect.dashPathEffect(floatArrayOf(6f, 5f)) else null,
                                ),
                            )
                        }
                    }
                }

                val hoverAt = pointer?.takeIf { it.x in plot.left..plot.right && it.y in plot.top..plot.bottom } ?: return@Canvas
                // the x under the pointer: the data x nearest to it
                val xs = all.map { it.x }
                val target = xMin + ((hoverAt.x - plot.left) / plot.width) * (xMax - xMin)
                val nearestX = xs.minBy { abs(it - target) }
                val gx = px(nearestX)
                drawLine(Brand.TextDim.copy(alpha = 0.5f), Offset(gx, plot.top), Offset(gx, plot.bottom), 1f)
                val rows = visible.mapNotNull { s ->
                    val p = s.points.minBy { abs(it.x - nearestX) }
                    if (abs(p.x - nearestX) > (xMax - xMin) * 0.02 && s.points.size > 1) return@mapNotNull null
                    drawCircle(s.color, 4.dp.toPx(), Offset(px(p.x), py(p.y)))
                    drawCircle(Brand.BgBottom, 2.dp.toPx(), Offset(px(p.x), py(p.y)))
                    s to p
                }
                tooltip(
                    measurer, tip, hoverAt, plot, xFormat(nearestX),
                    rows.map { (s, p) ->
                        s.color to "${s.name}  ${yFormat(p.y)}" + if (p.lo != null && p.hi != null && p.hi != p.lo) "  (${yFormat(p.lo)}–${yFormat(p.hi)})" else ""
                    },
                )
            }
        }
    }
}

/** A tooltip box near [at], kept inside [bounds]: a title and colored lines. */
private fun DrawScope.tooltip(measurer: TextMeasurer, style: TextStyle, at: Offset, bounds: Rect, title: String, lines: List<Pair<Color?, String>>) {
    val titleM = measurer.measure(title, style.copy(color = Brand.TextDim))
    val lineMs = lines.map { (c, t) -> c to measurer.measure(t, style) }
    val dotW = 12.dp.toPx()
    val pad = 8.dp.toPx()
    val w = max(titleM.size.width.toFloat(), lineMs.maxOfOrNull { it.second.size.width + if (it.first != null) dotW else 0f } ?: 0f) + pad * 2
    val h = titleM.size.height + lineMs.sumOf { it.second.size.height } + pad * 2 + 2
    var x = at.x + 14
    if (x + w > bounds.right) x = at.x - 14 - w
    var y = at.y - h / 2
    y = y.coerceIn(bounds.top, max(bounds.top, bounds.bottom - h))
    drawRoundRect(Brand.SurfaceHigher.copy(alpha = 0.96f), Offset(x, y), Size(w, h), CornerRadius(7.dp.toPx()))
    drawRoundRect(Brand.BorderStrong, Offset(x, y), Size(w, h), CornerRadius(7.dp.toPx()), style = Stroke(1f))
    drawText(titleM, topLeft = Offset(x + pad, y + pad))
    var ly = y + pad + titleM.size.height + 2
    lineMs.forEach { (c, m) ->
        var lx = x + pad
        if (c != null) {
            drawCircle(c, 3.5.dp.toPx(), Offset(lx + 4.dp.toPx(), ly + m.size.height / 2))
            lx += dotW
        }
        drawText(m, topLeft = Offset(lx, ly))
        ly += m.size.height
    }
}

/** One bar of the round timeline: one member's part of one round. */
data class TimelineSegment(
    val row: Int,
    val start: Double,
    val end: Double,
    val color: Color,
    val tooltip: List<String>,
    /** Failed / timed out / dropped parts are drawn hollow. */
    val hollow: Boolean = false,
)

/**
 * Rows (nodes) by time: each member's work per round as a bar, the round boundaries as lines.
 * A straggler is the long bar the others' gaps wait for.
 */
@Composable
fun TimelineChart(
    rows: List<Pair<String, Color>>,
    segments: List<TimelineSegment>,
    boundaries: List<Pair<Double, String>>,
    modifier: Modifier = Modifier,
    emptyText: String = "",
    xFormat: (Double) -> String = { Fmt.num(it) },
    tag: String? = null,
) {
    var pointer by remember { mutableStateOf<Offset?>(null) }
    val measurer = rememberTextMeasurer()
    val mono = LocalMono.current
    val label = TextStyle(fontFamily = mono, fontSize = 10.5.sp, color = Brand.TextFaint)
    val rowLabel = TextStyle(fontFamily = mono, fontSize = 11.sp, color = Brand.TextDim)
    val tip = TextStyle(fontFamily = mono, fontSize = 11.sp, color = Brand.Text)
    Box(modifier.let { if (tag != null) it.testTag(tag) else it }) {
        if (segments.isEmpty()) Text(emptyText, Modifier.align(Alignment.Center), style = MaterialTheme.typography.bodySmall, color = Brand.TextFaint)
        Canvas(Modifier.fillMaxSize().hover { pointer = it }) {
            if (segments.isEmpty() || rows.isEmpty()) return@Canvas
            val xMin = min(segments.minOf { it.start }, boundaries.minOfOrNull { it.first } ?: Double.MAX_VALUE)
            var xMax = max(segments.maxOf { it.end }, boundaries.maxOfOrNull { it.first } ?: -Double.MAX_VALUE)
            if (xMax <= xMin) xMax = xMin + 1
            val leftPad = (rows.maxOf { measurer.measure(it.first, rowLabel).size.width } + 12).toFloat().coerceAtMost(size.width * 0.3f)
            val topPad = 16.dp.toPx()
            val bottomPad = 18.dp.toPx()
            val plot = Rect(leftPad, topPad, size.width - 8f, size.height - bottomPad)
            val rowH = plot.height / rows.size
            fun px(x: Double) = plot.left + ((x - xMin) / (xMax - xMin)).toFloat() * plot.width

            rows.forEachIndexed { i, (name, color) ->
                val cy = plot.top + rowH * i + rowH / 2
                drawLine(gridColor.copy(alpha = 0.4f), Offset(plot.left, plot.top + rowH * (i + 1)), Offset(plot.right, plot.top + rowH * (i + 1)), 1f)
                val m = measurer.measure(name, rowLabel.copy(color = color), maxLines = 1)
                drawText(m, topLeft = Offset(0f, cy - m.size.height / 2))
            }
            boundaries.forEach { (x, text) ->
                val bx = px(x)
                drawLine(Brand.BorderStrong, Offset(bx, plot.top - 4), Offset(bx, plot.bottom), 1f, pathEffect = PathEffect.dashPathEffect(floatArrayOf(3f, 3f)))
                val m = measurer.measure(text, label)
                if (bx - m.size.width / 2 > plot.left - 4) drawText(m, topLeft = Offset(bx - m.size.width / 2, 0f))
            }
            niceTicks(xMin, xMax, 5).filter { it in xMin..xMax }.forEach { t ->
                val m = measurer.measure(xFormat(t), label)
                drawText(m, topLeft = Offset((px(t) - m.size.width / 2).coerceIn(plot.left, size.width - m.size.width), plot.bottom + 4))
            }
            var hovered: TimelineSegment? = null
            val barH = (rowH * 0.56f).coerceAtMost(22.dp.toPx())
            segments.forEach { s ->
                val top = plot.top + rowH * s.row + (rowH - barH) / 2
                val left = px(s.start)
                val w = (px(s.end) - left).coerceAtLeast(2f)
                val r = CornerRadius(4.dp.toPx())
                if (s.hollow) {
                    drawRoundRect(s.color.copy(alpha = 0.15f), Offset(left, top), Size(w, barH), r)
                    drawRoundRect(s.color, Offset(left, top), Size(w, barH), r, style = Stroke(1.5f, pathEffect = PathEffect.dashPathEffect(floatArrayOf(4f, 3f))))
                } else {
                    drawRoundRect(Brush.horizontalGradient(listOf(s.color.copy(alpha = 0.75f), s.color), left, left + w), Offset(left, top), Size(w, barH), r)
                }
                pointer?.let { p -> if (p.x in left..(left + w) && p.y in top..(top + barH)) hovered = s }
            }
            val p = pointer
            val h = hovered
            if (p != null && h != null) tooltip(measurer, tip, p, Rect(0f, 0f, size.width, size.height), h.tooltip.first(), h.tooltip.drop(1).map { null to it })
        }
    }
}

data class ScatterPoint(val x: Double, val y: Double, val label: String, val group: String?)

/** A 2-D projection: points colored by group, labels when few, the hovered point named. */
@Composable
fun ScatterChart(
    points: List<ScatterPoint>,
    colorOf: (String?) -> Color,
    modifier: Modifier = Modifier,
    emptyText: String = "",
    tag: String? = null,
) {
    var pointer by remember { mutableStateOf<Offset?>(null) }
    var hidden by remember { mutableStateOf(emptySet<String>()) }
    val measurer = rememberTextMeasurer()
    val mono = LocalMono.current
    val small = TextStyle(fontFamily = mono, fontSize = 10.sp, color = Brand.TextDim)
    val tip = TextStyle(fontFamily = mono, fontSize = 11.sp, color = Brand.Text)
    val groups = points.mapNotNull { it.group }.distinct().sorted()
    val shown = points.filter { (it.group ?: "") !in hidden }
    Column(modifier.let { if (tag != null) it.testTag(tag) else it }) {
        if (groups.isNotEmpty()) {
            Legend(groups.map { it to colorOf(it) }, hidden) { g -> hidden = if (g in hidden) hidden - g else hidden + g }
            Spacer(Modifier.height(8.dp))
        }
        Box(Modifier.fillMaxWidth().weight(1f)) {
            if (points.isEmpty()) Text(emptyText, Modifier.align(Alignment.Center), style = MaterialTheme.typography.bodySmall, color = Brand.TextFaint)
            Canvas(Modifier.fillMaxSize().hover { pointer = it }) {
                if (shown.isEmpty()) return@Canvas
                val pad = 18.dp.toPx()
                val plot = Rect(pad, pad, size.width - pad, size.height - pad)
                // 6 % margin around the cloud so edge points and their labels stay inside
                val x0 = points.minOf { it.x }
                val x1 = points.maxOf { it.x }.let { if (it == x0) x0 + 1 else it }
                val y0 = points.minOf { it.y }
                val y1 = points.maxOf { it.y }.let { if (it == y0) y0 + 1 else it }
                val xMin = x0 - (x1 - x0) * 0.06
                val xMax = x1 + (x1 - x0) * 0.12
                val yMin = y0 - (y1 - y0) * 0.06
                val yMax = y1 + (y1 - y0) * 0.06
                fun pos(p: ScatterPoint) = Offset(
                    plot.left + ((p.x - xMin) / (xMax - xMin)).toFloat() * plot.width,
                    plot.bottom - ((p.y - yMin) / (yMax - yMin)).toFloat() * plot.height,
                )
                // crosshair at the origin of the projection
                if (0.0 in xMin..xMax) { val x = pos(ScatterPoint(0.0, yMin, "", null)).x; drawLine(gridColor, Offset(x, plot.top), Offset(x, plot.bottom), 1f) }
                if (0.0 in yMin..yMax) { val y = pos(ScatterPoint(xMin, 0.0, "", null)).y; drawLine(gridColor, Offset(plot.left, y), Offset(plot.right, y), 1f) }
                val withLabels = shown.size <= 90
                shown.forEach { p ->
                    val o = pos(p)
                    val c = colorOf(p.group)
                    drawCircle(c.copy(alpha = 0.25f), 6.dp.toPx(), o)
                    drawCircle(c, 3.2.dp.toPx(), o)
                    if (withLabels) {
                        val m = measurer.measure(p.label, small, maxLines = 1)
                        drawText(m, topLeft = Offset(o.x + 6.dp.toPx(), o.y - m.size.height / 2))
                    }
                }
                val ptr = pointer ?: return@Canvas
                val nearest = shown.minBy { (pos(it) - ptr).getDistance() }
                val o = pos(nearest)
                if ((o - ptr).getDistance() < 16.dp.toPx()) {
                    drawCircle(Color.White, 5.dp.toPx(), o, style = Stroke(1.5f))
                    tooltip(measurer, tip, o, Rect(0f, 0f, size.width, size.height), nearest.label, listOfNotNull(nearest.group?.let { colorOf(it) to it }))
                }
            }
        }
    }
}

/** A small line of recent values, filled underneath. */
@Composable
fun Sparkline(values: List<Float>, color: Color, modifier: Modifier = Modifier, maxValue: Float? = null) {
    Canvas(modifier) {
        if (values.size < 2) {
            drawLine(color.copy(alpha = 0.3f), Offset(0f, size.height - 1), Offset(size.width, size.height - 1), 1f)
            return@Canvas
        }
        val hi = maxValue ?: values.max().coerceAtLeast(1e-6f)
        val lo = if (maxValue != null) 0f else min(0f, values.min())
        val step = size.width / (values.size - 1)
        fun y(v: Float) = size.height - ((v - lo) / (hi - lo)).coerceIn(0f, 1f) * (size.height - 2) - 1
        val line = Path()
        values.forEachIndexed { i, v -> if (i == 0) line.moveTo(0f, y(v)) else line.lineTo(i * step, y(v)) }
        val fill = Path().apply {
            addPath(line)
            lineTo(size.width, size.height)
            lineTo(0f, size.height)
            close()
        }
        drawPath(fill, Brush.verticalGradient(listOf(color.copy(alpha = 0.35f), color.copy(alpha = 0f))))
        drawPath(line, color, style = Stroke(1.5.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round))
    }
}

/** A horizontal bar per item, for probabilities and scores in 0..1. */
@Composable
fun ScoreBars(items: List<Pair<String, Double>>, modifier: Modifier = Modifier, color: (Int) -> Color = { Brand.seriesColor(it) }, tag: String? = null) {
    Column(modifier.let { if (tag != null) it.testTag(tag) else it }, verticalArrangement = Arrangement.spacedBy(6.dp)) {
        items.forEachIndexed { i, (name, score) ->
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(name, Modifier.width(150.dp), style = MaterialTheme.typography.bodyMedium, color = Brand.Text, maxLines = 1)
                Box(Modifier.weight(1f).height(16.dp).clip(RoundedCornerShape(4.dp))) {
                    Canvas(Modifier.fillMaxSize()) {
                        drawRect(Brand.SurfaceHigher)
                        drawRect(color(i), size = Size(size.width * score.toFloat().coerceIn(0f, 1f), size.height))
                    }
                }
                Spacer(Modifier.width(10.dp))
                Text(Fmt.fixed(score, 3), Modifier.width(52.dp), style = TextStyle(fontFamily = LocalMono.current, fontSize = 12.sp), color = Brand.TextDim)
            }
        }
    }
}

/** A fixed-size chart frame with a title row. */
@Composable
fun ChartCard(title: String, modifier: Modifier = Modifier, subtitle: String? = null, height: androidx.compose.ui.unit.Dp = 230.dp, content: @Composable () -> Unit) {
    com.bitlakelab.cavstudio.ui.components.Panel(modifier) {
        Text(title, style = MaterialTheme.typography.titleSmall, color = Brand.Text)
        if (subtitle != null) Text(subtitle, style = MaterialTheme.typography.bodySmall, color = Brand.TextFaint)
        Spacer(Modifier.height(10.dp))
        Box(Modifier.fillMaxWidth().height(height)) { content() }
    }
}
