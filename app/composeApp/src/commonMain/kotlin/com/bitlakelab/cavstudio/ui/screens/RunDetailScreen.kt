package com.bitlakelab.cavstudio.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.CallSplit
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material.icons.outlined.Download
import androidx.compose.material.icons.outlined.EmojiEvents
import androidx.compose.material.icons.outlined.Pause
import androidx.compose.material.icons.outlined.PersonRemove
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Science
import androidx.compose.material.icons.outlined.Star
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.bitlakelab.cavstudio.app.LocalPlatform
import com.bitlakelab.cavstudio.data.RunSeries
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.domain.Fmt
import com.bitlakelab.cavstudio.domain.Hint
import com.bitlakelab.cavstudio.domain.HintKind
import com.bitlakelab.cavstudio.domain.Insights
import com.bitlakelab.cavstudio.domain.Severity
import com.bitlakelab.cavstudio.model.Checkpoint
import com.bitlakelab.cavstudio.model.MemberOutcome
import com.bitlakelab.cavstudio.model.MetricNames
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.model.NodeId
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.ParentRef
import com.bitlakelab.cavstudio.model.Pending
import com.bitlakelab.cavstudio.model.RoundRecord
import com.bitlakelab.cavstudio.model.Run
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.resources.*
import com.bitlakelab.cavstudio.ui.LocalNotifier
import com.bitlakelab.cavstudio.ui.LocalNow
import com.bitlakelab.cavstudio.ui.ScreenHeader
import com.bitlakelab.cavstudio.ui.Screen
import com.bitlakelab.cavstudio.ui.UiState
import com.bitlakelab.cavstudio.ui.WizardSeed
import com.bitlakelab.cavstudio.ui.charts.ChartCard
import com.bitlakelab.cavstudio.ui.charts.ChartPoint
import com.bitlakelab.cavstudio.ui.charts.ChartSeries
import com.bitlakelab.cavstudio.ui.charts.LineChart
import com.bitlakelab.cavstudio.ui.charts.TimelineChart
import com.bitlakelab.cavstudio.ui.charts.TimelineSegment
import com.bitlakelab.cavstudio.ui.color
import com.bitlakelab.cavstudio.ui.components.Caption
import com.bitlakelab.cavstudio.ui.components.ConfirmDialog
import com.bitlakelab.cavstudio.ui.components.Dot
import com.bitlakelab.cavstudio.ui.components.InfoNote
import com.bitlakelab.cavstudio.ui.components.KeyValue
import com.bitlakelab.cavstudio.ui.components.Mono
import com.bitlakelab.cavstudio.ui.components.Panel
import com.bitlakelab.cavstudio.ui.components.PrimaryButton
import com.bitlakelab.cavstudio.ui.components.ProgressBar
import com.bitlakelab.cavstudio.ui.components.SecondaryButton
import com.bitlakelab.cavstudio.ui.components.SectionHeader
import com.bitlakelab.cavstudio.ui.components.Select
import com.bitlakelab.cavstudio.ui.components.SmallIconButton
import com.bitlakelab.cavstudio.ui.components.StateChip
import com.bitlakelab.cavstudio.ui.components.Tag
import com.bitlakelab.cavstudio.ui.label
import com.bitlakelab.cavstudio.ui.LocalExpert
import com.bitlakelab.cavstudio.ui.theme.Brand
import org.jetbrains.compose.resources.getString
import org.jetbrains.compose.resources.stringResource

/** Colors of a run's nodes: members in join order, then anyone else who reported. */
fun nodeColors(run: Run, series: RunSeries?): Map<NodeId, Color> {
    val order = (run.members.map { it.nodeId } + series?.nodes.orEmpty()).distinct()
    return order.mapIndexed { i, id -> id to Brand.seriesColor(i) }.toMap()
}

@Composable
fun RunDetailScreen(studio: Studio, ui: UiState, runId: String) {
    val runs by studio.runs.runs.collectAsState()
    val allRounds by studio.runs.rounds.collectAsState()
    val allMetrics by studio.runs.metrics.collectAsState()
    val allCheckpoints by studio.runs.checkpoints.collectAsState()
    val liveStep by studio.runs.liveStep.collectAsState()
    val nodes by studio.fleet.nodes.collectAsState()
    val notifier = LocalNotifier.current
    val platform = LocalPlatform.current
    val now = LocalNow.current
    var deleting by remember { mutableStateOf(false) }
    var stopping by remember { mutableStateOf(false) }

    DisposableEffect(runId) { onDispose { studio.runs.unwatch(runId) } }
    LaunchedEffect(runId) { runCatching { studio.runs.watch(runId) }.onFailure { notifier.error(it) } }

    val run = runs.firstOrNull { it.id == runId }
    if (run == null) {
        Column(Modifier.fillMaxSize()) { ScreenHeader(stringResource(Res.string.nav_runs), runId, ui) }
        return
    }
    val rounds = allRounds[runId].orEmpty()
    val series = allMetrics[runId]
    val checkpoints = allCheckpoints[runId].orEmpty()
    val colors = nodeColors(run, series)
    fun nodeName(id: NodeId) = nodes.firstOrNull { it.id == id }?.name ?: id
    val progress = Insights.progress(run, rounds, liveStep[runId], now)
    val parentName = run.parent?.let { p -> runs.firstOrNull { it.id == p.runId }?.name ?: p.runId }

    fun export(round: Int?) = notifier.launch {
        val bytes = studio.runs.export(run.id, round)
        val name = run.name.replace(Regex("[^A-Za-z0-9._-]+"), "-") + (round?.let { "-" + Fmt.round(it) } ?: "") + ".zip"
        platform.saveFile(getString(Res.string.run_export), name, bytes)?.let { notifier.info(getString(Res.string.run_exported, it)) }
    }

    Column(Modifier.fillMaxSize()) {
        ScreenHeader(run.name, run.hypothesis, ui) {
            StateChip(run.state.label(), run.state.color, Modifier.testTag("run-state"))
            Spacer(Modifier.width(4.dp))
            when (run.state) {
                RunState.Running, RunState.Queued -> SecondaryButton(stringResource(Res.string.run_pause), { notifier.launch { studio.runs.pause(run.id) } }, Modifier.testTag("run-pause"), icon = Icons.Outlined.Pause)
                RunState.Paused -> PrimaryButton(stringResource(Res.string.run_resume), { notifier.launch { studio.runs.resume(run.id) } }, Modifier.testTag("run-resume"), icon = Icons.Outlined.PlayArrow)
                else -> {}
            }
            if (run.state.active) SecondaryButton(stringResource(Res.string.run_stop), { stopping = true }, Modifier.testTag("run-stop"), icon = Icons.Outlined.Stop, color = Brand.Bad)
            if (checkpoints.isNotEmpty()) {
                SecondaryButton(stringResource(Res.string.run_fork), { ui.openWizard(WizardSeed(ParentRef(run.id, checkpoints.last().round))) }, icon = Icons.AutoMirrored.Outlined.CallSplit)
                SecondaryButton(stringResource(Res.string.run_export), { export(null) }, icon = Icons.Outlined.Download)
            }
            if (run.state != RunState.Running) SmallIconButton(Icons.Outlined.Delete, stringResource(Res.string.action_delete), { deleting = true })
        }
        Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(start = 28.dp, end = 28.dp, bottom = 28.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
            Panel(Modifier.fillMaxWidth()) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(stringResource(Res.string.run_round_of, progress.done.toString(), progress.total.toString()), style = MaterialTheme.typography.titleMedium, color = Brand.Text, modifier = Modifier.testTag("run-round"))
                    Spacer(Modifier.width(14.dp))
                    Text(
                        progress.etaMs?.let { stringResource(Res.string.run_eta, Fmt.duration(it)) } ?: Fmt.pct(progress.fraction),
                        style = MaterialTheme.typography.bodyMedium, color = Brand.TextDim,
                    )
                    Spacer(Modifier.weight(1f))
                    val parent = run.parent
                    if (parent != null && parentName != null) {
                        Tag(stringResource(Res.string.run_branch_of, parentName, parent.round.toString()), Modifier.testTag("parent-link"), color = Brand.Accent, onClick = { ui.go(Screen.RunDetail(parent.runId)) })
                        Spacer(Modifier.width(10.dp))
                    }
                    Mono("${run.architecture.name} · ${run.architecture.task.label()} · ${run.datasetVersion}", color = Brand.TextFaint, size = 11.5f)
                }
                Spacer(Modifier.height(10.dp))
                ProgressBar(progress.fraction, Modifier.fillMaxWidth(), height = 8.dp)
                Spacer(Modifier.height(10.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(28.dp)) {
                    BigMetric(stringResource(Res.string.metric_holdout_loss), run.lastEval?.holdoutLoss?.let { Fmt.fixed(it, 4) } ?: "—")
                    BigMetric(stringResource(Res.string.metric_best), run.best?.let { Fmt.bestEval(it) } ?: "—")
                    run.lastEval?.neighborAccuracy?.let { BigMetric(stringResource(Res.string.metric_neighbor_acc), Fmt.pct(it, 1)) }
                    run.lastEval?.accuracy?.let { BigMetric(stringResource(Res.string.metric_accuracy), Fmt.pct(it, 1)) }
                    run.params?.let { BigMetric(stringResource(Res.string.metric_params), Fmt.compact(it.toDouble())) }
                    run.vocabSize?.let { BigMetric(stringResource(Res.string.metric_vocab), Fmt.int(it.toLong())) }
                    run.champion?.let { BigMetric(stringResource(Res.string.metric_champion), Fmt.round(it)) }
                }
                run.error?.let {
                    Spacer(Modifier.height(10.dp))
                    InfoNote(it, color = Brand.Bad)
                }
                if (run.state == RunState.Paused) {
                    Spacer(Modifier.height(10.dp))
                    InfoNote(stringResource(Res.string.run_paused_note, (run.round + 1).toString()), Modifier.testTag("paused-note"))
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
                Column(Modifier.weight(2f), verticalArrangement = Arrangement.spacedBy(14.dp)) {
                    RunCharts(run, rounds, series, colors, ::nodeName)
                }
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(14.dp)) {
                    MembersPanel(studio, run, nodes, rounds, colors)
                    HintsPanel(Insights.hints(run, rounds), ::nodeName)
                    Panel(Modifier.fillMaxWidth()) {
                        Caption(stringResource(Res.string.run_how_title))
                        Spacer(Modifier.height(6.dp))
                        Text(stringResource(Res.string.run_how_body, run.recipe.innerSteps.toString(), run.recipe.globalBatch.toString()), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
                        Spacer(Modifier.height(8.dp))
                        KeyValue(stringResource(Res.string.recipe_inner_lr), Fmt.num(run.recipe.innerLr))
                        KeyValue(stringResource(Res.string.recipe_outer), "lr ${Fmt.num(run.recipe.outer.lr)} · μ ${Fmt.num(run.recipe.outer.momentum)}" + if (run.recipe.outer.nesterov) " · Nesterov" else "")
                        KeyValue(stringResource(Res.string.recipe_balance), stringResource(if (run.recipe.balance == com.bitlakelab.cavstudio.model.Balance.Equal) Res.string.recipe_balance_equal else Res.string.recipe_balance_speed), mono = false)
                        KeyValue(stringResource(Res.string.recipe_timeout), "${run.recipe.roundTimeoutSecs} s")
                    }
                }
            }
            RoundsTable(rounds, run, ::nodeName)
            CheckpointsTable(
                checkpoints, run,
                onTry = { ui.openPlayground(run.id, it.round) },
                onFork = { ui.openWizard(WizardSeed(ParentRef(run.id, it.round))) },
                onPromote = { c -> notifier.launch { studio.runs.promote(run.id, c.round) } },
                onExport = { export(it.round) },
            )
        }
    }

    if (stopping) ConfirmDialog(
        stringResource(Res.string.run_stop_title), stringResource(Res.string.run_stop_body), stringResource(Res.string.run_stop),
        onConfirm = { notifier.launch { studio.runs.stop(run.id) } }, onDismiss = { stopping = false }, danger = true,
    )
    if (deleting) ConfirmDialog(
        stringResource(Res.string.run_delete_title, run.name), stringResource(Res.string.run_delete_body), stringResource(Res.string.action_delete),
        onConfirm = { notifier.launch { studio.runs.delete(run.id); ui.section(Screen.Runs) } }, onDismiss = { deleting = false }, danger = true,
    )
}

@Composable
private fun BigMetric(label: String, value: String) {
    Column {
        Caption(label)
        Spacer(Modifier.height(2.dp))
        Mono(value, color = Brand.Text, size = 15f)
    }
}

@Composable
private fun RunCharts(run: Run, rounds: List<RoundRecord>, series: RunSeries?, colors: Map<NodeId, Color>, nodeName: (NodeId) -> String) {
    val waiting = stringResource(Res.string.chart_waiting)
    // a node out of the run for a while leaves a gap instead of a straight line across it
    val gap = run.recipe.innerSteps * 1.5
    fun perNode(name: String, transform: (Double) -> Double = { it }): List<ChartSeries> =
        series?.byNode(name).orEmpty().filterKeys { it != null }.entries
            .sortedBy { colors.keys.indexOf(it.key) }
            .map { (node, samples) -> ChartSeries(nodeName(node!!), colors[node] ?: Brand.Accent, samples.map { ChartPoint(it.step.toDouble(), transform(it.value)) }, gapAbove = gap) }

    ChartCard(stringResource(Res.string.chart_train_loss), Modifier.fillMaxWidth(), stringResource(Res.string.chart_train_loss_note), height = 250.dp) {
        LineChart(perNode(MetricNames.TRAIN_LOSS), Modifier.fillMaxSize(), waiting, xFormat = { Fmt.compact(it) }, yFormat = { Fmt.num(it) }, xTitle = stringResource(Res.string.chart_step), tag = "chart-train-loss")
    }
    val evalRounds = rounds.filter { it.eval != null }
    val holdout = evalRounds.map { ChartPoint(it.round.toDouble(), it.eval!!.holdoutLoss) }
        .ifEmpty { series?.runWide(MetricNames.EVAL_HOLDOUT_LOSS).orEmpty().map { ChartPoint(it.round.toDouble(), it.value) } }
    val trainRound = rounds.mapNotNull { r -> r.trainLoss?.let { ChartPoint(r.round.toDouble(), it) } }
    val neighbor = evalRounds.mapNotNull { r -> r.eval?.neighborAccuracy?.let { ChartPoint(r.round.toDouble(), it) } }
    val accuracy = evalRounds.mapNotNull { r -> r.eval?.accuracy?.let { ChartPoint(r.round.toDouble(), it) } }
    Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
        ChartCard(stringResource(Res.string.chart_eval_loss), Modifier.weight(1f), stringResource(Res.string.chart_eval_loss_note)) {
            LineChart(
                listOf(
                    ChartSeries(stringResource(Res.string.chart_holdout), Brand.Cyan, holdout, dots = holdout.size < 40),
                    ChartSeries(stringResource(Res.string.chart_train_round), Brand.Violet.copy(red = 0.7f, green = 0.5f), trainRound, dashed = true),
                ),
                Modifier.fillMaxSize(), waiting, xFormat = { "r" + Fmt.fixed(it, 0) }, yFormat = { Fmt.num(it) }, tag = "chart-eval",
            )
        }
        val accSeries = if (run.architecture.task == Task.Classifier) accuracy else neighbor
        ChartCard(
            stringResource(if (run.architecture.task == Task.Classifier) Res.string.chart_accuracy else Res.string.chart_neighbor),
            Modifier.weight(1f),
            stringResource(if (run.architecture.task == Task.Classifier) Res.string.chart_accuracy_note else Res.string.chart_neighbor_note),
        ) {
            LineChart(
                listOf(ChartSeries(stringResource(Res.string.chart_score), Brand.Good, accSeries, dots = accSeries.size < 40)),
                Modifier.fillMaxSize(), stringResource(Res.string.chart_no_score), xFormat = { "r" + Fmt.fixed(it, 0) }, yFormat = { Fmt.pct(it) },
                includeZero = true, yMaxFixed = 1.0, legend = false, tag = "chart-accuracy",
            )
        }
    }
    Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
        ChartCard(stringResource(Res.string.chart_throughput), Modifier.weight(1f), stringResource(Res.string.chart_throughput_note)) {
            LineChart(perNode(MetricNames.TRAIN_EXAMPLES_PER_SEC), Modifier.fillMaxSize(), waiting, xFormat = { Fmt.compact(it) }, yFormat = { Fmt.compact(it) }, includeZero = true, tag = "chart-throughput")
        }
        ChartCard(stringResource(Res.string.chart_cpu), Modifier.weight(1f), stringResource(Res.string.chart_cpu_note)) {
            LineChart(perNode(MetricNames.SYS_CPU_PCT), Modifier.fillMaxSize(), waiting, xFormat = { Fmt.compact(it) }, yFormat = { Fmt.fixed(it, 0) + "%" }, includeZero = true, tag = "chart-cpu")
        }
    }
    if (LocalExpert.current) {
        val sorted = rounds.sortedBy { it.round }
        val lr = sorted.map { ChartPoint(it.round.toDouble(), it.innerLr) }
        val norm = sorted.map { ChartPoint(it.round.toDouble(), it.outerUpdateNorm) }
            .ifEmpty { series?.runWide(MetricNames.ROUND_OUTER_UPDATE_NORM).orEmpty().map { ChartPoint(it.round.toDouble(), it.value) } }
        Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
            ChartCard(stringResource(Res.string.chart_inner_lr), Modifier.weight(1f), stringResource(Res.string.chart_inner_lr_note)) {
                LineChart(
                    listOf(ChartSeries(stringResource(Res.string.chart_inner_lr), Brand.Violet, lr, dots = lr.size < 40)),
                    Modifier.fillMaxSize(), waiting, xFormat = { "r" + Fmt.fixed(it, 0) }, yFormat = { Fmt.num(it) }, includeZero = true, legend = false, tag = "chart-lr",
                )
            }
            ChartCard(stringResource(Res.string.chart_outer_norm), Modifier.weight(1f), stringResource(Res.string.chart_outer_norm_note)) {
                LineChart(
                    listOf(ChartSeries(stringResource(Res.string.chart_outer_norm), Brand.Blue, norm, dots = norm.size < 40)),
                    Modifier.fillMaxSize(), waiting, xFormat = { "r" + Fmt.fixed(it, 0) }, yFormat = { Fmt.num(it) }, includeZero = true, legend = false, tag = "chart-outer-norm",
                )
            }
        }
    }
    ChartCard(stringResource(Res.string.chart_timeline), Modifier.fillMaxWidth(), stringResource(Res.string.chart_timeline_note), height = (60 + 34 * colors.size.coerceIn(1, 8)).dp) {
        RoundTimeline(run, rounds, colors, nodeName)
    }
}

@Composable
private fun RoundTimeline(run: Run, rounds: List<RoundRecord>, colors: Map<NodeId, Color>, nodeName: (NodeId) -> String) {
    val recent = rounds.sortedBy { it.round }.takeLast(12)
    val rowIds = colors.keys.filter { id -> recent.any { r -> r.members.any { it.nodeId == id } } }.ifEmpty { colors.keys.toList() }
    val origin = recent.firstOrNull()?.startedAt ?: 0L
    val roundWord = stringResource(Res.string.chart_round)
    val outcomes = MemberOutcome.entries.associateWith { it.label() }
    val segments = recent.flatMap { r ->
        r.members.mapNotNull { m ->
            val row = rowIds.indexOf(m.nodeId).takeIf { it >= 0 } ?: return@mapNotNull null
            val start = (r.startedAt - origin) / 1000.0
            val end = start + (m.durationMs / 1000.0).coerceAtMost((r.endedAt - r.startedAt) / 1000.0).coerceAtLeast(0.05)
            TimelineSegment(
                row, start, end,
                if (m.outcome == MemberOutcome.Done) colors[m.nodeId] ?: Brand.Accent else m.outcome.color,
                listOf(
                    "$roundWord ${r.round} · ${nodeName(m.nodeId)}",
                    "${outcomes[m.outcome]} · ${Fmt.duration(m.durationMs)}",
                    "${Fmt.num(m.examplesPerSec)} ex/s · batch ${m.batch} · ${m.steps} steps",
                ) + (m.finalLoss?.let { listOf("loss ${Fmt.fixed(it, 4)}") } ?: emptyList()),
                hollow = m.outcome != MemberOutcome.Done,
            )
        }
    }
    TimelineChart(
        rowIds.map { nodeName(it) to (colors[it] ?: Brand.Accent) },
        segments,
        recent.map { (it.endedAt - origin) / 1000.0 to Fmt.round(it.round) },
        Modifier.fillMaxSize(),
        stringResource(Res.string.chart_waiting),
        xFormat = { Fmt.fixed(it, 0) + " s" },
        tag = "chart-timeline",
    )
}

@Composable
private fun MembersPanel(studio: Studio, run: Run, nodes: List<Node>, rounds: List<RoundRecord>, colors: Map<NodeId, Color>) {
    val notifier = LocalNotifier.current
    val memberIds = run.members.filter { it.leftRound == null }.map { it.nodeId }.toSet()
    val active = run.members.count { it.leftRound == null && it.pending != Pending.Join }
    val joining = run.members.count { it.leftRound == null && it.pending == Pending.Join }
    val candidates = nodes.filter { it.id !in memberIds && it.state != NodeState.Revoked && it.state != NodeState.Offline }
    var adding by remember(run.id) { mutableStateOf<Node?>(null) }
    val last = rounds.maxByOrNull { it.round }
    Panel(Modifier.fillMaxWidth().testTag("members")) {
        SectionHeader(
            stringResource(Res.string.run_members_title),
            subtitle = stringResource(Res.string.run_members_count, active.toString()) +
                if (joining > 0) " · " + stringResource(Res.string.run_members_joining, joining.toString()) else "",
        )
        Spacer(Modifier.height(8.dp))
        val stretches = run.members.groupBy { it.nodeId }
        stretches.values.map { list -> list.firstOrNull { it.leftRound == null } ?: list.maxBy { it.joinedRound } }.sortedBy { it.leftRound != null }.forEach { m ->
            val node = nodes.firstOrNull { it.id == m.nodeId }
            val rejoined = (stretches[m.nodeId]?.size ?: 0) > 1
            val left = m.leftRound != null
            val outcome = last?.members?.firstOrNull { it.nodeId == m.nodeId }
            Row(Modifier.fillMaxWidth().padding(vertical = 5.dp).testTag("member-${m.nodeId}"), verticalAlignment = Alignment.CenterVertically) {
                Dot(if (left) Brand.TextFaint else colors[m.nodeId] ?: Brand.Accent, 10.dp)
                Spacer(Modifier.width(9.dp))
                Column(Modifier.weight(1f)) {
                    Text(node?.name ?: m.nodeId, style = MaterialTheme.typography.labelLarge, color = if (left) Brand.TextFaint else Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    val status = when {
                        m.pending == Pending.Join -> stringResource(Res.string.member_pending_join)
                        m.pending == Pending.Leave -> stringResource(Res.string.member_pending_leave)
                        left -> stringResource(Res.string.member_left, m.leftRound.toString())
                        rejoined -> stringResource(Res.string.member_rejoined, m.joinedRound.toString())
                        else -> stringResource(Res.string.member_since, m.joinedRound.toString())
                    }
                    val last = outcome?.let { o ->
                        if (o.outcome == MemberOutcome.Done) Fmt.compact(o.examplesPerSec) + " ex/s · " + Fmt.duration(o.durationMs) else o.outcome.label()
                    }
                    Text(
                        status + (last?.let { " · $it" } ?: ""),
                        style = MaterialTheme.typography.bodySmall,
                        color = if (m.pending != null) Brand.Warn else Brand.TextDim, maxLines = 1, overflow = TextOverflow.Ellipsis,
                    )
                }
                node?.let { StateChip(it.state.label(), it.state.color) }
                if (!left && m.pending != Pending.Leave && run.state.active) {
                    SmallIconButton(Icons.Outlined.PersonRemove, stringResource(Res.string.member_remove), {
                        notifier.launch { studio.runs.removeMembers(run.id, listOf(m.nodeId)) }
                    }, Modifier.testTag("remove-member-${m.nodeId}"))
                }
            }
        }
        if (run.state.active) {
            Spacer(Modifier.height(8.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Select(stringResource(Res.string.member_add_pick), candidates, adding, { adding = it }, { it.name + " · " + it.state.label() }, Modifier.weight(1f), enabled = candidates.isNotEmpty(), tag = "member-pick")
                Spacer(Modifier.width(8.dp))
                PrimaryButton(stringResource(Res.string.member_add), {
                    val n = adding ?: return@PrimaryButton
                    notifier.launch { studio.runs.addMembers(run.id, listOf(n.id)); adding = null }
                }, Modifier.testTag("member-add"), enabled = adding != null)
            }
            Spacer(Modifier.height(8.dp))
            InfoNote(stringResource(Res.string.member_note, run.recipe.globalBatch.toString()))
        }
    }
}

@Composable
private fun HintsPanel(hints: List<Hint>, nodeName: (NodeId) -> String) {
    Panel(Modifier.fillMaxWidth().testTag("hints")) {
        Caption(stringResource(Res.string.hints_title))
        Spacer(Modifier.height(6.dp))
        if (hints.isEmpty()) Text(stringResource(Res.string.hint_none), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
        hints.forEach { h ->
            val color = when (h.severity) { Severity.Good -> Brand.Good; Severity.Info -> Brand.Info; Severity.Warn -> Brand.Warn; Severity.Bad -> Brand.Bad }
            Row(Modifier.fillMaxWidth().padding(vertical = 5.dp).testTag("hint-${h.kind.name}"), verticalAlignment = Alignment.Top) {
                Box(Modifier.padding(top = 5.dp).size(7.dp).clip(RoundedCornerShape(2.dp)).background(color))
                Spacer(Modifier.width(9.dp))
                Text(hintText(h, nodeName), style = MaterialTheme.typography.bodySmall, color = Brand.Text)
            }
        }
    }
}

@Composable
fun hintText(h: Hint, nodeName: (NodeId) -> String): String {
    val nodes = h.nodes.joinToString(", ") { nodeName(it) }
    val round = (h.round ?: 0).toString()
    return when (h.kind) {
        HintKind.Warming -> stringResource(Res.string.hint_warming)
        HintKind.Improving -> stringResource(Res.string.hint_improving, Fmt.pct(h.value ?: 0.0, 1), (h.count ?: 0).toString())
        HintKind.Plateau -> stringResource(Res.string.hint_plateau)
        HintKind.Converged -> stringResource(Res.string.hint_converged)
        HintKind.Overfitting -> stringResource(Res.string.hint_overfitting, round)
        HintKind.Unstable -> stringResource(Res.string.hint_unstable)
        HintKind.Diverged -> stringResource(Res.string.hint_diverged)
        HintKind.MoreRounds -> stringResource(Res.string.hint_more_rounds)
        HintKind.NeighborsGood -> stringResource(Res.string.hint_neighbors_good, Fmt.pct(h.value ?: 0.0, 1))
        HintKind.NeighborsWeak -> stringResource(Res.string.hint_neighbors_weak, Fmt.pct(h.value ?: 0.0, 1))
        HintKind.Accuracy -> stringResource(Res.string.hint_accuracy, Fmt.pct(h.value ?: 0.0, 1))
        HintKind.MemberFailed -> stringResource(Res.string.hint_member_failed, round, nodes)
        HintKind.StragglerEqual -> stringResource(Res.string.hint_straggler_equal, nodes, round)
        HintKind.StragglerBySpeed -> stringResource(Res.string.hint_straggler_speed, nodes, round)
        HintKind.NoMembers -> stringResource(Res.string.hint_no_members)
        HintKind.Failed -> stringResource(Res.string.hint_failed, h.text ?: "")
    }
}

@Composable
private fun TableHeader(vararg cols: Pair<String, Float>) {
    Row(Modifier.fillMaxWidth().padding(horizontal = 4.dp, vertical = 4.dp)) {
        cols.forEach { (t, w) -> Caption(t, Modifier.weight(w)) }
    }
}

@Composable
private fun RoundsTable(rounds: List<RoundRecord>, run: Run, nodeName: (NodeId) -> String) {
    Panel(Modifier.fillMaxWidth().testTag("rounds-table")) {
        SectionHeader(stringResource(Res.string.rounds_title), subtitle = stringResource(Res.string.rounds_note))
        Spacer(Modifier.height(8.dp))
        if (rounds.isEmpty()) {
            Text(stringResource(Res.string.chart_waiting), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
            return@Panel
        }
        val score = if (run.architecture.task == Task.Classifier) stringResource(Res.string.metric_accuracy) else stringResource(Res.string.metric_neighbor_acc)
        TableHeader(
            stringResource(Res.string.chart_round) to 0.6f, stringResource(Res.string.rounds_duration) to 0.9f, stringResource(Res.string.rounds_members) to 1.6f,
            stringResource(Res.string.rounds_train) to 0.9f, stringResource(Res.string.chart_holdout) to 0.9f, score to 0.8f, stringResource(Res.string.rounds_outer) to 0.7f, "lr" to 0.7f,
        )
        rounds.sortedByDescending { it.round }.take(50).forEach { r ->
            val slow = Insights.stragglers(r).toSet()
            Row(Modifier.fillMaxWidth().padding(horizontal = 4.dp, vertical = 5.dp), verticalAlignment = Alignment.CenterVertically) {
                Mono("${r.round}", Modifier.weight(0.6f), color = Brand.Text, size = 12f)
                Mono(Fmt.duration(r.endedAt - r.startedAt), Modifier.weight(0.9f), color = Brand.TextDim, size = 12f)
                Row(Modifier.weight(1.6f), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    r.members.forEach { m ->
                        Tag(
                            nodeName(m.nodeId).take(14),
                            color = if (m.outcome == MemberOutcome.Done) (if (m.nodeId in slow) Brand.Warn else Brand.TextDim) else m.outcome.color,
                        )
                    }
                }
                Mono(r.trainLoss?.let { Fmt.fixed(it, 4) } ?: "—", Modifier.weight(0.9f), color = Brand.Text, size = 12f)
                Mono(r.eval?.holdoutLoss?.let { Fmt.fixed(it, 4) } ?: "—", Modifier.weight(0.9f), color = Brand.Cyan, size = 12f)
                Mono((r.eval?.accuracy ?: r.eval?.neighborAccuracy)?.let { Fmt.pct(it, 1) } ?: "—", Modifier.weight(0.8f), color = Brand.Good, size = 12f)
                Mono(Fmt.num(r.outerUpdateNorm), Modifier.weight(0.7f), color = Brand.TextDim, size = 12f)
                Mono(Fmt.num(r.innerLr), Modifier.weight(0.7f), color = Brand.TextDim, size = 12f)
            }
        }
    }
}

@Composable
private fun CheckpointsTable(
    checkpoints: List<Checkpoint>,
    run: Run,
    onTry: (Checkpoint) -> Unit,
    onFork: (Checkpoint) -> Unit,
    onPromote: (Checkpoint) -> Unit,
    onExport: (Checkpoint) -> Unit,
) {
    val platform = LocalPlatform.current
    val initialLabel = stringResource(Res.string.checkpoint_initial)
    Panel(Modifier.fillMaxWidth().testTag("checkpoints")) {
        SectionHeader(stringResource(Res.string.checkpoints_title), subtitle = stringResource(Res.string.checkpoints_note))
        Spacer(Modifier.height(8.dp))
        if (checkpoints.isEmpty()) {
            Text(stringResource(Res.string.checkpoints_none), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
            return@Panel
        }
        checkpoints.sortedByDescending { it.round }.take(40).forEach { c ->
            val champion = run.champion == c.round
            val best = run.best?.round == c.round
            Row(
                Modifier.fillMaxWidth().padding(vertical = 3.dp).clip(RoundedCornerShape(9.dp))
                    .background(if (champion) Brand.Accent.copy(alpha = 0.08f) else Color.Transparent)
                    .padding(horizontal = 8.dp, vertical = 6.dp).testTag("checkpoint-${c.round}"),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Mono(Fmt.round(c.round), Modifier.width(54.dp), color = Brand.Text, size = 12.5f)
                Mono(Fmt.timeOfDay(c.createdAt, platform.utcOffsetMs(c.createdAt)), Modifier.width(80.dp), color = Brand.TextFaint, size = 11.5f)
                Mono(Fmt.bytes(c.bytes), Modifier.width(80.dp), color = Brand.TextFaint, size = 11.5f)
                Mono(c.eval?.holdoutLoss?.let { "held-out " + Fmt.fixed(it, 4) } ?: if (c.round == 0) initialLabel else "—", Modifier.width(150.dp), color = Brand.Cyan, size = 11.5f)
                Mono((c.eval?.accuracy ?: c.eval?.neighborAccuracy)?.let { Fmt.pct(it, 1) } ?: "", Modifier.width(60.dp), color = Brand.Good, size = 11.5f)
                if (champion) {
                    Icon(Icons.Outlined.EmojiEvents, null, Modifier.size(15.dp), tint = Brand.Warn)
                    Spacer(Modifier.width(4.dp))
                    Text(stringResource(Res.string.metric_champion), style = MaterialTheme.typography.labelMedium, color = Brand.Warn)
                    Spacer(Modifier.width(8.dp))
                }
                if (best) {
                    Icon(Icons.Outlined.Star, null, Modifier.size(15.dp), tint = Brand.Good)
                    Spacer(Modifier.width(4.dp))
                    Text(stringResource(Res.string.metric_best), style = MaterialTheme.typography.labelMedium, color = Brand.Good)
                }
                Spacer(Modifier.weight(1f))
                SmallIconButton(Icons.Outlined.Science, stringResource(Res.string.checkpoint_try), { onTry(c) }, Modifier.testTag("try-${c.round}"))
                SmallIconButton(Icons.Outlined.Download, stringResource(Res.string.run_export), { onExport(c) })
                Spacer(Modifier.width(4.dp))
                SecondaryButton(stringResource(Res.string.checkpoint_promote), { onPromote(c) }, Modifier.testTag("promote-${c.round}"), enabled = !champion)
                Spacer(Modifier.width(6.dp))
                SecondaryButton(stringResource(Res.string.checkpoint_fork), { onFork(c) }, Modifier.testTag("fork-${c.round}"), icon = Icons.AutoMirrored.Outlined.CallSplit)
            }
        }
    }
}
