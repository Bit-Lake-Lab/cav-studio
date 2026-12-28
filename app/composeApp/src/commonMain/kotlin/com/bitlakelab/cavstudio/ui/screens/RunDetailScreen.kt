package com.bitlakelab.cavstudio.ui.screens

import androidx.compose.foundation.background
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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.CallSplit
import androidx.compose.material.icons.automirrored.outlined.KeyboardArrowLeft
import androidx.compose.material.icons.automirrored.outlined.KeyboardArrowRight
import androidx.compose.material.icons.outlined.Add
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
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.app.LocalPlatform
import com.bitlakelab.cavstudio.data.Line
import com.bitlakelab.cavstudio.data.PagedList
import com.bitlakelab.cavstudio.data.SeriesKey
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.domain.Fmt
import com.bitlakelab.cavstudio.domain.Hint
import com.bitlakelab.cavstudio.domain.HintKind
import com.bitlakelab.cavstudio.domain.Insights
import com.bitlakelab.cavstudio.domain.Severity
import com.bitlakelab.cavstudio.model.Aggregation
import com.bitlakelab.cavstudio.model.Checkpoint
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.MemberOutcome
import com.bitlakelab.cavstudio.model.MetricNames
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.model.NodeId
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.ParentRef
import com.bitlakelab.cavstudio.model.Pending
import com.bitlakelab.cavstudio.model.RoundMember
import com.bitlakelab.cavstudio.model.RoundRecord
import com.bitlakelab.cavstudio.model.Run
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.resources.*
import com.bitlakelab.cavstudio.ui.LocalExpert
import com.bitlakelab.cavstudio.ui.LocalNotifier
import com.bitlakelab.cavstudio.ui.LocalNow
import com.bitlakelab.cavstudio.ui.Screen
import com.bitlakelab.cavstudio.ui.ScreenHeader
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
import com.bitlakelab.cavstudio.ui.components.FilterChips
import com.bitlakelab.cavstudio.ui.components.InfoNote
import com.bitlakelab.cavstudio.ui.components.KeyValue
import com.bitlakelab.cavstudio.ui.components.ListFilter
import com.bitlakelab.cavstudio.ui.components.ListFooter
import com.bitlakelab.cavstudio.ui.components.ListStatus
import com.bitlakelab.cavstudio.ui.components.Mono
import com.bitlakelab.cavstudio.ui.components.NewItemsBanner
import com.bitlakelab.cavstudio.ui.components.OnEvents
import com.bitlakelab.cavstudio.ui.components.Panel
import com.bitlakelab.cavstudio.ui.components.PrimaryButton
import com.bitlakelab.cavstudio.ui.components.ProgressBar
import com.bitlakelab.cavstudio.ui.components.SearchBar
import com.bitlakelab.cavstudio.ui.components.SecondaryButton
import com.bitlakelab.cavstudio.ui.components.SectionHeader
import com.bitlakelab.cavstudio.ui.components.SmallIconButton
import com.bitlakelab.cavstudio.ui.components.SortMenu
import com.bitlakelab.cavstudio.ui.components.StateChip
import com.bitlakelab.cavstudio.ui.components.Tag
import com.bitlakelab.cavstudio.ui.components.collect
import com.bitlakelab.cavstudio.ui.components.rangeText
import com.bitlakelab.cavstudio.ui.components.rememberPagedList
import com.bitlakelab.cavstudio.ui.aggregationSummary
import com.bitlakelab.cavstudio.ui.engineBadge
import com.bitlakelab.cavstudio.ui.label
import com.bitlakelab.cavstudio.ui.memberCount
import com.bitlakelab.cavstudio.ui.theme.Brand
import com.bitlakelab.cavstudio.ui.wire
import kotlinx.coroutines.flow.MutableStateFlow
import org.jetbrains.compose.resources.getString
import org.jetbrains.compose.resources.stringResource

/** Colors of a run's nodes: members in join order, then anyone else who reported. */
fun nodeColors(run: Run, others: List<NodeId> = emptyList()): Map<NodeId, Color> {
    val order = (run.members.map { it.nodeId } + others).distinct()
    return order.mapIndexed { i, id -> id to Brand.seriesColor(i) }.toMap()
}

/** A line's points for a chart: buckets keep their min and max when the line is downsampled. */
fun Line.chartPoints(): List<ChartPoint> =
    points.map { ChartPoint(it.step.toDouble(), it.value, if (downsampled) it.min else null, if (downsampled) it.max else null) }

private val noLines = MutableStateFlow<Map<SeriesKey, Line>>(emptyMap())

@Composable
fun RunDetailScreen(studio: Studio, ui: UiState, runId: String) {
    val known by studio.runs.known.rows.collectAsState()
    val allRounds by studio.runs.rounds.collectAsState()
    val charts by studio.runs.charts.collectAsState()
    val liveStep by studio.runs.liveStep.collectAsState()
    val nodes by studio.fleet.known.rows.collectAsState()
    val notifier = LocalNotifier.current
    val platform = LocalPlatform.current
    val now = LocalNow.current
    var deleting by remember { mutableStateOf(false) }
    var stopping by remember { mutableStateOf(false) }

    WatchRun(studio, runId, charts = true)
    LaunchedEffect(runId) { if (studio.runs.known[runId] == null) studio.runs.known.reload(runId) }

    val run = known[runId]
    if (run == null) {
        Column(Modifier.fillMaxSize()) { ScreenHeader(stringResource(Res.string.nav_runs), runId, ui) }
        return
    }
    val rounds = allRounds[runId].orEmpty()
    val chartData = charts[runId]
    val lines by remember(chartData) { chartData?.lines ?: noLines }.collectAsState()
    val reported = lines.keys.mapNotNull { it.node }.distinct().sorted()
    val colors = nodeColors(run, reported)
    // names of the members and of the nodes in the rounds and charts, a bounded batch at a time
    LaunchedEffect(run.members.size, rounds.lastOrNull()?.round, reported.size) {
        studio.fleet.known.ensure((run.members.map { it.nodeId } + rounds.takeLast(5).flatMap { r -> r.members.map { it.nodeId } } + reported).distinct())
    }
    LaunchedEffect(run.parent?.runId) { run.parent?.let { studio.runs.known.ensure(listOf(it.runId)) } }
    fun nodeName(id: NodeId) = nodes[id]?.name ?: id
    val progress = Insights.progress(run, rounds, liveStep[runId], now)
    val parentName = run.parent?.let { p -> known[p.runId]?.name ?: p.runId }
    val checkpoints = rememberPagedList<Checkpoint>(
        runId, studio = studio, initial = ListQuery(sort = "-round", limit = 20), key = { it.round.toString() },
    ) { q -> studio.api.checkpoints(runId, q) }
    val checkpointPage by checkpoints.collect()
    val lastCheckpoint = checkpointPage.items.maxByOrNull { it.round }
    OnEvents(studio, runId) { e -> if (e is Event.RoundCompleted && e.runId == runId && e.round.eval != null) checkpoints.noteNew() }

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
            if (lastCheckpoint != null) {
                SecondaryButton(stringResource(Res.string.run_fork), { ui.openWizard(WizardSeed(ParentRef(run.id, lastCheckpoint.round))) }, icon = Icons.AutoMirrored.Outlined.CallSplit)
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
                    run.base?.let { b ->
                        Tag(stringResource(Res.string.run_from_base, b.name), Modifier.testTag("run-base"), color = Brand.Cyan)
                        Spacer(Modifier.width(10.dp))
                    }
                    Mono("${run.architecture.name} · ${run.architecture.task.label()} · ${run.datasetVersion}", color = Brand.TextFaint, size = 11.5f)
                }
                Spacer(Modifier.height(10.dp))
                ProgressBar(progress.fraction, Modifier.fillMaxWidth(), height = 8.dp)
                Spacer(Modifier.height(10.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(28.dp)) {
                    BigMetric(stringResource(Res.string.metric_holdout_loss), run.lastEval?.holdoutLoss?.let { Fmt.fixed(it, 4) } ?: "—")
                    run.lastEval?.perplexity?.let { BigMetric(stringResource(Res.string.metric_perplexity), Fmt.num(it), Modifier.testTag("run-perplexity")) }
                    BigMetric(stringResource(Res.string.metric_best), run.best?.let { Fmt.bestEval(it, run.recipe.selection) } ?: "—")
                    run.lastEval?.neighborAccuracy?.let { BigMetric(stringResource(Res.string.metric_neighbor_acc), Fmt.pct(it, 1)) }
                    run.lastEval?.accuracy?.let { BigMetric(stringResource(Res.string.metric_accuracy), Fmt.pct(it, 1)) }
                    run.lastEval?.f1?.let { BigMetric(stringResource(Res.string.metric_f1), Fmt.pct(it, 1)) }
                    run.lastEval?.topK?.let { BigMetric(stringResource(Res.string.metric_top_k, run.recipe.selection.topK.toString()), Fmt.pct(it, 1), Modifier.testTag("run-top-k")) }
                    run.params?.let { BigMetric(stringResource(Res.string.metric_params), Fmt.compact(it.toDouble())) }
                    run.vocabSize?.let { BigMetric(stringResource(Res.string.metric_vocab), Fmt.int(it.toLong())) }
                    run.champion?.let { BigMetric(stringResource(Res.string.metric_champion), Fmt.round(it)) }
                }
                EngineSummary(rounds)
                run.error?.let { error ->
                    Spacer(Modifier.height(10.dp))
                    if (run.state == RunState.Failed) {
                        InfoNote(error, Modifier.testTag("run-error"), color = Brand.Bad)
                    } else {
                        // a run that waits says why (no capable members yet): information, not a failure
                        val reasons = error.substringAfter(WAITING_PREFIX, "").trim()
                        InfoNote(if (reasons.isNotEmpty()) stringResource(Res.string.run_waiting_members, reasons) else error, Modifier.testTag("run-waiting"))
                    }
                }
                if (run.state == RunState.Paused) {
                    Spacer(Modifier.height(10.dp))
                    InfoNote(stringResource(Res.string.run_paused_note, (run.round + 1).toString()), Modifier.testTag("paused-note"))
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
                Column(Modifier.weight(2f), verticalArrangement = Arrangement.spacedBy(14.dp)) {
                    RunCharts(run, rounds, lines, colors, ::nodeName)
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
                        KeyValue(stringResource(Res.string.recipe_engine), run.recipe.engine.label(), mono = false)
                        run.recipe.lm?.let { lm ->
                            KeyValue(stringResource(Res.string.recipe_seq_len), lm.seqLen.toString())
                            KeyValue(stringResource(Res.string.recipe_tokenizer), "${run.recipe.tokenizer.kind.label()} · ${Fmt.int(run.recipe.tokenizer.vocabSize.toLong())}", mono = false)
                            KeyValue(stringResource(Res.string.recipe_precision), run.recipe.precision.label(), mono = false)
                        }
                        AggregationLine(run.recipe.aggregation)
                    }
                }
            }
            RoundsTable(studio, run, ::nodeName)
            CheckpointsTable(
                checkpoints, checkpointPage, run,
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

/** The engines and devices of the last round: "PyTorch · mps ×2", "Nativo · CPU", and tokens/s. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun EngineSummary(rounds: List<RoundRecord>) {
    val last = rounds.maxByOrNull { it.round } ?: return
    val badges = last.members.groupBy { it.engine to it.device }.entries.sortedByDescending { it.value.size }
    if (badges.isEmpty()) return
    Spacer(Modifier.height(10.dp))
    FlowRow(Modifier.testTag("run-engines"), horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Caption(stringResource(Res.string.run_engines_round, last.round.toString()), Modifier.padding(top = 3.dp))
        badges.forEach { (key, members) ->
            val text = engineBadge(key.first, key.second) ?: return@forEach
            Tag(text + if (members.size > 1) " ×${members.size}" else "", Modifier.testTag("run-engine-${key.first.name.lowercase()}"), color = key.first.color)
        }
        val tps = last.members.mapNotNull { it.tokensPerSec }.sum()
        if (tps > 0) Tag(Fmt.compact(tps) + " tok/s", Modifier.testTag("run-tokens-per-sec"), color = Brand.Cyan)
    }
}

@Composable
private fun BigMetric(label: String, value: String, modifier: Modifier = Modifier) {
    Column(modifier) {
        Caption(label)
        Spacer(Modifier.height(2.dp))
        Mono(value, color = Brand.Text, size = 15f)
    }
}

@Composable
private fun RunCharts(run: Run, rounds: List<RoundRecord>, lines: Map<SeriesKey, Line>, colors: Map<NodeId, Color>, nodeName: (NodeId) -> String) {
    val waiting = stringResource(Res.string.chart_waiting)
    val lm = run.architecture.task == Task.CausalLm
    // a node out of the run for a while leaves a gap instead of a straight line across it
    val gap = run.recipe.innerSteps * 1.5
    val order = colors.keys.toList()
    fun perNode(name: String): List<ChartSeries> =
        lines.filterKeys { it.name == name && it.node != null }.entries
            .sortedBy { order.indexOf(it.key.node) }
            .map { (key, line) ->
                val node = key.node!!
                ChartSeries(
                    nodeName(node), colors[node] ?: Brand.Accent, line.chartPoints(),
                    gapAbove = if (line.downsampled) null else gap, band = line.downsampled,
                )
            }
    fun runWide(name: String): List<ChartPoint> = lines[SeriesKey(name, null)]?.chartPoints().orEmpty()
    // rounds as steps, for a control that has no series yet
    fun roundX(r: RoundRecord) = r.round.toDouble() * run.recipe.innerSteps
    val stepTitle = stringResource(Res.string.chart_step)

    ChartCard(stringResource(Res.string.chart_train_loss), Modifier.fillMaxWidth(), stringResource(Res.string.chart_train_loss_note), height = 250.dp) {
        LineChart(perNode(MetricNames.TRAIN_LOSS), Modifier.fillMaxSize(), waiting, xFormat = { Fmt.compact(it) }, yFormat = { Fmt.num(it) }, xTitle = stepTitle, tag = "chart-train-loss")
    }
    val evalRounds = rounds.filter { it.eval != null }
    val holdout = runWide(MetricNames.EVAL_HOLDOUT_LOSS).ifEmpty { evalRounds.map { ChartPoint(roundX(it), it.eval!!.holdoutLoss) } }
    val trainRound = runWide(MetricNames.ROUND_TRAIN_LOSS).ifEmpty { rounds.mapNotNull { r -> r.trainLoss?.let { ChartPoint(roundX(r), it) } } }
    Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
        ChartCard(stringResource(Res.string.chart_eval_loss), Modifier.weight(1f), stringResource(Res.string.chart_eval_loss_note)) {
            LineChart(
                listOf(
                    ChartSeries(stringResource(Res.string.chart_holdout), Brand.Cyan, holdout, dots = holdout.size < 40, band = holdout.any { it.lo != null }),
                    ChartSeries(stringResource(Res.string.chart_train_round), Brand.Violet, trainRound, dashed = true),
                ),
                Modifier.fillMaxSize(), waiting, xFormat = { Fmt.compact(it) }, yFormat = { Fmt.num(it) }, tag = "chart-eval",
            )
        }
        if (lm) {
            val ppl = runWide(MetricNames.EVAL_PERPLEXITY).ifEmpty { evalRounds.mapNotNull { r -> r.eval?.perplexity?.let { ChartPoint(roundX(r), it) } } }
            ChartCard(stringResource(Res.string.chart_perplexity), Modifier.weight(1f), stringResource(Res.string.chart_perplexity_note)) {
                LineChart(
                    listOf(ChartSeries(stringResource(Res.string.metric_perplexity), Brand.Good, ppl, dots = ppl.size < 40, band = ppl.any { it.lo != null })),
                    Modifier.fillMaxSize(), waiting, xFormat = { Fmt.compact(it) }, yFormat = { Fmt.num(it) }, legend = false, tag = "chart-perplexity",
                )
            }
        } else {
            val classifier = run.architecture.task == Task.Classifier
            val accSeries = runWide(if (classifier) MetricNames.EVAL_ACCURACY else MetricNames.EVAL_NEIGHBOR_ACCURACY).ifEmpty {
                evalRounds.mapNotNull { r -> (if (classifier) r.eval?.accuracy else r.eval?.neighborAccuracy)?.let { ChartPoint(roundX(r), it) } }
            }
            val f1 = runWide(MetricNames.EVAL_F1).ifEmpty { evalRounds.mapNotNull { r -> r.eval?.f1?.let { ChartPoint(roundX(r), it) } } }
            val topK = runWide(MetricNames.EVAL_TOP_K).ifEmpty { evalRounds.mapNotNull { r -> r.eval?.topK?.let { ChartPoint(roundX(r), it) } } }
            val scores = listOf(
                ChartSeries(stringResource(if (classifier) Res.string.metric_accuracy else Res.string.chart_score), Brand.Good, accSeries, dots = accSeries.size < 40),
                ChartSeries(stringResource(Res.string.metric_f1), Brand.Violet, f1, dots = f1.size < 40),
                ChartSeries(stringResource(Res.string.metric_top_k, run.recipe.selection.topK.toString()), Brand.Cyan, topK, dots = topK.size < 40),
            ).filterIndexed { i, s -> i == 0 || s.points.isNotEmpty() }
            ChartCard(
                stringResource(if (classifier) Res.string.chart_accuracy else Res.string.chart_neighbor),
                Modifier.weight(1f),
                stringResource(if (classifier) Res.string.chart_accuracy_note else Res.string.chart_neighbor_note),
            ) {
                LineChart(
                    scores,
                    Modifier.fillMaxSize(), stringResource(Res.string.chart_no_score), xFormat = { Fmt.compact(it) }, yFormat = { Fmt.pct(it) },
                    includeZero = true, yMaxFixed = 1.0, legend = scores.size > 1, tag = "chart-accuracy",
                )
            }
        }
    }
    Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
        if (lm) {
            ChartCard(stringResource(Res.string.chart_tokens), Modifier.weight(1f), stringResource(Res.string.chart_tokens_note)) {
                LineChart(perNode(MetricNames.TRAIN_TOKENS_PER_SEC), Modifier.fillMaxSize(), waiting, xFormat = { Fmt.compact(it) }, yFormat = { Fmt.compact(it) }, includeZero = true, tag = "chart-tokens")
            }
        } else {
            ChartCard(stringResource(Res.string.chart_throughput), Modifier.weight(1f), stringResource(Res.string.chart_throughput_note)) {
                LineChart(perNode(MetricNames.TRAIN_EXAMPLES_PER_SEC), Modifier.fillMaxSize(), waiting, xFormat = { Fmt.compact(it) }, yFormat = { Fmt.compact(it) }, includeZero = true, tag = "chart-throughput")
            }
        }
        ChartCard(stringResource(Res.string.chart_cpu), Modifier.weight(1f), stringResource(Res.string.chart_cpu_note)) {
            LineChart(perNode(MetricNames.SYS_CPU_PCT), Modifier.fillMaxSize(), waiting, xFormat = { Fmt.compact(it) }, yFormat = { Fmt.fixed(it, 0) + "%" }, includeZero = true, tag = "chart-cpu")
        }
    }
    if (LocalExpert.current) {
        val sorted = rounds.sortedBy { it.round }
        val lr = sorted.map { ChartPoint(it.round.toDouble(), it.innerLr) }
        val norm = runWide(MetricNames.ROUND_OUTER_UPDATE_NORM).ifEmpty { sorted.map { ChartPoint(roundX(it), it.outerUpdateNorm) } }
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
                    Modifier.fillMaxSize(), waiting, xFormat = { Fmt.compact(it) }, yFormat = { Fmt.num(it) }, includeZero = true, legend = false, tag = "chart-outer-norm",
                )
            }
        }
    }
    ChartCard(stringResource(Res.string.chart_timeline), Modifier.fillMaxWidth(), stringResource(Res.string.chart_timeline_note), height = (60 + 34 * colors.size.coerceIn(1, TIMELINE_ROWS)).dp) {
        RoundTimeline(run, rounds, colors, nodeName)
    }
}

/** At most this many nodes get a row in the timeline (the busiest of the last rounds). */
private const val TIMELINE_ROWS = 8

@Composable
private fun RoundTimeline(run: Run, rounds: List<RoundRecord>, colors: Map<NodeId, Color>, nodeName: (NodeId) -> String) {
    val recent = rounds.sortedBy { it.round }.takeLast(12)
    val rowIds = colors.keys.filter { id -> recent.any { r -> r.members.any { it.nodeId == id } } }.ifEmpty { colors.keys.toList() }.take(TIMELINE_ROWS)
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
                ) + listOfNotNull(
                    m.finalLoss?.let { "loss ${Fmt.fixed(it, 4)}" },
                    m.tokensPerSec?.let { Fmt.compact(it) + " tok/s" },
                    engineBadge(m.engine, m.device),
                ),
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

/**
 * The run's members (the run lists them all; past [MEMBERS_SHOWN] they are searched and shown a
 * slice at a time), with the engine and device each one ran on last, and "add" through the picker.
 */
@Composable
private fun MembersPanel(studio: Studio, run: Run, nodes: Map<NodeId, Node>, rounds: List<RoundRecord>, colors: Map<NodeId, Color>) {
    val notifier = LocalNotifier.current
    val memberIds = run.members.filter { it.leftRound == null }.map { it.nodeId }.toSet()
    val active = run.members.count { it.leftRound == null && it.pending != Pending.Join }
    val joining = run.members.count { it.leftRound == null && it.pending == Pending.Join }
    var adding by remember(run.id) { mutableStateOf(false) }
    var q by remember(run.id) { mutableStateOf("") }
    var shown by remember(run.id) { mutableStateOf(MEMBERS_SHOWN) }
    val sorted = rounds.sortedBy { it.round }
    val last = sorted.lastOrNull()
    Panel(Modifier.fillMaxWidth().testTag("members")) {
        SectionHeader(
            stringResource(Res.string.run_members_title),
            subtitle = memberCount(active) +
                if (joining > 0) " · " + stringResource(Res.string.run_members_joining, joining.toString()) else "",
        )
        Spacer(Modifier.height(8.dp))
        val stretches = run.members.groupBy { it.nodeId }
        val all = stretches.values.map { list -> list.firstOrNull { it.leftRound == null } ?: list.maxBy { it.joinedRound } }.sortedBy { it.leftRound != null }
        if (all.size > MEMBERS_SHOWN) {
            SearchBar(q, { q = it; shown = MEMBERS_SHOWN }, stringResource(Res.string.members_search), Modifier.fillMaxWidth(), tag = "members-search")
            Spacer(Modifier.height(6.dp))
        }
        val matching = if (q.isBlank()) all else all.filter { m -> m.nodeId.contains(q, true) || nodes[m.nodeId]?.name?.contains(q, true) == true }
        matching.take(shown).forEach { m ->
            val node = nodes[m.nodeId]
            val rejoined = (stretches[m.nodeId]?.size ?: 0) > 1
            val left = m.leftRound != null
            val outcome = last?.members?.firstOrNull { it.nodeId == m.nodeId }
            val ran = sorted.lastOrNull { r -> r.members.any { it.nodeId == m.nodeId && it.outcome == MemberOutcome.Done } }
                ?.members?.firstOrNull { it.nodeId == m.nodeId }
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
                    val lastText = outcome?.let { o ->
                        if (o.outcome == MemberOutcome.Done) {
                            (o.tokensPerSec?.let { Fmt.compact(it) + " tok/s" } ?: (Fmt.compact(o.examplesPerSec) + " ex/s")) + " · " + Fmt.duration(o.durationMs)
                        } else {
                            o.outcome.label()
                        }
                    }
                    Text(
                        status + (lastText?.let { " · $it" } ?: ""),
                        style = MaterialTheme.typography.bodySmall,
                        color = if (m.pending != null) Brand.Warn else Brand.TextDim, maxLines = 1, overflow = TextOverflow.Ellipsis,
                    )
                }
                ran?.let { r -> engineBadge(r.engine, r.device)?.let { Tag(it, Modifier.testTag("member-engine-${m.nodeId}"), color = r.engine.color) } }
                Spacer(Modifier.width(4.dp))
                node?.let { StateChip(it.state.label(), it.state.color) }
                if (!left && m.pending != Pending.Leave && run.state.active) {
                    SmallIconButton(Icons.Outlined.PersonRemove, stringResource(Res.string.member_remove), {
                        notifier.launch { studio.runs.removeMembers(run.id, listOf(m.nodeId)) }
                    }, Modifier.testTag("remove-member-${m.nodeId}"))
                }
            }
            // its part in the last round's average, under the row where the line has room
            outcome?.let { o -> MemberShare(o, Modifier.padding(start = 19.dp, bottom = 3.dp).testTag("member-share-${m.nodeId}")) }
        }
        if (matching.size > shown) {
            SecondaryButton(stringResource(Res.string.members_more, (matching.size - shown).toString()), { shown += MEMBERS_SHOWN }, Modifier.testTag("members-more"))
        }
        if (run.state.active) {
            Spacer(Modifier.height(8.dp))
            PrimaryButton(stringResource(Res.string.member_add_pick), { adding = true }, Modifier.testTag("member-add"), icon = Icons.Outlined.Add)
            Spacer(Modifier.height(8.dp))
            InfoNote(stringResource(Res.string.member_note, run.recipe.globalBatch.toString()))
        }
    }
    if (adding) {
        NodePickerDialog(studio, emptyList(), onDismiss = { adding = false }, exclude = memberIds) { picked ->
            adding = false
            if (picked.isNotEmpty()) notifier.launch { studio.runs.addMembers(run.id, picked.map { it.id }) }
        }
    }
}

private const val MEMBERS_SHOWN = 12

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

/** The rounds, newest first, a page at a time from the control, filtered by outcome. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun RoundsTable(studio: Studio, run: Run, nodeName: (NodeId) -> String) {
    val list = rememberPagedList<RoundRecord>(
        run.id, studio = studio, initial = ListQuery(sort = "-round", limit = 20), key = { it.round.toString() },
    ) { q -> studio.api.rounds(run.id, q) }
    val page by list.collect()
    OnEvents(studio, run.id) { e -> if (e is Event.RoundCompleted && e.runId == run.id) list.offer(e.round) }
    Panel(Modifier.fillMaxWidth().testTag("rounds-table")) {
        SectionHeader(stringResource(Res.string.rounds_title), subtitle = stringResource(Res.string.rounds_note)) {
            NewItemsBanner(page.newCount, { list.refresh() }, tag = "rounds-new")
            Spacer(Modifier.width(8.dp))
            SortMenu(listOf("-round" to stringResource(Res.string.sort_newest), "round" to stringResource(Res.string.sort_oldest)), page.query.sort, { list.setSort(it) }, tag = "rounds-sort")
        }
        Spacer(Modifier.height(6.dp))
        FilterChips(
            listOf(ListFilter("outcome", "", MemberOutcome.entries.map { it.wire to it.label() })),
            page.query, { k, v -> list.setFilter(k, v) }, tagPrefix = "rounds-filter",
        )
        Spacer(Modifier.height(6.dp))
        if (page.items.isEmpty()) {
            ListStatus(page, { list.refresh() }) { Text(stringResource(Res.string.chart_waiting), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim) }
            return@Panel
        }
        val lm = run.architecture.task == Task.CausalLm
        val score = when {
            lm -> stringResource(Res.string.metric_perplexity)
            run.architecture.task == Task.Classifier -> stringResource(Res.string.metric_accuracy)
            else -> stringResource(Res.string.metric_neighbor_acc)
        }
        TableHeader(
            stringResource(Res.string.chart_round) to 0.6f, stringResource(Res.string.rounds_duration) to 0.8f, stringResource(Res.string.rounds_members) to 1.5f,
            stringResource(Res.string.rounds_engine) to 1.2f,
            stringResource(Res.string.rounds_train) to 0.8f, stringResource(Res.string.chart_holdout) to 0.8f, score to 0.8f, stringResource(Res.string.rounds_outer) to 0.6f, "lr" to 0.6f,
        )
        page.items.forEach { r ->
            val slow = Insights.stragglers(r).toSet()
            Row(Modifier.fillMaxWidth().padding(horizontal = 4.dp, vertical = 5.dp).testTag("round-${r.round}"), verticalAlignment = Alignment.CenterVertically) {
                Mono("${r.round}", Modifier.weight(0.6f), color = Brand.Text, size = 12f)
                Mono(Fmt.duration(r.endedAt - r.startedAt), Modifier.weight(0.8f), color = Brand.TextDim, size = 12f)
                FlowRow(Modifier.weight(1.5f), horizontalArrangement = Arrangement.spacedBy(4.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    r.members.take(ROUND_MEMBERS_SHOWN).forEach { m ->
                        // a result left out of the average is marked, whatever its outcome
                        val rejected = m.rejected != null
                        Tag(
                            (if (rejected) "✕ " else "") + nodeName(m.nodeId).take(14),
                            Modifier.testTag("round-member-${r.round}-${m.nodeId}"),
                            color = when {
                                rejected -> Brand.Bad
                                m.outcome == MemberOutcome.Done -> if (m.nodeId in slow) Brand.Warn else Brand.TextDim
                                else -> m.outcome.color
                            },
                        )
                    }
                    if (r.members.size > ROUND_MEMBERS_SHOWN) Tag("+${r.members.size - ROUND_MEMBERS_SHOWN}")
                }
                Column(Modifier.weight(1.2f).testTag("round-engines-${r.round}")) {
                    r.members.groupBy { it.engine to it.device }.entries.sortedByDescending { it.value.size }.take(3).forEach { (k, ms) ->
                        Mono((engineBadge(k.first, k.second) ?: "—") + if (ms.size > 1) " ×${ms.size}" else "", color = k.first.color, size = 11f, maxLines = 1)
                    }
                }
                Mono(r.trainLoss?.let { Fmt.fixed(it, 4) } ?: "—", Modifier.weight(0.8f), color = Brand.Text, size = 12f)
                Mono(r.eval?.holdoutLoss?.let { Fmt.fixed(it, 4) } ?: "—", Modifier.weight(0.8f), color = Brand.Cyan, size = 12f)
                Mono(
                    (if (lm) r.eval?.perplexity?.let { Fmt.num(it) } else (r.eval?.accuracy ?: r.eval?.neighborAccuracy)?.let { Fmt.pct(it, 1) }) ?: "—",
                    Modifier.weight(0.8f), color = Brand.Good, size = 12f,
                )
                Mono(Fmt.num(r.outerUpdateNorm), Modifier.weight(0.6f), color = Brand.TextDim, size = 12f)
                Mono(Fmt.num(r.innerLr), Modifier.weight(0.6f), color = Brand.TextDim, size = 12f)
            }
        }
        PageControls(page, { list.prevPage() }, { list.nextPage() }, "rounds")
    }
}

private const val ROUND_MEMBERS_SHOWN = 12

/** The recipe's aggregation, only when it is not the default one. */
@Composable
fun AggregationLine(aggregation: Aggregation) {
    val text = aggregationSummary(aggregation) ?: return
    Row(Modifier.fillMaxWidth().padding(vertical = 2.dp).testTag("recipe-aggregation"), verticalAlignment = Alignment.Top) {
        Text(stringResource(Res.string.recipe_aggregation), Modifier.padding(end = 12.dp), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, maxLines = 1)
        Text(text, Modifier.weight(1f), style = MaterialTheme.typography.bodySmall, color = Brand.Text, textAlign = TextAlign.End)
    }
}

/** A member's part in its last round's average: its weight and drift, or why it was left out. */
@Composable
private fun MemberShare(m: RoundMember, modifier: Modifier = Modifier) {
    val rejected = m.rejected
    val text = if (rejected != null) {
        stringResource(Res.string.member_rejected, rejected.label())
    } else {
        listOfNotNull(
            m.weight?.let { stringResource(Res.string.member_weight, Fmt.pct(it, if (it < 0.1) 1 else 0)) },
            m.drift?.let { stringResource(Res.string.member_drift, Fmt.num(it)) },
        ).joinToString(" · ")
    }
    if (text.isEmpty()) return
    Text(text, modifier, style = MaterialTheme.typography.bodySmall, color = if (rejected != null) Brand.Bad else Brand.TextFaint, maxLines = 1, overflow = TextOverflow.Ellipsis)
}

/** ‹ 1–20 of N › under a table read a page at a time. */
@Composable
fun <T> PageControls(page: PagedList.State<T>, onPrev: () -> Unit, onNext: () -> Unit, tag: String) {
    if (!page.hasPrev && page.nextCursor == null) return
    Spacer(Modifier.height(6.dp))
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        Spacer(Modifier.weight(1f))
        SmallIconButton(Icons.AutoMirrored.Outlined.KeyboardArrowLeft, stringResource(Res.string.page_prev), onPrev, Modifier.testTag("$tag-prev"), enabled = page.hasPrev && !page.loading)
        Text(rangeText(page.firstIndex, page.lastIndex, page.knownTotal), Modifier.testTag("$tag-range"), style = MaterialTheme.typography.labelMedium, color = Brand.TextDim)
        SmallIconButton(Icons.AutoMirrored.Outlined.KeyboardArrowRight, stringResource(Res.string.page_next), onNext, Modifier.testTag("$tag-next"), enabled = page.nextCursor != null && !page.loading)
    }
}

@Composable
private fun CheckpointsTable(
    list: PagedList<Checkpoint>,
    page: PagedList.State<Checkpoint>,
    run: Run,
    onTry: (Checkpoint) -> Unit,
    onFork: (Checkpoint) -> Unit,
    onPromote: (Checkpoint) -> Unit,
    onExport: (Checkpoint) -> Unit,
) {
    val platform = LocalPlatform.current
    val initialLabel = stringResource(Res.string.checkpoint_initial)
    val lm = run.architecture.task == Task.CausalLm
    Panel(Modifier.fillMaxWidth().testTag("checkpoints")) {
        SectionHeader(stringResource(Res.string.checkpoints_title), subtitle = stringResource(Res.string.checkpoints_note)) {
            NewItemsBanner(page.newCount, { list.refresh() }, tag = "checkpoints-new")
            Spacer(Modifier.width(8.dp))
            SortMenu(
                listOf("-round" to stringResource(Res.string.sort_newest), "round" to stringResource(Res.string.sort_oldest), "-score" to stringResource(Res.string.sort_score)),
                page.query.sort, { list.setSort(it) }, tag = "checkpoints-sort",
            )
        }
        Spacer(Modifier.height(8.dp))
        if (page.items.isEmpty()) {
            ListStatus(page, { list.refresh() }) { Text(stringResource(Res.string.checkpoints_none), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim) }
            return@Panel
        }
        page.items.forEach { c ->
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
                Mono(
                    (if (lm) c.eval?.perplexity?.let { "ppl " + Fmt.num(it) } else (c.eval?.accuracy ?: c.eval?.neighborAccuracy)?.let { Fmt.pct(it, 1) }) ?: "",
                    Modifier.width(90.dp), color = Brand.Good, size = 11.5f,
                )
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
        ListFooter(page, { list.loadMore() }, tag = "checkpoints-more")
    }
}

/** How the control starts [Run.error] while the chosen members cannot train the run. */
private const val WAITING_PREFIX = "waiting for members that can train this run:"
