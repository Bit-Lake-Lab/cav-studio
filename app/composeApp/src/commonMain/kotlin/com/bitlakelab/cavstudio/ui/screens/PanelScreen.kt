package com.bitlakelab.cavstudio.ui.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.Bolt
import androidx.compose.material.icons.outlined.Dns
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.ModelTraining
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.bitlakelab.cavstudio.app.LocalPlatform
import com.bitlakelab.cavstudio.data.Activity
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.domain.Fmt
import com.bitlakelab.cavstudio.domain.Insights
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.RoundRecord
import com.bitlakelab.cavstudio.model.Run
import com.bitlakelab.cavstudio.model.SystemSample
import com.bitlakelab.cavstudio.resources.*
import com.bitlakelab.cavstudio.ui.LocalNow
import com.bitlakelab.cavstudio.ui.ScreenHeader
import com.bitlakelab.cavstudio.ui.Screen
import com.bitlakelab.cavstudio.ui.UiState
import com.bitlakelab.cavstudio.ui.charts.Sparkline
import com.bitlakelab.cavstudio.ui.color
import com.bitlakelab.cavstudio.ui.components.Caption
import com.bitlakelab.cavstudio.ui.components.CopyBox
import com.bitlakelab.cavstudio.ui.components.Dot
import com.bitlakelab.cavstudio.ui.components.EmptyState
import com.bitlakelab.cavstudio.ui.components.Mono
import com.bitlakelab.cavstudio.ui.components.Panel
import com.bitlakelab.cavstudio.ui.components.PrimaryButton
import com.bitlakelab.cavstudio.ui.components.ProgressBar
import com.bitlakelab.cavstudio.ui.components.SecondaryButton
import com.bitlakelab.cavstudio.ui.components.SectionHeader
import com.bitlakelab.cavstudio.ui.components.StatTile
import com.bitlakelab.cavstudio.ui.components.StateChip
import com.bitlakelab.cavstudio.ui.label
import com.bitlakelab.cavstudio.ui.theme.Brand
import org.jetbrains.compose.resources.stringResource

@Composable
fun PanelScreen(studio: Studio, ui: UiState) {
    val nodes by studio.fleet.nodes.collectAsState()
    val system by studio.fleet.system.collectAsState()
    val runs by studio.runs.runs.collectAsState()
    val rounds by studio.runs.rounds.collectAsState()
    val liveStep by studio.runs.liveStep.collectAsState()
    val activity by studio.activity.collectAsState()
    val status by studio.status.collectAsState()
    val now = LocalNow.current

    val live = nodes.filter { it.state != NodeState.Revoked }
    val online = live.count { it.state == NodeState.Online || it.state == NodeState.Busy || it.state == NodeState.Draining }
    val busy = live.count { it.state == NodeState.Busy }
    val active = runs.filter { it.state.active }
    val gflops = live.filter { it.state != NodeState.Offline }.sumOf { it.calibration?.cpuGflops ?: 0.0 }

    Column(Modifier.fillMaxSize()) {
        ScreenHeader(stringResource(Res.string.nav_panel), stringResource(Res.string.panel_subtitle)) {
            SecondaryButton(stringResource(Res.string.instances_add), { ui.enrollDialog = true; ui.section(Screen.Instances) }, icon = Icons.Outlined.Add)
            PrimaryButton(stringResource(Res.string.runs_new), { ui.openWizard() }, icon = Icons.Outlined.ModelTraining)
        }
        Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(start = 28.dp, end = 28.dp, bottom = 28.dp), verticalArrangement = Arrangement.spacedBy(18.dp)) {
            Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
                StatTile(stringResource(Res.string.panel_online), "$online / ${live.size}", Modifier.weight(1f), stringResource(Res.string.panel_online_note), Brand.Good, Icons.Outlined.Dns)
                StatTile(stringResource(Res.string.panel_busy), busy.toString(), Modifier.weight(1f), stringResource(Res.string.panel_busy_note), Brand.Info, Icons.Outlined.Memory)
                StatTile(stringResource(Res.string.panel_active_runs), active.size.toString(), Modifier.weight(1f), stringResource(Res.string.panel_runs_total, runs.size.toString()), Brand.Accent, Icons.Outlined.ModelTraining)
                StatTile(stringResource(Res.string.panel_capacity), Fmt.num(gflops) + " GFLOPS", Modifier.weight(1f), stringResource(Res.string.panel_capacity_note), Brand.Cyan, Icons.Outlined.Bolt)
            }
            Row(horizontalArrangement = Arrangement.spacedBy(18.dp)) {
                Column(Modifier.weight(1.65f), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    SectionHeader(stringResource(Res.string.panel_active_title))
                    if (active.isEmpty()) {
                        Panel(Modifier.fillMaxWidth()) {
                            EmptyState(Icons.Outlined.ModelTraining, stringResource(Res.string.panel_no_runs), stringResource(Res.string.panel_no_runs_body), Modifier.fillMaxWidth()) {
                                PrimaryButton(stringResource(Res.string.runs_new), { ui.openWizard() })
                            }
                        }
                    }
                    active.forEach { run -> RunProgressCard(run, rounds[run.id].orEmpty(), liveStep[run.id], now, nodes) { ui.go(Screen.RunDetail(run.id)) } }
                    val recent = runs.filter { !it.state.active }.take(4)
                    if (recent.isNotEmpty()) {
                        Spacer(Modifier.height(4.dp))
                        SectionHeader(stringResource(Res.string.panel_recent_title))
                        Panel(Modifier.fillMaxWidth(), padding = androidx.compose.foundation.layout.PaddingValues(vertical = 6.dp)) {
                            recent.forEach { run -> RecentRunRow(run) { ui.go(Screen.RunDetail(run.id)) } }
                        }
                    }
                }
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    SectionHeader(stringResource(Res.string.panel_fleet_title))
                    Panel(Modifier.fillMaxWidth()) {
                        if (live.isEmpty()) {
                            Text(stringResource(Res.string.panel_no_nodes), style = MaterialTheme.typography.bodyMedium, color = Brand.TextDim)
                            Spacer(Modifier.height(10.dp))
                            status?.serverUrls?.firstOrNull()?.let { CopyBox(it, label = stringResource(Res.string.panel_agent_address)) }
                        }
                        live.forEachIndexed { i, node ->
                            if (i > 0) Spacer(Modifier.height(10.dp))
                            FleetRow(node, system[node.id].orEmpty(), runs)
                        }
                    }
                    SectionHeader(stringResource(Res.string.panel_activity_title))
                    Panel(Modifier.fillMaxWidth().testTag("activity")) {
                        if (activity.isEmpty()) Text(stringResource(Res.string.panel_no_activity), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
                        activity.take(14).forEach { ActivityRow(it) }
                    }
                }
            }
        }
    }
}

@Composable
fun RunProgressCard(run: Run, rounds: List<RoundRecord>, liveStep: Long?, now: Long, nodes: List<Node>, onClick: () -> Unit) {
    val progress = Insights.progress(run, rounds, liveStep, now)
    Panel(Modifier.fillMaxWidth().testTag("run-card-${run.id}"), onClick = onClick) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(run.name, style = MaterialTheme.typography.titleMedium, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text(
                    "${run.architecture.name} · ${Fmt.shortId(run.datasetVersion)}" + (run.params?.let { " · " + Fmt.compact(it.toDouble()) + " params" } ?: ""),
                    style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, maxLines = 1,
                )
            }
            StateChip(run.state.label(), run.state.color)
        }
        Spacer(Modifier.height(12.dp))
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(stringResource(Res.string.run_round_of, progress.done.toString(), progress.total.toString()), style = MaterialTheme.typography.labelLarge, color = Brand.Text)
            Spacer(Modifier.weight(1f))
            Text(
                progress.etaMs?.let { stringResource(Res.string.run_eta, Fmt.duration(it)) } ?: Fmt.pct(progress.fraction),
                style = MaterialTheme.typography.labelMedium, color = Brand.TextDim,
            )
        }
        Spacer(Modifier.height(6.dp))
        ProgressBar(progress.fraction, Modifier.fillMaxWidth())
        Spacer(Modifier.height(12.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(22.dp), verticalAlignment = Alignment.CenterVertically) {
            val eval = run.lastEval
            Metric(stringResource(Res.string.metric_holdout_loss), eval?.holdoutLoss?.let { Fmt.fixed(it, 4) } ?: "—")
            eval?.neighborAccuracy?.let { Metric(stringResource(Res.string.metric_neighbor_acc), Fmt.pct(it, 1)) }
            eval?.accuracy?.let { Metric(stringResource(Res.string.metric_accuracy), Fmt.pct(it, 1)) }
            Spacer(Modifier.weight(1f))
            val members = run.members.filter { it.leftRound == null && it.pending != com.bitlakelab.cavstudio.model.Pending.Join }
            Row(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalAlignment = Alignment.CenterVertically) {
                members.take(8).forEach { m -> Dot(nodes.firstOrNull { it.id == m.nodeId }?.state?.color ?: Brand.Idle) }
                Spacer(Modifier.width(4.dp))
                Text(stringResource(Res.string.run_members_count, members.size.toString()), style = MaterialTheme.typography.labelMedium, color = Brand.TextDim)
            }
        }
    }
}

@Composable
private fun Metric(label: String, value: String) {
    Column {
        Caption(label)
        Mono(value, color = Brand.Text, size = 13f)
    }
}

@Composable
private fun RecentRunRow(run: Run, onClick: () -> Unit) {
    Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        Dot(run.state.color)
        Spacer(Modifier.width(10.dp))
        Text(run.name, Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
        Text(run.state.label(), style = MaterialTheme.typography.labelMedium, color = run.state.color)
        Spacer(Modifier.width(14.dp))
        Mono(run.best?.holdoutLoss?.let { Fmt.fixed(it, 4) } ?: "—", color = Brand.TextDim, size = 12f)
        Spacer(Modifier.width(8.dp))
        SecondaryButton(stringResource(Res.string.action_open), onClick)
    }
}

@Composable
private fun FleetRow(node: Node, samples: List<SystemSample>, runs: List<Run>) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Dot(node.state.color)
        Spacer(Modifier.width(9.dp))
        Column(Modifier.weight(1f)) {
            Text(node.name, style = MaterialTheme.typography.labelLarge, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
            val work = node.work?.let { w -> runs.firstOrNull { it.id == w.runId }?.name?.let { n -> stringResource(Res.string.node_working_on, (w.round + 1).toString(), n) } }
            Text(work ?: node.state.label(), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
        Sparkline(samples.map { it.cpuPct }, node.state.color, Modifier.width(84.dp).height(26.dp), maxValue = 100f)
        Spacer(Modifier.width(8.dp))
        Mono(node.system?.cpuPct?.let { Fmt.fixed(it.toDouble(), 0) + "%" } ?: "—", color = Brand.TextDim, size = 11.5f, modifier = Modifier.width(38.dp))
    }
}

@Composable
fun ActivityRow(entry: Activity) {
    val platform = LocalPlatform.current
    val (color, text) = when (entry) {
        is Activity.NodeJoined -> Brand.Good to stringResource(Res.string.activity_node_joined, entry.name)
        is Activity.NodeStateChanged -> entry.state.color to stringResource(Res.string.activity_node_state, entry.name, entry.state.label())
        is Activity.NodeRemoved -> Brand.Bad to stringResource(Res.string.activity_node_removed, entry.name)
        is Activity.RunStateChanged -> entry.state.color to stringResource(Res.string.activity_run_state, entry.name, entry.state.label())
        is Activity.RoundDone -> Brand.Accent to stringResource(
            Res.string.activity_round_done, entry.number.toString(), entry.total.toString(), entry.runName, Fmt.duration(entry.durationMs), entry.members.toString(),
        ) + (entry.holdoutLoss?.let { " · held-out " + Fmt.fixed(it, 4) } ?: "")
        is Activity.CodeUsed -> Brand.Cyan to stringResource(Res.string.activity_code_used, entry.nodeName ?: entry.nodeId, entry.code)
    }
    Row(Modifier.fillMaxWidth().padding(vertical = 4.dp), verticalAlignment = Alignment.Top) {
        Mono(Fmt.timeOfDay(entry.t, platform.utcOffsetMs(entry.t)), color = Brand.TextFaint, size = 11f, modifier = Modifier.width(62.dp).padding(top = 1.dp))
        Dot(color, 6.dp, Modifier.padding(top = 6.dp))
        Spacer(Modifier.width(8.dp))
        Text(text, style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
    }
}
