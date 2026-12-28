package com.bitlakelab.cavstudio.ui.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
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
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.app.LocalPlatform
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.domain.Capacity
import com.bitlakelab.cavstudio.domain.Fmt
import com.bitlakelab.cavstudio.domain.Insights
import com.bitlakelab.cavstudio.model.ActivityItem
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.RoundRecord
import com.bitlakelab.cavstudio.model.Run
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.model.SystemSample
import com.bitlakelab.cavstudio.resources.*
import com.bitlakelab.cavstudio.ui.LocalNow
import com.bitlakelab.cavstudio.ui.Screen
import com.bitlakelab.cavstudio.ui.ScreenHeader
import com.bitlakelab.cavstudio.ui.UiState
import com.bitlakelab.cavstudio.ui.charts.Sparkline
import com.bitlakelab.cavstudio.ui.color
import com.bitlakelab.cavstudio.ui.components.Caption
import com.bitlakelab.cavstudio.ui.components.CopyBox
import com.bitlakelab.cavstudio.ui.components.Dot
import com.bitlakelab.cavstudio.ui.components.EmptyState
import com.bitlakelab.cavstudio.ui.components.ListFooter
import com.bitlakelab.cavstudio.ui.components.ListStatus
import com.bitlakelab.cavstudio.ui.components.LoadMoreTrigger
import com.bitlakelab.cavstudio.ui.components.Mono
import com.bitlakelab.cavstudio.ui.components.NewItemsBanner
import com.bitlakelab.cavstudio.ui.components.OnEvents
import com.bitlakelab.cavstudio.ui.components.Panel
import com.bitlakelab.cavstudio.ui.components.PrimaryButton
import com.bitlakelab.cavstudio.ui.components.ProgressBar
import com.bitlakelab.cavstudio.ui.components.SecondaryButton
import com.bitlakelab.cavstudio.ui.components.SectionHeader
import com.bitlakelab.cavstudio.ui.components.StatTile
import com.bitlakelab.cavstudio.ui.components.StateChip
import com.bitlakelab.cavstudio.ui.components.collect
import com.bitlakelab.cavstudio.ui.components.rememberPagedList
import com.bitlakelab.cavstudio.ui.label
import com.bitlakelab.cavstudio.ui.memberCount
import com.bitlakelab.cavstudio.ui.theme.Brand
import kotlinx.coroutines.awaitCancellation
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import org.jetbrains.compose.resources.stringResource

@Composable
fun PanelScreen(studio: Studio, ui: UiState) {
    val system by studio.fleet.system.collectAsState()
    val knownNodes by studio.fleet.known.rows.collectAsState()
    val knownRuns by studio.runs.known.rows.collectAsState()
    val rounds by studio.runs.rounds.collectAsState()
    val liveStep by studio.runs.liveStep.collectAsState()
    val status by studio.status.collectAsState()
    val now = LocalNow.current

    // small pages, never whole lists: counts come from the pages' totals
    val active = rememberPagedList<Run>(
        studio = studio, initial = ListQuery(filters = mapOf("state" to listOf("running", "queued", "paused")), sort = "-updated", limit = 6), key = { it.id },
    ) { q -> studio.api.runs(q).also { studio.runs.seen(it.items) } }
    val recent = rememberPagedList<Run>(
        studio = studio, initial = ListQuery(filters = mapOf("state" to listOf("completed", "failed", "stopped")), sort = "-updated", limit = 4), key = { it.id },
    ) { q -> studio.api.runs(q).also { studio.runs.seen(it.items) } }
    val fleet = rememberPagedList<Node>(
        studio = studio, initial = ListQuery(filters = mapOf("state" to FLEET_STATES), sort = "-gflops", limit = 50), key = { it.id },
    ) { q -> studio.api.nodes(q).also { studio.fleet.seen(it.items) } }
    val busy = rememberPagedList<Node>(studio = studio, initial = ListQuery(filters = mapOf("state" to listOf("busy")), limit = 1), key = { it.id }) { q -> studio.api.nodes(q) }
    // the fleet's size: a revoked node is no longer part of it
    val allNodes = rememberPagedList<Node>(studio = studio, initial = ListQuery(filters = mapOf("state" to COUNTED_STATES), limit = 1), key = { it.id }) { q -> studio.api.nodes(q) }
    val allRuns = rememberPagedList<Run>(studio = studio, initial = ListQuery(limit = 1), key = { it.id }) { q -> studio.api.runs(q) }
    val activity = rememberPagedList<ActivityItem>(studio = studio, initial = ListQuery(limit = 30), key = { it.seq.toString() }, maxLoaded = 300) { q ->
        studio.api.activity(q)
    }
    val activePage by active.collect()
    val recentPage by recent.collect()
    val fleetPage by fleet.collect()
    val busyPage by busy.collect()
    val nodesPage by allNodes.collect()
    val runsPage by allRuns.collect()
    val feed by activity.collect()

    OnEvents(studio, active) { e ->
        when (e) {
            is Event.RunUpdated -> {
                // a run that changed state moves between the two lists: read them again
                val wasActive = active.items.any { it.id == e.run.id }
                if (wasActive != e.run.state.active || recent.items.any { it.id == e.run.id } == e.run.state.active) {
                    active.refresh(); recent.refresh(); allRuns.refresh()
                } else {
                    active.patch(e.run); recent.patch(e.run)
                }
            }
            is Event.NodeUpdated -> {
                // the fleet card is a short top list, not a feed: a node it lacks is read in (and
                // counted), one that went offline or was revoked leaves it
                when {
                    e.node.state.wire !in FLEET_STATES -> fleet.remove(e.node.id)
                    !fleet.patch(e.node) -> { fleet.refreshSoon(); allNodes.refreshSoon() }
                }
                if (e.node.state == NodeState.Revoked) allNodes.refreshSoon()
                busy.refresh()
            }
            is Event.NodeRemoved -> fleet.remove(e.nodeId)
            is Event.Activity -> activity.offer(e.item)
            else -> Unit
        }
    }
    // the active cards need their latest rounds (ETA) and their members' names
    for (run in activePage.items) key(run.id) { WatchRun(studio, run.id, charts = false, rounds = 10) }
    LaunchedEffect(activePage.items) { studio.fleet.known.ensure(activePage.items.flatMap { r -> r.members.map { it.nodeId } }.take(64)) }
    LaunchedEffect(fleetPage.items) { studio.runs.known.ensure(fleetPage.items.mapNotNull { it.work?.runId }) }

    val shownFleet = fleetPage.items.take(FLEET_ROWS)
    val capacity = Capacity.of(fleetPage.items)

    Column(Modifier.fillMaxSize()) {
        ScreenHeader(stringResource(Res.string.nav_panel), stringResource(Res.string.panel_subtitle)) {
            SecondaryButton(stringResource(Res.string.instances_add), { ui.enrollDialog = true; ui.section(Screen.Instances) }, icon = Icons.Outlined.Add)
            PrimaryButton(stringResource(Res.string.runs_new), { ui.openWizard() }, icon = Icons.Outlined.ModelTraining)
        }
        Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(start = 28.dp, end = 28.dp, bottom = 28.dp), verticalArrangement = Arrangement.spacedBy(18.dp)) {
            Row(Modifier.height(IntrinsicSize.Min), horizontalArrangement = Arrangement.spacedBy(14.dp)) {
                val online = status?.nodesOnline
                val tile = Modifier.weight(1f).fillMaxHeight()
                StatTile(
                    stringResource(Res.string.panel_online),
                    "${online ?: "—"} / ${countText(nodesPage.total, nodesPage.items.isNotEmpty())}",
                    tile.testTag("panel-online"), stringResource(Res.string.panel_online_note), Brand.Good, Icons.Outlined.Dns,
                )
                StatTile(stringResource(Res.string.panel_busy), countText(busyPage.total, busyPage.items.isNotEmpty()), tile, stringResource(Res.string.panel_busy_note), Brand.Info, Icons.Outlined.Memory)
                StatTile(
                    stringResource(Res.string.panel_active_runs), (status?.runsActive ?: activePage.items.size).toString(), tile,
                    stringResource(Res.string.panel_runs_total, countText(runsPage.total, runsPage.items.isNotEmpty())), Brand.Accent, Icons.Outlined.ModelTraining,
                )
                StatTile(
                    stringResource(Res.string.panel_capacity), Fmt.num(capacity.cpuGflops) + " GFLOPS", tile.testTag("panel-capacity"),
                    if (fleetPage.hasMore) stringResource(Res.string.panel_capacity_top, fleetPage.items.size.toString()) else stringResource(Res.string.panel_capacity_note),
                    Brand.Cyan, Icons.Outlined.Bolt,
                    content = if (capacity.gpuNodes > 0) ({ CapacityFigures(capacity) }) else null,
                )
            }
            Row(horizontalArrangement = Arrangement.spacedBy(18.dp)) {
                Column(Modifier.weight(1.65f), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    SectionHeader(stringResource(Res.string.panel_active_title)) {
                        if (activePage.hasMore) SecondaryButton(stringResource(Res.string.panel_see_all), { ui.section(Screen.Runs) })
                    }
                    if (activePage.items.isEmpty()) {
                        ListStatus(activePage, { active.refresh() }) {
                            Panel(Modifier.fillMaxWidth()) {
                                EmptyState(Icons.Outlined.ModelTraining, stringResource(Res.string.panel_no_runs), stringResource(Res.string.panel_no_runs_body), Modifier.fillMaxWidth()) {
                                    PrimaryButton(stringResource(Res.string.runs_new), { ui.openWizard() })
                                }
                            }
                        }
                    }
                    activePage.items.forEach { run ->
                        val current = knownRuns[run.id] ?: run
                        RunProgressCard(current, rounds[run.id].orEmpty(), liveStep[run.id], now, knownNodes) { ui.go(Screen.RunDetail(run.id)) }
                    }
                    if (recentPage.items.isNotEmpty()) {
                        Spacer(Modifier.height(4.dp))
                        SectionHeader(stringResource(Res.string.panel_recent_title))
                        Panel(Modifier.fillMaxWidth(), padding = androidx.compose.foundation.layout.PaddingValues(vertical = 6.dp)) {
                            recentPage.items.forEach { run -> RecentRunRow(run) { ui.go(Screen.RunDetail(run.id)) } }
                        }
                    }
                }
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    SectionHeader(stringResource(Res.string.panel_fleet_title)) {
                        if (fleetPage.items.size > FLEET_ROWS || fleetPage.hasMore) SecondaryButton(stringResource(Res.string.panel_see_all), { ui.section(Screen.Instances) })
                    }
                    Panel(Modifier.fillMaxWidth().testTag("fleet")) {
                        if (fleetPage.loaded && shownFleet.isEmpty()) {
                            Text(stringResource(Res.string.panel_no_nodes), style = MaterialTheme.typography.bodyMedium, color = Brand.TextDim)
                            Spacer(Modifier.height(10.dp))
                            status?.serverUrls?.firstOrNull()?.let { CopyBox(it, label = stringResource(Res.string.panel_agent_address)) }
                        }
                        shownFleet.forEachIndexed { i, node ->
                            LaunchedEffect(node.id) { studio.fleet.loadSystem(listOf(node.id)) }
                            if (i > 0) Spacer(Modifier.height(10.dp))
                            FleetRow(node, system[node.id].orEmpty(), node.work?.runId?.let { knownRuns[it]?.name })
                        }
                    }
                    SectionHeader(stringResource(Res.string.panel_activity_title)) {
                        NewItemsBanner(feed.newCount, { activity.refresh() }, tag = "activity-new")
                    }
                    Panel(Modifier.fillMaxWidth().height(440.dp).testTag("activity")) {
                        if (feed.items.isEmpty()) {
                            ListStatus(feed, { activity.refresh() }) {
                                Text(stringResource(Res.string.panel_no_activity), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
                            }
                        }
                        LazyColumn(Modifier.fillMaxSize()) {
                            items(feed.items, key = { it.seq }) { ActivityRow(it) }
                            item {
                                if (feed.hasMore) LoadMoreTrigger(activity)
                                if (feed.loadingMore || feed.capped) ListFooter(feed, { activity.loadMore() }, tag = "activity-more")
                            }
                        }
                    }
                }
            }
        }
    }
}

private const val FLEET_ROWS = 8

/** The nodes of the fleet card and of the capacity: those at work or ready for it. */
private val FLEET_STATES = listOf("online", "busy", "draining")

/** The nodes the fleet counts: all but the revoked ones. */
private val COUNTED_STATES = listOf("online", "busy", "draining", "offline")

/** How many times in a row a round may fall short before the run fails (`coord::MAX_FAILED_ATTEMPTS`). */
private const val ROUND_TRIES = 3

/**
 * CPU and accelerator capacity side by side, each in its own unit (named above the figure, so the
 * pair fits a tile at the window's smallest width): CPU GFLOPS from the nodes' calibration, GPU
 * TFLOPS from the device each node trains on (see [Capacity]).
 */
@Composable
private fun CapacityFigures(capacity: Capacity) {
    Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
        CapacityFigure(stringResource(Res.string.panel_capacity_cpu), Fmt.num(capacity.cpuGflops), "capacity-cpu")
        CapacityFigure(stringResource(Res.string.panel_capacity_gpu), Fmt.num(capacity.gpuTflops), "capacity-gpu")
    }
}

@Composable
private fun CapacityFigure(unit: String, value: String, tag: String) {
    Column(Modifier.testTag(tag)) {
        Text(unit, style = MaterialTheme.typography.labelSmall, color = Brand.TextFaint, maxLines = 1)
        Text(value, style = MaterialTheme.typography.headlineMedium, color = Brand.Text, maxLines = 1)
    }
}

/** Keeps [runId]'s rounds (and charts) loaded and current while in the composition. */
@Composable
fun WatchRun(studio: Studio, runId: String, charts: Boolean = true, rounds: Int = com.bitlakelab.cavstudio.data.RunsRepository.ROUNDS_KEPT) {
    LaunchedEffect(studio, runId, charts) {
        try {
            studio.runs.watch(runId, charts, rounds)
            awaitCancellation()
        } finally {
            studio.runs.unwatch(runId)
        }
    }
}

/** A count from a page total: the number, "many" when the control cannot count, 0 when empty. */
@Composable
private fun countText(total: Long?, any: Boolean): String = when {
    total != null -> Fmt.int(total)
    any -> stringResource(Res.string.panel_many)
    else -> "0"
}

@Composable
fun RunProgressCard(run: Run, rounds: List<RoundRecord>, liveStep: Long?, now: Long, nodes: Map<String, Node>, onClick: () -> Unit) {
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
            eval?.perplexity?.let { Metric(stringResource(Res.string.metric_perplexity), Fmt.num(it)) }
            Spacer(Modifier.weight(1f))
            val members = run.members.filter { it.leftRound == null && it.pending != com.bitlakelab.cavstudio.model.Pending.Join }
            Row(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalAlignment = Alignment.CenterVertically) {
                members.take(8).forEach { m -> Dot(nodes[m.nodeId]?.state?.color ?: Brand.Idle) }
                Spacer(Modifier.width(4.dp))
                Text(memberCount(members.size), style = MaterialTheme.typography.labelMedium, color = Brand.TextDim)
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
        Mono(run.best?.let { Fmt.bestEval(it, run.recipe.selection) } ?: "—", color = Brand.TextDim, size = 12f)
        Spacer(Modifier.width(8.dp))
        SecondaryButton(stringResource(Res.string.action_open), onClick)
    }
}

@Composable
private fun FleetRow(node: Node, samples: List<SystemSample>, runName: String?) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Dot(node.state.color)
        Spacer(Modifier.width(9.dp))
        Column(Modifier.weight(1f)) {
            Text(node.name, style = MaterialTheme.typography.labelLarge, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
            val work = node.work?.let { w -> stringResource(Res.string.node_working_on, w.round.toString(), runName ?: w.runId) }
            Text(work ?: node.state.label(), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
        Sparkline(samples.map { it.cpuPct }, node.state.color, Modifier.width(84.dp).height(26.dp), maxValue = 100f)
        Spacer(Modifier.width(8.dp))
        Mono(node.system?.cpuPct?.let { Fmt.fixed(it.toDouble(), 0) + "%" } ?: "—", color = Brand.TextDim, size = 11.5f, modifier = Modifier.width(38.dp))
    }
}

/** A line of the activity feed, written in the app's language from its kind and values. */
@Composable
fun ActivityRow(item: ActivityItem) {
    val platform = LocalPlatform.current
    val run = item.runName ?: item.runId.orEmpty()
    val node = item.nodeName ?: item.nodeId.orEmpty()
    val data = item.data as? JsonObject
    fun str(key: String) = (data?.get(key) as? JsonPrimitive)?.contentOrNull
    fun num(key: String) = (data?.get(key) as? JsonPrimitive)?.doubleOrNull
    val nodeState = str("state")?.let { s -> NodeState.entries.firstOrNull { it.wire == s } }
    val runState = str("state")?.let { s -> RunState.entries.firstOrNull { it.name.lowercase() == s } }
    val (color, text) = when (item.kind) {
        "node_enrolled" -> Brand.Good to stringResource(Res.string.activity_node_joined, node)
        "node_state" -> (nodeState?.color ?: Brand.Idle) to stringResource(Res.string.activity_node_state, node, nodeState?.label() ?: str("state").orEmpty())
        "node_revoked" -> Brand.Bad to stringResource(Res.string.activity_node_revoked, node)
        "run_created" -> Brand.Accent to stringResource(Res.string.activity_run_created, run)
        "run_state" -> (runState?.color ?: Brand.Idle) to stringResource(Res.string.activity_run_state, run, runState?.label() ?: str("state").orEmpty())
        "round_completed" -> Brand.Accent to stringResource(
            Res.string.activity_round_completed, num("round")?.toLong()?.toString() ?: "?", run, num("duration_ms")?.let { Fmt.duration(it.toLong()) } ?: "—",
        ) + (num("holdout_loss")?.let { " · held-out " + Fmt.fixed(it, 4) } ?: "") + (num("perplexity")?.let { " · ppl " + Fmt.num(it) } ?: "")
        "round_short" -> {
            val round = num("round")?.toLong()?.toString() ?: "?"
            val usable = num("usable")?.toLong() ?: 0
            val quorum = num("quorum")?.toLong() ?: 1
            // under the quorum, or enough for it but too few for a trimmed mean
            val count = if (usable < quorum) {
                stringResource(Res.string.activity_round_short_quorum, usable.toString(), quorum.toString())
            } else {
                stringResource(Res.string.activity_round_short_trim, usable.toString())
            }
            val attempt = num("attempt")?.toLong()?.toString() ?: "?"
            if ((data?.get("retrying") as? JsonPrimitive)?.booleanOrNull == true) {
                Brand.Warn to stringResource(Res.string.activity_round_short_retry, run, round, count, attempt, ROUND_TRIES.toString())
            } else {
                Brand.Bad to stringResource(Res.string.activity_round_short_failed, run, round, count, attempt)
            }
        }
        "member_joined" -> Brand.Good to stringResource(Res.string.activity_member_joined, node, run)
        "member_left" -> Brand.Idle to stringResource(Res.string.activity_member_left, node, run)
        "promoted" -> Brand.Good to stringResource(Res.string.activity_promoted, run, num("round")?.toLong()?.toString() ?: "?")
        "dataset_created" -> Brand.Cyan to stringResource(Res.string.activity_dataset_created, str("name") ?: str("dataset_name").orEmpty())
        "version_created" -> Brand.Cyan to stringResource(Res.string.activity_version_created, str("label").orEmpty(), str("dataset_name") ?: str("name").orEmpty())
        else -> Brand.Idle to listOf(item.kind, run, node).filter { it.isNotEmpty() }.joinToString(" · ")
    }
    Row(Modifier.fillMaxWidth().padding(vertical = 4.dp).testTag("activity-${item.seq}"), verticalAlignment = Alignment.Top) {
        Mono(Fmt.timeOfDay(item.t, platform.utcOffsetMs(item.t)), color = Brand.TextFaint, size = 11f, modifier = Modifier.width(62.dp).padding(top = 1.dp))
        Dot(color, 6.dp, Modifier.padding(top = 6.dp))
        Spacer(Modifier.width(8.dp))
        Text(text, style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
    }
}
