package com.bitlakelab.cavstudio.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.CheckCircle
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material.icons.outlined.Dns
import androidx.compose.material.icons.outlined.MoreVert
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.widthIn
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.Sell
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.model.DeviceKind
import com.bitlakelab.cavstudio.model.EngineKind
import com.bitlakelab.cavstudio.ui.components.FilterChips
import com.bitlakelab.cavstudio.ui.components.FormRow
import com.bitlakelab.cavstudio.ui.components.ListFilter
import com.bitlakelab.cavstudio.ui.components.ListFooter
import com.bitlakelab.cavstudio.ui.components.ListStatus
import com.bitlakelab.cavstudio.ui.components.LoadMoreTrigger
import com.bitlakelab.cavstudio.ui.components.NewItemsBanner
import com.bitlakelab.cavstudio.ui.components.OnEvents
import com.bitlakelab.cavstudio.ui.components.PickerDialog
import com.bitlakelab.cavstudio.ui.components.PickerRow
import com.bitlakelab.cavstudio.ui.components.SearchBar
import com.bitlakelab.cavstudio.ui.components.SortMenu
import com.bitlakelab.cavstudio.ui.components.collect
import com.bitlakelab.cavstudio.ui.components.rememberPagedList
import com.bitlakelab.cavstudio.domain.Fmt
import com.bitlakelab.cavstudio.model.CreateEnrollCode
import com.bitlakelab.cavstudio.model.EnrollCode
import com.bitlakelab.cavstudio.model.EnrollCodeCreated
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.SystemSample
import com.bitlakelab.cavstudio.resources.*
import com.bitlakelab.cavstudio.ui.LocalNotifier
import com.bitlakelab.cavstudio.ui.LocalNow
import com.bitlakelab.cavstudio.ui.ScreenHeader
import com.bitlakelab.cavstudio.ui.UiState
import com.bitlakelab.cavstudio.ui.charts.Sparkline
import com.bitlakelab.cavstudio.ui.color
import com.bitlakelab.cavstudio.ui.components.Caption
import com.bitlakelab.cavstudio.ui.components.ConfirmDialog
import com.bitlakelab.cavstudio.ui.components.CopyBox
import com.bitlakelab.cavstudio.ui.components.EmptyState
import com.bitlakelab.cavstudio.ui.components.Field
import com.bitlakelab.cavstudio.ui.components.InfoNote
import com.bitlakelab.cavstudio.ui.components.Mono
import com.bitlakelab.cavstudio.ui.components.NumberField
import com.bitlakelab.cavstudio.ui.components.Panel
import com.bitlakelab.cavstudio.ui.components.PrimaryButton
import com.bitlakelab.cavstudio.ui.components.SecondaryButton
import com.bitlakelab.cavstudio.ui.components.Select
import com.bitlakelab.cavstudio.ui.components.SmallIconButton
import com.bitlakelab.cavstudio.ui.components.StateChip
import com.bitlakelab.cavstudio.ui.components.StudioDialog
import com.bitlakelab.cavstudio.ui.components.Tag
import com.bitlakelab.cavstudio.ui.components.parseInt
import com.bitlakelab.cavstudio.ui.label
import com.bitlakelab.cavstudio.ui.theme.Brand
import com.bitlakelab.cavstudio.ui.theme.LocalMono
import org.jetbrains.compose.resources.stringResource

/** Sort keys of `GET /v1/nodes`. */
private val nodeSorts = listOf("name", "-last_seen", "-gflops", "-enrolled")

@Composable
fun InstancesScreen(studio: Studio, ui: UiState? = null) {
    val system by studio.fleet.system.collectAsState()
    val known by studio.runs.known.rows.collectAsState()
    val notifier = LocalNotifier.current
    val now = LocalNow.current
    var enrolling by remember { mutableStateOf(ui?.enrollDialog == true) }
    LaunchedEffect(ui?.enrollDialog) { if (ui?.enrollDialog == true) { enrolling = true; ui.enrollDialog = false } }
    var renaming by remember { mutableStateOf<Node?>(null) }
    var labeling by remember { mutableStateOf<Node?>(null) }
    var revoking by remember { mutableStateOf<Node?>(null) }
    var pickingLabels by remember { mutableStateOf(false) }

    val nodes = rememberPagedList<Node>(studio = studio, initial = ListQuery(sort = "name"), key = { it.id }) { q ->
        studio.api.nodes(q).also { studio.fleet.seen(it.items) }
    }
    val codes = rememberPagedList<EnrollCode>(studio = studio, initial = ListQuery(filters = mapOf("state" to listOf("active")), limit = 20), key = { it.prefix }) { q ->
        studio.api.enrollCodes(q)
    }
    val page by nodes.collect()
    val codePage by codes.collect()
    OnEvents(studio, nodes) { e ->
        when (e) {
            is Event.NodeUpdated -> nodes.offer(e.node)
            is Event.NodeRemoved -> nodes.remove(e.nodeId)
            is Event.EnrollCodeUsed -> codes.refresh()
            else -> Unit
        }
    }
    // name the runs the nodes work on
    LaunchedEffect(page.items) { studio.runs.known.ensure(page.items.mapNotNull { it.work?.runId }) }

    Column(Modifier.fillMaxSize()) {
        ScreenHeader(stringResource(Res.string.nav_instances), stringResource(Res.string.instances_subtitle)) {
            PrimaryButton(stringResource(Res.string.instances_add), { enrolling = true }, Modifier.testTag("add-instance"), icon = Icons.Outlined.Add)
        }
        // toolbar: search, sort, filters
        Column(Modifier.fillMaxWidth().padding(start = 28.dp, end = 28.dp, bottom = 12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                var q by remember { mutableStateOf(page.query.q) }
                SearchBar(q, { q = it; nodes.search(it) }, stringResource(Res.string.nodes_search), Modifier.weight(1f), tag = "nodes-search")
                SortMenu(
                    nodeSorts.map { it to nodeSortLabel(it) }, page.query.sort, { nodes.setSort(it) }, tag = "nodes-sort",
                )
                LabelFilterButton(page.query.filter("label"), { pickingLabels = true }, { nodes.setFilter("label", emptyList()) })
            }
            FilterChips(nodeFilters(), page.query, { k, v -> nodes.setFilter(k, v) }, tagPrefix = "nodes-filter")
            // outside the grid: a row inserted above the first visible card would be scrolled out of sight
            NewItemsBanner(page.newCount, { nodes.refresh() }, tag = "nodes-new")
        }
        LazyVerticalGrid(
            GridCells.Adaptive(360.dp),
            Modifier.fillMaxSize().testTag("nodes-grid"),
            contentPadding = PaddingValues(start = 28.dp, end = 28.dp, bottom = 28.dp),
            horizontalArrangement = Arrangement.spacedBy(14.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            if (codePage.items.isNotEmpty()) {
                item(span = { GridItemSpan(maxLineSpan) }) {
                    CodesPanel(codePage.items, now, codePage.hasMore, { codes.loadMore() }) { code -> notifier.launch { studio.fleet.deleteCode(code.prefix); codes.remove(code.prefix) } }
                }
            }
            if (page.items.isEmpty()) {
                item(span = { GridItemSpan(maxLineSpan) }) {
                    ListStatus(page, { nodes.refresh() }) {
                        Panel(Modifier.fillMaxWidth()) {
                            EmptyState(Icons.Outlined.Dns, stringResource(Res.string.instances_empty), stringResource(Res.string.instances_empty_body), Modifier.fillMaxWidth()) {
                                PrimaryButton(stringResource(Res.string.instances_add), { enrolling = true })
                            }
                        }
                    }
                }
            }
            items(page.items, key = { it.id }) { node ->
                LaunchedEffect(node.id) { studio.fleet.loadSystem(listOf(node.id)) }
                NodeCard(
                    node, system[node.id].orEmpty(), node.work?.runId?.let { known[it]?.name }, now,
                    onRename = { renaming = node },
                    onLabels = { labeling = node },
                    onDrain = { drain -> notifier.launch { studio.fleet.setDrain(node.id, drain) } },
                    onRevoke = { revoking = node },
                    onForget = { notifier.launch { studio.fleet.forget(node.id) } },
                )
            }
            item(span = { GridItemSpan(maxLineSpan) }) {
                if (page.hasMore) LoadMoreTrigger(nodes)
                ListFooter(page, { nodes.loadMore() }, tag = "nodes-more")
            }
        }
    }

    if (enrolling) EnrollDialog(studio) { enrolling = false; nodes.refresh(); codes.refresh() }
    if (pickingLabels) {
        PickerDialog<String>(
            title = stringResource(Res.string.label_picker_title),
            key = { it },
            load = { q -> studio.api.labels(q) },
            onDismiss = { pickingLabels = false },
            onPick = { nodes.setFilter("label", it) },
            row = { label, _ -> PickerRow(label) },
            tag = "label-picker",
            multi = true,
            selected = page.query.filter("label"),
            width = 460.dp,
            height = 520.dp,
        )
    }
    renaming?.let { node ->
        TextPromptDialog(stringResource(Res.string.node_rename), stringResource(Res.string.field_name), node.name, { renaming = null }) { name ->
            notifier.launch { studio.fleet.rename(node.id, name) }
        }
    }
    labeling?.let { node ->
        TextPromptDialog(stringResource(Res.string.node_labels), stringResource(Res.string.field_labels_hint), node.labels.joinToString(", "), { labeling = null }) { text ->
            notifier.launch { studio.fleet.setLabels(node.id, splitLabels(text)) }
        }
    }
    revoking?.let { node ->
        ConfirmDialog(
            stringResource(Res.string.node_revoke_title, node.name), stringResource(Res.string.node_revoke_body), stringResource(Res.string.node_revoke),
            onConfirm = { notifier.launch { studio.fleet.revoke(node.id) } }, onDismiss = { revoking = null }, danger = true,
        )
    }
}

@Composable
private fun nodeSortLabel(sort: String): String = stringResource(
    when (sort) {
        "-last_seen" -> Res.string.sort_last_seen
        "-gflops" -> Res.string.sort_gflops
        "-enrolled" -> Res.string.sort_enrolled
        else -> Res.string.sort_name
    },
)

@Composable
private fun nodeFilters(): List<ListFilter> = listOf(
    ListFilter("state", stringResource(Res.string.filter_state), NodeState.entries.map { it.wire to it.label() }),
    ListFilter("engine", stringResource(Res.string.filter_engine), listOf("native" to stringResource(Res.string.engine_native), "pytorch" to "PyTorch")),
    ListFilter("accelerator", "", listOf("true" to stringResource(Res.string.filter_accelerator)), multi = false),
    ListFilter("container", "", listOf("true" to stringResource(Res.string.filter_container)), multi = false),
)

/** The wire name of a node state (its filter value). */
val NodeState.wire: String get() = name.lowercase()

/** The label filter: labels can be many, so they are chosen in a picker. */
@Composable
private fun LabelFilterButton(labels: List<String>, onOpen: () -> Unit, onClear: () -> Unit) {
    Row(
        Modifier.height(40.dp).clip(RoundedCornerShape(9.dp)).background(if (labels.isEmpty()) Brand.Panel else Brand.Accent.copy(alpha = 0.14f))
            .border(1.dp, if (labels.isEmpty()) Brand.Border else Brand.Accent.copy(alpha = 0.6f), RoundedCornerShape(9.dp))
            .clickable(onClick = onOpen).testTag("nodes-labels").padding(horizontal = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(Icons.Outlined.Sell, null, Modifier.size(15.dp), tint = Brand.TextDim)
        Spacer(Modifier.width(6.dp))
        Text(
            if (labels.isEmpty()) stringResource(Res.string.filter_label) else labels.joinToString(", "),
            style = MaterialTheme.typography.labelLarge, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis,
            modifier = Modifier.widthIn(max = 180.dp),
        )
        if (labels.isNotEmpty()) {
            Spacer(Modifier.width(4.dp))
            Icon(Icons.Outlined.Close, null, Modifier.size(15.dp).clickable(onClick = onClear).testTag("nodes-labels-clear"), tint = Brand.TextDim)
        }
    }
}

fun splitLabels(text: String): List<String> = text.split(',', ' ').map { it.trim() }.filter { it.isNotEmpty() }.distinct()

@Composable
private fun CodesPanel(codes: List<EnrollCode>, now: Long, hasMore: Boolean, onMore: () -> Unit, onDelete: (EnrollCode) -> Unit) {
    Panel(Modifier.fillMaxWidth().testTag("codes")) {
        Caption(stringResource(Res.string.codes_active))
        Spacer(Modifier.height(8.dp))
        codes.forEach { code ->
            Row(Modifier.fillMaxWidth().padding(vertical = 3.dp), verticalAlignment = Alignment.CenterVertically) {
                Mono(code.code, color = Brand.Cyan, size = 13f, weight = FontWeight.Medium, modifier = Modifier.width(110.dp))
                Text(stringResource(Res.string.codes_uses, code.uses.toString(), code.maxUses.toString()), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, modifier = Modifier.width(90.dp))
                Text(
                    if (code.expiresAt > now) stringResource(Res.string.codes_expires_in, Fmt.clock(code.expiresAt - now)) else stringResource(Res.string.codes_expired),
                    style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, modifier = Modifier.width(150.dp),
                )
                Row(Modifier.weight(1f), horizontalArrangement = Arrangement.spacedBy(4.dp)) { code.labels.forEach { Tag(it) } }
                SmallIconButton(Icons.Outlined.Delete, stringResource(Res.string.action_delete), { onDelete(code) })
            }
        }
        if (hasMore) SecondaryButton(stringResource(Res.string.list_load_more), onMore, Modifier.testTag("codes-more"))
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun NodeCard(
    node: Node,
    samples: List<SystemSample>,
    runName: String?,
    now: Long,
    onRename: () -> Unit,
    onLabels: () -> Unit,
    onDrain: (Boolean) -> Unit,
    onRevoke: () -> Unit,
    onForget: () -> Unit,
) {
    var menu by remember { mutableStateOf(false) }
    val revoked = node.state == NodeState.Revoked
    Panel(Modifier.fillMaxWidth().testTag("node-${node.id}")) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(node.name, style = MaterialTheme.typography.titleMedium, color = if (revoked) Brand.TextFaint else Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text(
                    "${node.hardware.hostname} · ${node.hardware.os}/${node.hardware.arch}",
                    style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, maxLines = 1, overflow = TextOverflow.Ellipsis,
                )
            }
            StateChip(node.state.label(), node.state.color)
            Box {
                SmallIconButton(Icons.Outlined.MoreVert, stringResource(Res.string.action_more), { menu = true }, Modifier.testTag("node-menu-${node.id}"))
                DropdownMenu(menu, { menu = false }, Modifier.background(Brand.SurfaceHigh)) {
                    if (revoked) {
                        DropdownMenuItem({ Text(stringResource(Res.string.node_forget)) }, { menu = false; onForget() }, Modifier.testTag("node-forget"))
                        return@DropdownMenu
                    }
                    DropdownMenuItem({ Text(stringResource(Res.string.node_rename)) }, { menu = false; onRename() })
                    DropdownMenuItem({ Text(stringResource(Res.string.node_labels)) }, { menu = false; onLabels() })
                    if (node.state == NodeState.Draining) {
                        DropdownMenuItem({ Text(stringResource(Res.string.node_undrain)) }, { menu = false; onDrain(false) }, Modifier.testTag("node-undrain"))
                    } else {
                        DropdownMenuItem({ Text(stringResource(Res.string.node_drain)) }, { menu = false; onDrain(true) }, Modifier.testTag("node-drain"))
                    }
                    DropdownMenuItem({ Text(stringResource(Res.string.node_revoke), color = Brand.Bad) }, { menu = false; onRevoke() }, Modifier.testTag("node-revoke"))
                }
            }
        }
        val derived = derivedChips(node)
        val labels = visibleLabels(node)
        if (labels.isNotEmpty() || derived.isNotEmpty()) {
            Spacer(Modifier.height(8.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(5.dp), verticalArrangement = Arrangement.spacedBy(5.dp)) {
                derived.forEach { Tag(it, Modifier.testTag("chip-${node.id}-$it"), color = Brand.Cyan) }
                labels.forEach { Tag(it, Modifier.testTag("label-${node.id}-$it")) }
            }
        }
        Spacer(Modifier.height(12.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
            Fact(stringResource(Res.string.node_cpus), node.hardware.cpus.toString(), Modifier.weight(1f))
            Fact(stringResource(Res.string.node_memory), Fmt.bytes(node.hardware.memTotalBytes), Modifier.weight(1f))
            Fact(
                stringResource(Res.string.node_gpu),
                node.hardware.gpus.firstOrNull()?.let { g -> g.name + (g.memBytes?.let { " · " + Fmt.bytes(it) } ?: "") } ?: stringResource(Res.string.node_no_gpu),
                Modifier.weight(1.4f),
            )
        }
        Spacer(Modifier.height(10.dp))
        val cal = node.calibration
        Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
            Fact("GFLOPS", cal?.cpuGflops?.let { Fmt.num(it) } ?: "—", Modifier.weight(1f), Brand.Cyan)
            Fact("Mbps", cal?.downloadMbps?.let { Fmt.num(it) } ?: "—", Modifier.weight(1f))
            Fact(stringResource(Res.string.node_latency), cal?.latencyMs?.let { Fmt.num(it) + " ms" } ?: "—", Modifier.weight(1.4f))
        }
        EnginesBlock(node)
        Spacer(Modifier.height(12.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
            Usage("CPU", samples.map { it.cpuPct }, node.system?.cpuPct?.toDouble(), node.state.color, Modifier.weight(1f))
            Usage(
                stringResource(Res.string.node_memory),
                samples.map { if (it.memTotalBytes > 0) it.memUsedBytes * 100f / it.memTotalBytes else 0f },
                node.system?.let { if (it.memTotalBytes > 0) it.memUsedBytes * 100.0 / it.memTotalBytes else null },
                Brand.Violet.copy(red = 0.65f), Modifier.weight(1f),
            )
        }
        Spacer(Modifier.height(12.dp))
        Row(
            Modifier.fillMaxWidth().clip(RoundedCornerShape(8.dp)).background(Brand.Panel).border(1.dp, Brand.Border, RoundedCornerShape(8.dp)).padding(horizontal = 10.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            val work = node.work
            Text(
                if (work != null) stringResource(Res.string.node_working_on, work.round.toString(), runName ?: work.runId)
                else stringResource(if (node.state == NodeState.Offline) Res.string.node_offline_note else Res.string.node_idle),
                Modifier.weight(1f), style = MaterialTheme.typography.bodySmall, color = if (work != null) Brand.Info else Brand.TextDim,
                maxLines = 1, overflow = TextOverflow.Ellipsis,
            )
            Mono(stringResource(Res.string.node_seen_ago, Fmt.duration((now - node.lastSeen).coerceAtLeast(0))), color = Brand.TextFaint, size = 11f)
        }
    }
}

/** Chips the app derives from the hardware and engines: shown once, never repeated as labels. */
fun derivedChips(node: Node): List<String> = buildList {
    if (node.hardware.container) add("docker")
    if (node.engines.any { it.kind == EngineKind.Pytorch }) add("pytorch")
}

/** The node's labels without the ones a derived chip already shows. */
fun visibleLabels(node: Node): List<String> {
    val derived = derivedChips(node).map { it.lowercase() }.toSet()
    return node.labels.filter { it.lowercase() !in derived }.distinctBy { it.lowercase() }
}

/** Engines (native, PyTorch with its version) and accelerators with their measured TFLOPS. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun EnginesBlock(node: Node) {
    if (node.engines.isEmpty()) return
    Spacer(Modifier.height(10.dp))
    Caption(stringResource(Res.string.node_engines))
    Spacer(Modifier.height(4.dp))
    FlowRow(horizontalArrangement = Arrangement.spacedBy(5.dp), verticalArrangement = Arrangement.spacedBy(5.dp)) {
        node.engines.forEach { e ->
            Tag(
                // agents that list no engine get `native` from the control, without a version
                listOf(engineTitle(e.kind), e.version.substringAfter(' ').substringBefore('+').trim()).filter { it.isNotEmpty() }.joinToString(" · "),
                Modifier.testTag("engine-${node.id}-${e.kind.name.lowercase()}"),
                color = if (e.kind == EngineKind.Pytorch) Brand.Violet.copy(red = 0.7f, green = 0.55f) else Brand.TextDim,
            )
        }
    }
    val accelerators = node.engines.flatMap { it.devices }.filter { it.kind != DeviceKind.Cpu }.distinctBy { it.id }
    Spacer(Modifier.height(6.dp))
    if (accelerators.isEmpty()) {
        Text(stringResource(Res.string.node_no_accel), style = MaterialTheme.typography.bodySmall, color = Brand.TextFaint)
    } else {
        accelerators.forEach { d ->
            Row(Modifier.fillMaxWidth().padding(vertical = 1.dp).testTag("device-${node.id}-${d.id}"), verticalAlignment = Alignment.CenterVertically) {
                Text(d.kind.name.uppercase(), style = MaterialTheme.typography.labelSmall, color = Brand.Cyan, modifier = Modifier.width(44.dp))
                Text(
                    d.name + (d.memBytes?.let { " · " + Fmt.bytes(it) } ?: ""),
                    Modifier.weight(1f), style = MaterialTheme.typography.bodySmall, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis,
                )
                Mono(d.tflops?.let { Fmt.num(it) + " TFLOPS" } ?: "—", color = Brand.Cyan, size = 11.5f)
            }
        }
    }
}

@Composable
fun engineTitle(kind: EngineKind): String = when (kind) {
    EngineKind.Native -> stringResource(Res.string.engine_native)
    EngineKind.Pytorch -> "PyTorch"
}

@Composable
private fun Fact(label: String, value: String, modifier: Modifier = Modifier, color: androidx.compose.ui.graphics.Color = Brand.Text) {
    Column(modifier) {
        Caption(label)
        Spacer(Modifier.height(2.dp))
        Mono(value, color = color, size = 12.5f, maxLines = 1)
    }
}

@Composable
private fun Usage(label: String, values: List<Float>, current: Double?, color: androidx.compose.ui.graphics.Color, modifier: Modifier) {
    Column(modifier) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Caption(label, Modifier.weight(1f))
            Mono(current?.let { Fmt.fixed(it, 0) + " %" } ?: "—", color = Brand.Text, size = 11.5f)
        }
        Spacer(Modifier.height(4.dp))
        Sparkline(values, color, Modifier.fillMaxWidth().height(34.dp), maxValue = 100f)
    }
}

/** One text field and OK: rename, labels. */
@Composable
fun TextPromptDialog(title: String, label: String, initial: String, onDismiss: () -> Unit, onSubmit: (String) -> Unit) {
    var text by remember { mutableStateOf(initial) }
    StudioDialog(title, onDismiss, width = 440.dp, actions = {
        SecondaryButton(stringResource(Res.string.action_cancel), onDismiss)
        PrimaryButton(stringResource(Res.string.action_save), { onSubmit(text.trim()); onDismiss() }, Modifier.testTag("prompt-ok"), enabled = text.isNotBlank() || initial.isNotBlank())
    }) {
        Field(text, { text = it }, label, Modifier.fillMaxWidth().testTag("prompt-field"))
    }
}

private val ttlOptions = listOf(600L, 3_600L, 86_400L, 604_800L)

@Composable
private fun ttlLabel(secs: Long): String = when (secs) {
    600L -> stringResource(Res.string.ttl_10m)
    3_600L -> stringResource(Res.string.ttl_1h)
    86_400L -> stringResource(Res.string.ttl_24h)
    else -> stringResource(Res.string.ttl_7d)
}

/**
 * "Add an instance": choose labels, lifetime and uses, then show the code big with the commands
 * that use it, a countdown, and a confirmation when an agent joins with it.
 */
@Composable
fun EnrollDialog(studio: Studio, onDismiss: () -> Unit) {
    val notifier = LocalNotifier.current
    val now = LocalNow.current
    val nodes by studio.fleet.known.rows.collectAsState()
    var labels by remember { mutableStateOf("") }
    var ttl by remember { mutableStateOf(600L) }
    var maxUses by remember { mutableStateOf(1) }
    var created by remember { mutableStateOf<EnrollCodeCreated?>(null) }
    var busy by remember { mutableStateOf(false) }
    val joined = remember { mutableStateListOf<String>() }

    LaunchedEffect(created) {
        val code = created ?: return@LaunchedEffect
        studio.events.collect { e ->
            if (e is Event.EnrollCodeUsed && e.code.take(4) == code.enroll.prefix && e.nodeId !in joined) {
                joined += e.nodeId
                studio.fleet.known.ensure(listOf(e.nodeId))
            }
        }
    }

    val c = created
    StudioDialog(
        stringResource(Res.string.instances_add),
        onDismiss,
        width = 620.dp,
        subtitle = stringResource(if (c == null) Res.string.enroll_intro else Res.string.enroll_use_code),
        tag = "enroll-dialog",
        actions = {
            if (c == null) {
                SecondaryButton(stringResource(Res.string.action_cancel), onDismiss)
                PrimaryButton(
                    stringResource(Res.string.enroll_create), {
                        busy = true
                        notifier.launch {
                            try {
                                created = studio.fleet.createCode(CreateEnrollCode(splitLabels(labels), ttl, maxUses))
                            } finally {
                                busy = false
                            }
                        }
                    },
                    Modifier.testTag("enroll-create"), enabled = !busy,
                )
            } else {
                PrimaryButton(stringResource(Res.string.action_done), onDismiss, Modifier.testTag("enroll-done"))
            }
        },
    ) {
        if (c == null) {
            Field(labels, { labels = it }, stringResource(Res.string.field_labels_hint), Modifier.fillMaxWidth().testTag("enroll-labels"), placeholder = "lab, gpu")
            FormRow(Modifier.testTag("enroll-row")) {
                Select(stringResource(Res.string.enroll_ttl), ttlOptions, ttl, { ttl = it }, { ttlLabel(it) }, Modifier.weight(1f), tag = "enroll-ttl")
                NumberField(maxUses, { maxUses = it }, stringResource(Res.string.enroll_max_uses), parseInt(1, 1000), Modifier.weight(1f).testTag("enroll-uses"))
            }
            InfoNote(stringResource(Res.string.enroll_note))
        } else {
            val expiresIn = c.enroll.expiresAt - now
            Column(
                Modifier.fillMaxWidth().clip(RoundedCornerShape(14.dp)).background(Brand.BgBottom).border(1.dp, Brand.Border, RoundedCornerShape(14.dp)).padding(vertical = 22.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                Text(
                    c.enroll.code,
                    Modifier.testTag("enroll-code"),
                    style = TextStyle(brush = Brand.accentHorizontal, fontFamily = LocalMono.current, fontSize = 54.sp, fontWeight = FontWeight.Medium, letterSpacing = 4.sp),
                )
                Spacer(Modifier.height(6.dp))
                Text(
                    if (expiresIn > 0) stringResource(Res.string.codes_expires_in, Fmt.clock(expiresIn)) else stringResource(Res.string.codes_expired),
                    style = MaterialTheme.typography.labelLarge, color = if (expiresIn > 60_000) Brand.TextDim else Brand.Warn,
                    modifier = Modifier.testTag("enroll-countdown"),
                )
                Text(stringResource(Res.string.codes_uses, (c.enroll.uses + joined.size).toString(), c.enroll.maxUses.toString()), style = MaterialTheme.typography.bodySmall, color = Brand.TextFaint)
            }
            val urls = enrollUrls(c)
            var url by remember { mutableStateOf(urls.first()) }
            if (urls.size > 1) Select(stringResource(Res.string.enroll_server), urls, url, { url = it }, { it }, Modifier.fillMaxWidth())
            val primary = c.serverUrls.firstOrNull()
            fun swap(cmd: String) = if (primary != null && url != primary) cmd.replace(primary, url) else cmd
            CopyBox(c.enroll.code, label = stringResource(Res.string.enroll_code), tag = "copy-code")
            CopyBox(swap(c.joinCommand), label = stringResource(Res.string.enroll_join_command), tag = "copy-join")
            CopyBox(swap(c.dockerCommand), label = stringResource(Res.string.enroll_docker_command), tag = "copy-docker")
            InfoNote(stringResource(Res.string.enroll_docker_note))
            joined.forEach { id ->
                val name = nodes[id]?.name ?: id
                Row(
                    Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(Brand.Good.copy(alpha = 0.1f)).border(1.dp, Brand.Good.copy(alpha = 0.4f), RoundedCornerShape(10.dp))
                        .padding(12.dp).testTag("enroll-joined"),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Icon(Icons.Outlined.CheckCircle, null, Modifier.size(20.dp), tint = Brand.Good)
                    Spacer(Modifier.width(10.dp))
                    Text(stringResource(Res.string.enroll_joined, name), style = MaterialTheme.typography.bodyMedium, color = Brand.Text)
                }
            }
        }
    }
}

/** The control's addresses, plus the one Docker containers on this computer use to reach it. */
fun enrollUrls(created: EnrollCodeCreated): List<String> {
    val urls = created.serverUrls.ifEmpty { listOf("http://127.0.0.1:7700") }
    val port = urls.first().substringAfterLast(':', "7700").takeWhile { it.isDigit() }.ifEmpty { "7700" }
    return (urls + "http://host.docker.internal:$port").distinct()
}
