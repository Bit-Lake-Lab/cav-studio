package com.bitlakelab.cavstudio.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.ArrowDownward
import androidx.compose.material.icons.outlined.ArrowUpward
import androidx.compose.material.icons.automirrored.outlined.CallSplit
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.Dataset
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material.icons.outlined.FileOpen
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.bitlakelab.cavstudio.app.LocalPlatform
import com.bitlakelab.cavstudio.app.PickedFile
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.domain.Fmt
import com.bitlakelab.cavstudio.model.CreateDataset
import com.bitlakelab.cavstudio.model.Dataset
import com.bitlakelab.cavstudio.model.DatasetKind
import com.bitlakelab.cavstudio.model.DatasetOp
import com.bitlakelab.cavstudio.model.DatasetPreview
import com.bitlakelab.cavstudio.model.DatasetSource
import com.bitlakelab.cavstudio.model.DatasetVersion
import com.bitlakelab.cavstudio.resources.*
import com.bitlakelab.cavstudio.ui.LocalExpert
import com.bitlakelab.cavstudio.ui.LocalNotifier
import com.bitlakelab.cavstudio.ui.ScreenHeader
import com.bitlakelab.cavstudio.ui.components.Caption
import com.bitlakelab.cavstudio.ui.components.ConfirmDialog
import com.bitlakelab.cavstudio.ui.components.EmptyState
import com.bitlakelab.cavstudio.ui.components.Field
import com.bitlakelab.cavstudio.ui.components.InfoNote
import com.bitlakelab.cavstudio.ui.components.LabeledSwitch
import com.bitlakelab.cavstudio.ui.components.Mono
import com.bitlakelab.cavstudio.ui.components.NumberField
import com.bitlakelab.cavstudio.ui.components.Panel
import com.bitlakelab.cavstudio.ui.components.PrimaryButton
import com.bitlakelab.cavstudio.ui.components.SecondaryButton
import com.bitlakelab.cavstudio.ui.components.SectionHeader
import com.bitlakelab.cavstudio.ui.components.Segmented
import com.bitlakelab.cavstudio.ui.components.Select
import com.bitlakelab.cavstudio.ui.components.SmallIconButton
import com.bitlakelab.cavstudio.ui.components.StudioDialog
import com.bitlakelab.cavstudio.ui.components.Tag
import com.bitlakelab.cavstudio.ui.components.parseDouble
import com.bitlakelab.cavstudio.ui.components.parseInt
import com.bitlakelab.cavstudio.ui.components.parseLong
import com.bitlakelab.cavstudio.ui.description
import com.bitlakelab.cavstudio.ui.label
import com.bitlakelab.cavstudio.ui.summary
import com.bitlakelab.cavstudio.ui.theme.Brand
import com.bitlakelab.cavstudio.ui.title
import kotlinx.coroutines.launch
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import org.jetbrains.compose.resources.stringResource

@Composable
fun DataScreen(studio: Studio) {
    val datasets by studio.catalog.datasets.collectAsState()
    val notifier = LocalNotifier.current
    var selectedId by remember { mutableStateOf<String?>(null) }
    var creating by remember { mutableStateOf(false) }
    var variantFrom by remember { mutableStateOf<Pair<Dataset, DatasetVersion>?>(null) }
    var deleting by remember { mutableStateOf<Dataset?>(null) }
    val selected = datasets.firstOrNull { it.id == selectedId } ?: datasets.firstOrNull()
    var versionId by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(Unit) { runCatching { studio.catalog.refreshDatasets() } }

    Column(Modifier.fillMaxSize()) {
        ScreenHeader(stringResource(Res.string.nav_data), stringResource(Res.string.data_subtitle)) {
            PrimaryButton(stringResource(Res.string.data_new), { creating = true }, Modifier.testTag("new-dataset"), icon = Icons.Outlined.Add)
        }
        if (datasets.isEmpty()) {
            Panel(Modifier.padding(horizontal = 28.dp).fillMaxWidth()) {
                EmptyState(Icons.Outlined.Dataset, stringResource(Res.string.data_empty), stringResource(Res.string.data_empty_body), Modifier.fillMaxWidth()) {
                    PrimaryButton(stringResource(Res.string.data_new), { creating = true })
                }
            }
        } else Row(Modifier.fillMaxSize().padding(start = 28.dp, end = 28.dp, bottom = 28.dp), horizontalArrangement = Arrangement.spacedBy(18.dp)) {
            Column(Modifier.width(300.dp).fillMaxHeight().verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                datasets.forEach { d ->
                    val on = d.id == selected?.id
                    Panel(Modifier.fillMaxWidth().testTag("dataset-${d.id}"), highlighted = on, onClick = { selectedId = d.id; versionId = null }, padding = PaddingValues(14.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(d.name, Modifier.weight(1f), style = MaterialTheme.typography.titleSmall, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
                            Tag(d.kind.label())
                        }
                        Spacer(Modifier.height(4.dp))
                        val latest = d.versions.maxByOrNull { it.createdAt }
                        Text(
                            stringResource(Res.string.data_versions_count, d.versions.size.toString()) + (latest?.let { " · " + Fmt.int(it.stats.records) + " " + stringResource(Res.string.data_records) } ?: ""),
                            style = MaterialTheme.typography.bodySmall, color = Brand.TextDim,
                        )
                    }
                }
            }
            if (selected != null) {
                val version = selected.versions.firstOrNull { it.id == versionId } ?: selected.versions.firstOrNull()
                Column(Modifier.weight(1f).fillMaxHeight().verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(14.dp)) {
                    Panel(Modifier.fillMaxWidth()) {
                        SectionHeader(selected.name, subtitle = selected.kind.label() + " · " + selected.id) {
                            SmallIconButton(Icons.Outlined.Delete, stringResource(Res.string.action_delete), { deleting = selected })
                        }
                        Spacer(Modifier.height(12.dp))
                        Caption(stringResource(Res.string.data_versions_tree))
                        Spacer(Modifier.height(6.dp))
                        versionTree(selected.versions).forEach { (v, depth) ->
                            VersionRow(v, depth, v.id == version?.id, onSelect = { versionId = v.id }, onVariant = { variantFrom = selected to v })
                        }
                    }
                    if (version != null) PreviewPanel(studio, selected, version)
                }
            }
        }
    }

    if (creating) CreateDatasetDialog(studio, onDismiss = { creating = false }) { d -> selectedId = d.id; versionId = null }
    variantFrom?.let { (d, v) -> VariantDialog(studio, d, v, onDismiss = { variantFrom = null }) { nv -> versionId = nv.id } }
    deleting?.let { d ->
        ConfirmDialog(
            stringResource(Res.string.data_delete_title, d.name), stringResource(Res.string.data_delete_body), stringResource(Res.string.action_delete),
            onConfirm = { notifier.launch { studio.catalog.deleteDataset(d.id) } }, onDismiss = { deleting = null }, danger = true,
        )
    }
}

/** Versions in tree order (each parent before its children) with their depth. */
fun versionTree(versions: List<DatasetVersion>): List<Pair<DatasetVersion, Int>> {
    val ids = versions.map { it.id }.toSet()
    val children = versions.groupBy { v -> v.parent?.takeIf { it in ids } }
    val out = mutableListOf<Pair<DatasetVersion, Int>>()
    fun walk(parent: String?, depth: Int) {
        children[parent].orEmpty().sortedBy { it.createdAt }.forEach { v ->
            out += v to depth
            if (depth < 32) walk(v.id, depth + 1)
        }
    }
    walk(null, 0)
    return out
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun VersionRow(v: DatasetVersion, depth: Int, selected: Boolean, onSelect: () -> Unit, onVariant: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().padding(start = (depth * 22).dp, top = 3.dp, bottom = 3.dp)
            .clip(RoundedCornerShape(9.dp)).background(if (selected) Brand.SurfaceHigh else Color.Transparent)
            .border(1.dp, if (selected) Brand.Accent.copy(alpha = 0.5f) else Brand.Border, RoundedCornerShape(9.dp))
            .clickable(onClick = onSelect).testTag("version-${v.id}").padding(horizontal = 12.dp, vertical = 9.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (depth > 0) {
            Text("└", color = Brand.TextFaint, style = MaterialTheme.typography.bodyMedium)
            Spacer(Modifier.width(8.dp))
        }
        Column(Modifier.weight(1f)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(v.label, style = MaterialTheme.typography.titleSmall, color = Brand.Text)
                Spacer(Modifier.width(8.dp))
                Mono(v.id, color = Brand.TextFaint, size = 11f)
                if (v.hasCategories) {
                    Spacer(Modifier.width(8.dp))
                    Tag(stringResource(Res.string.data_categories), color = Brand.Cyan)
                }
            }
            if (v.ops.isNotEmpty()) {
                Spacer(Modifier.height(4.dp))
                FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) { v.ops.forEach { Tag(it.summary(), color = Brand.Accent) } }
            }
            Spacer(Modifier.height(4.dp))
            val s = v.stats
            Mono(
                "${Fmt.int(s.records)} rec · ${Fmt.int(s.trainRecords)} train / ${Fmt.int(s.holdoutRecords)} held-out · ${Fmt.int(s.tokens)} tok · ${Fmt.int(s.distinctWords)} " +
                    stringResource(Res.string.data_words) + " · " + Fmt.bytes(s.bytes),
                color = Brand.TextDim, size = 11.5f,
            )
        }
        SecondaryButton(stringResource(Res.string.data_variant), onVariant, Modifier.testTag("variant-${v.id}"), icon = Icons.AutoMirrored.Outlined.CallSplit)
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun PreviewPanel(studio: Studio, dataset: Dataset, version: DatasetVersion) {
    var preview by remember(version.id) { mutableStateOf<DatasetPreview?>(null) }
    var error by remember(version.id) { mutableStateOf<String?>(null) }
    LaunchedEffect(version.id) {
        runCatching { studio.catalog.preview(dataset.id, version.id, 20) }.onSuccess { preview = it }.onFailure { error = it.message }
    }
    Panel(Modifier.fillMaxWidth().testTag("preview")) {
        SectionHeader(stringResource(Res.string.data_preview_title, version.label), subtitle = stringResource(Res.string.data_preview_note))
        Spacer(Modifier.height(10.dp))
        error?.let { Text(it, color = Brand.Bad, style = MaterialTheme.typography.bodySmall) }
        preview?.records?.forEachIndexed { i, r ->
            Row(Modifier.fillMaxWidth().padding(vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                Mono((i + 1).toString().padStart(2, ' '), color = Brand.TextFaint, size = 11f, modifier = Modifier.width(26.dp))
                val (text, extra) = recordText(r.record)
                Text(text, Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium, color = Brand.Text, maxLines = 2, overflow = TextOverflow.Ellipsis)
                if (extra != null) {
                    Tag(extra, color = Brand.Accent)
                    Spacer(Modifier.width(8.dp))
                }
                Tag(
                    stringResource(if (r.holdout) Res.string.split_holdout else Res.string.split_train),
                    color = if (r.holdout) Brand.Warn else Brand.TextDim,
                )
            }
        }
        val cats = preview?.categories.orEmpty()
        if (cats.isNotEmpty()) {
            Spacer(Modifier.height(10.dp))
            Caption(stringResource(Res.string.data_categories))
            Spacer(Modifier.height(6.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(5.dp), verticalArrangement = Arrangement.spacedBy(5.dp)) {
                cats.entries.forEach { (w, g) -> Tag("$w → $g") }
            }
        }
    }
}

/** A record as one line: `text`, `a ⇄ b`, or `text` with its label apart. */
fun recordText(record: JsonElement): Pair<String, String?> {
    if (record is JsonPrimitive && record.isString) return record.content to null
    val obj = record as? JsonObject ?: return record.toString() to null
    fun str(key: String) = (obj[key] as? JsonPrimitive)?.contentOrNull
    val a = str("a")
    val b = str("b")
    if (a != null && b != null) return "$a  ⇄  $b" to null
    val text = str("text") ?: return record.toString() to null
    return text to str("label")
}

private enum class SourceTab { Synthetic, Text, File }

@Composable
fun CreateDatasetDialog(studio: Studio, onDismiss: () -> Unit, onCreated: (Dataset) -> Unit) {
    val notifier = LocalNotifier.current
    val platform = LocalPlatform.current
    val expert = LocalExpert.current
    val scope = rememberCoroutineScope()
    var name by remember { mutableStateOf("") }
    var kind by remember { mutableStateOf(DatasetKind.Text) }
    var tab by remember { mutableStateOf(SourceTab.Synthetic) }
    var records by remember { mutableStateOf(2000) }
    var seed by remember { mutableStateOf(42L) }
    var text by remember { mutableStateOf("") }
    var file by remember { mutableStateOf<PickedFile?>(null) }
    var busy by remember { mutableStateOf(false) }
    val fileTitle = stringResource(Res.string.data_pick_file)

    val source: DatasetSource? = when (tab) {
        SourceTab.Synthetic -> DatasetSource.Synthetic("semantic_toy", records, seed)
        SourceTab.Text -> text.takeIf { it.isNotBlank() }?.let { if (kind == DatasetKind.Text && !looksLikeJsonl(it)) DatasetSource.Text(it) else DatasetSource.Jsonl(it) }
        SourceTab.File -> file?.let { f -> if (f.name.endsWith(".jsonl", true)) DatasetSource.Jsonl(f.text) else DatasetSource.Text(f.text) }
    }
    val fileKindError = tab == SourceTab.File && source is DatasetSource.Text && kind != DatasetKind.Text
    val defaultName = when (tab) {
        SourceTab.Synthetic -> "semantic_toy ${kind.name.lowercase()}"
        SourceTab.File -> file?.name?.substringBeforeLast('.') ?: ""
        SourceTab.Text -> ""
    }

    StudioDialog(stringResource(Res.string.data_new), onDismiss, width = 640.dp, subtitle = stringResource(Res.string.data_new_intro), tag = "create-dataset", actions = {
        SecondaryButton(stringResource(Res.string.action_cancel), onDismiss)
        PrimaryButton(
            stringResource(Res.string.action_create), {
                val s = source ?: return@PrimaryButton
                busy = true
                notifier.launch {
                    try {
                        val d = studio.catalog.createDataset(CreateDataset(name.ifBlank { defaultName.ifBlank { "dataset" } }, kind, s))
                        onCreated(d)
                        onDismiss()
                    } finally {
                        busy = false
                    }
                }
            },
            Modifier.testTag("create-dataset-ok"), enabled = source != null && !busy && !fileKindError,
        )
    }) {
        Field(name, { name = it }, stringResource(Res.string.field_name), Modifier.fillMaxWidth().testTag("dataset-name"), placeholder = defaultName.ifBlank { null })
        Caption(stringResource(Res.string.data_kind))
        Segmented(DatasetKind.entries, kind, { kind = it }, { it.label() }, tagPrefix = "kind")
        Text(
            stringResource(
                when (kind) {
                    DatasetKind.Text -> Res.string.kind_text_desc
                    DatasetKind.Pairs -> Res.string.kind_pairs_desc
                    DatasetKind.Labeled -> Res.string.kind_labeled_desc
                },
            ),
            style = MaterialTheme.typography.bodySmall, color = Brand.TextDim,
        )
        Caption(stringResource(Res.string.data_source))
        Segmented(SourceTab.entries, tab, { tab = it }, {
            stringResource(
                when (it) {
                    SourceTab.Synthetic -> Res.string.source_synthetic
                    SourceTab.Text -> Res.string.source_text
                    SourceTab.File -> Res.string.source_file
                },
            )
        }, tagPrefix = "source")
        when (tab) {
            SourceTab.Synthetic -> {
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    Select(stringResource(Res.string.data_generator), listOf("semantic_toy"), "semantic_toy", {}, { it }, Modifier.weight(1f))
                    NumberField(records, { records = it }, stringResource(Res.string.data_records_field), parseInt(10, 1_000_000), Modifier.weight(1f).testTag("records"))
                    if (expert) NumberField(seed, { seed = it }, stringResource(Res.string.field_seed), parseLong(0), Modifier.weight(1f))
                }
                InfoNote(stringResource(Res.string.data_synthetic_note))
            }
            SourceTab.Text -> {
                Field(
                    text, { text = it }, stringResource(if (kind == DatasetKind.Text) Res.string.data_text_hint else Res.string.data_jsonl_hint),
                    Modifier.fillMaxWidth().height(200.dp).testTag("dataset-text"), singleLine = false, minLines = 8, mono = true,
                    placeholder = when (kind) {
                        DatasetKind.Text -> "the cat sat on the mat\nthe dog ran in the park"
                        DatasetKind.Pairs -> "{\"a\": \"a red apple\", \"b\": \"an apple that is red\"}"
                        DatasetKind.Labeled -> "{\"text\": \"I feel great today\", \"label\": \"joy\"}"
                    },
                )
                Text(stringResource(Res.string.data_lines, text.lines().count { it.isNotBlank() }.toString()), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
            }
            SourceTab.File -> {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    SecondaryButton(fileTitle, {
                        scope.launch { platform.pickTextFile(fileTitle, listOf("txt", "jsonl"))?.let { file = it } }
                    }, icon = Icons.Outlined.FileOpen)
                    Spacer(Modifier.width(12.dp))
                    file?.let { f ->
                        Column {
                            Mono(f.name, color = Brand.Text, size = 12.5f)
                            Text(stringResource(Res.string.data_lines, f.text.lines().count { it.isNotBlank() }.toString()), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
                        }
                    }
                }
                if (fileKindError) InfoNote(stringResource(Res.string.data_file_kind_error), color = Brand.Warn)
                else InfoNote(stringResource(Res.string.data_file_note))
            }
        }
    }
}

private fun looksLikeJsonl(text: String) = text.lineSequence().firstOrNull { it.isNotBlank() }?.trimStart()?.startsWith("{") == true

/** The ops a new variant can start from, with their defaults. */
fun defaultOp(kind: String, seed: Long): DatasetOp = when (kind) {
    "subsample" -> DatasetOp.Subsample(0.5, seed)
    "shuffle" -> DatasetOp.Shuffle(seed)
    "filter" -> DatasetOp.Filter(contains = "", exclude = false)
    "dedup" -> DatasetOp.Dedup
    "lowercase" -> DatasetOp.Lowercase
    "holdout" -> DatasetOp.Holdout(0.1, seed)
    else -> DatasetOp.WordDropout(0.1, 1, seed)
}

private val opKinds = listOf("subsample", "shuffle", "filter", "dedup", "lowercase", "holdout", "word_dropout")

/** "New variant": a list of operations (the permutations) applied in order to [from]. */
@Composable
fun VariantDialog(studio: Studio, dataset: Dataset, from: DatasetVersion, onDismiss: () -> Unit, onCreated: (DatasetVersion) -> Unit) {
    val notifier = LocalNotifier.current
    val ops = remember { mutableStateListOf<DatasetOp>() }
    var label by remember { mutableStateOf("") }
    var menu by remember { mutableStateOf(false) }
    var busy by remember { mutableStateOf(false) }
    val valid = ops.isNotEmpty() && ops.all { op -> op !is DatasetOp.Filter || !(op.contains.isNullOrEmpty() && op.regex.isNullOrEmpty()) }

    StudioDialog(
        stringResource(Res.string.variant_title), onDismiss, width = 720.dp,
        subtitle = stringResource(Res.string.variant_from, dataset.name, from.label, from.id), tag = "variant-dialog",
        actions = {
            SecondaryButton(stringResource(Res.string.action_cancel), onDismiss)
            PrimaryButton(stringResource(Res.string.variant_create), {
                busy = true
                notifier.launch {
                    try {
                        onCreated(studio.catalog.createVersion(dataset.id, from.id, ops.toList(), label))
                        onDismiss()
                    } finally {
                        busy = false
                    }
                }
            }, Modifier.testTag("variant-create"), enabled = valid && !busy)
        },
    ) {
        InfoNote(stringResource(Res.string.variant_note))
        Field(label, { label = it }, stringResource(Res.string.variant_label), Modifier.fillMaxWidth(), placeholder = "v${dataset.versions.size + 1}")
        ops.forEachIndexed { i, op ->
            OpCard(
                op, i, ops.size,
                onChange = { ops[i] = it },
                onMove = { d -> val j = i + d; if (j in ops.indices) { val t = ops[j]; ops[j] = ops[i]; ops[i] = t } },
                onRemove = { ops.removeAt(i) },
            )
        }
        Box {
            SecondaryButton(stringResource(Res.string.variant_add_op), { menu = true }, Modifier.testTag("add-op"), icon = Icons.Outlined.Add)
            DropdownMenu(menu, { menu = false }, Modifier.background(Brand.SurfaceHigh)) {
                opKinds.forEach { k ->
                    val op = defaultOp(k, (ops.size + 1).toLong())
                    DropdownMenuItem(
                        text = {
                            Column {
                                Text(op.title(), style = MaterialTheme.typography.bodyMedium)
                                Text(op.description(), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
                            }
                        },
                        onClick = { menu = false; ops += op },
                        modifier = Modifier.testTag("op-$k"),
                    )
                }
            }
        }
    }
}

@Composable
private fun OpCard(op: DatasetOp, index: Int, count: Int, onChange: (DatasetOp) -> Unit, onMove: (Int) -> Unit, onRemove: () -> Unit) {
    val expert = LocalExpert.current
    Column(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(Brand.Panel).border(1.dp, Brand.Border, RoundedCornerShape(10.dp)).padding(12.dp)
            .testTag("op-card-$index"),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Mono("${index + 1}", color = Brand.Accent, size = 12f, modifier = Modifier.width(20.dp))
            Column(Modifier.weight(1f)) {
                Text(op.title(), style = MaterialTheme.typography.titleSmall, color = Brand.Text)
                Text(op.description(), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
            }
            SmallIconButton(Icons.Outlined.ArrowUpward, null, { onMove(-1) }, enabled = index > 0)
            SmallIconButton(Icons.Outlined.ArrowDownward, null, { onMove(1) }, enabled = index < count - 1)
            SmallIconButton(Icons.Outlined.Close, stringResource(Res.string.action_remove), onRemove)
        }
        Spacer(Modifier.height(4.dp))
        Column(Modifier.padding(start = 20.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            when (op) {
                is DatasetOp.Subsample -> {
                    Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        NumberField(op.fraction, { onChange(op.copy(fraction = it)) }, stringResource(Res.string.op_fraction), parseDouble(0.0001, 1.0), Modifier.weight(1f))
                        if (expert) NumberField(op.seed, { onChange(op.copy(seed = it)) }, stringResource(Res.string.field_seed), parseLong(0), Modifier.weight(1f))
                    }
                }
                is DatasetOp.Shuffle -> { if (expert) NumberField(op.seed, { onChange(op.copy(seed = it)) }, stringResource(Res.string.field_seed), parseLong(0), Modifier.width(200.dp)) }
                is DatasetOp.Filter -> {
                    val byRegex = op.regex != null
                    Row(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
                        Segmented(listOf(false, true), byRegex, { r ->
                            val v = op.contains ?: op.regex ?: ""
                            onChange(if (r) op.copy(contains = null, regex = v) else op.copy(contains = v, regex = null))
                        }, { stringResource(if (it) Res.string.op_filter_regex else Res.string.op_filter_contains) })
                        Field(
                            (op.regex ?: op.contains).orEmpty(),
                            { v -> onChange(if (byRegex) op.copy(regex = v) else op.copy(contains = v)) },
                            stringResource(if (byRegex) Res.string.op_filter_regex else Res.string.op_filter_contains), Modifier.weight(1f).testTag("filter-value"), mono = true,
                        )
                    }
                    LabeledSwitch(stringResource(Res.string.op_filter_exclude), op.exclude, { onChange(op.copy(exclude = it)) })
                }
                DatasetOp.Dedup, DatasetOp.Lowercase -> {}
                is DatasetOp.Holdout -> {
                    Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        NumberField(op.fraction, { onChange(op.copy(fraction = it)) }, stringResource(Res.string.op_fraction), parseDouble(0.0, 0.9), Modifier.weight(1f))
                        if (expert) NumberField(op.seed, { onChange(op.copy(seed = it)) }, stringResource(Res.string.field_seed), parseLong(0), Modifier.weight(1f))
                    }
                }
                is DatasetOp.WordDropout -> {
                    Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        NumberField(op.p, { onChange(op.copy(p = it)) }, stringResource(Res.string.op_dropout_p), parseDouble(0.0, 0.9), Modifier.weight(1f))
                        NumberField(op.copies, { onChange(op.copy(copies = it)) }, stringResource(Res.string.op_copies), parseInt(1, 20), Modifier.weight(1f))
                        if (expert) NumberField(op.seed, { onChange(op.copy(seed = it)) }, stringResource(Res.string.field_seed), parseLong(0), Modifier.weight(1f))
                    }
                }
            }
        }

    }
}
