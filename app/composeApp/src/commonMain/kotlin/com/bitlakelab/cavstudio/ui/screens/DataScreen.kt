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
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.automirrored.outlined.KeyboardArrowLeft
import androidx.compose.material.icons.automirrored.outlined.KeyboardArrowRight
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.data.PagedList
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.SourceFile
import com.bitlakelab.cavstudio.model.TextSplit
import com.bitlakelab.cavstudio.ui.versionCount
import com.bitlakelab.cavstudio.ui.LocalControlIsLocal
import com.bitlakelab.cavstudio.ui.components.FieldSlot
import com.bitlakelab.cavstudio.ui.components.FilterChips
import com.bitlakelab.cavstudio.ui.components.FormRow
import com.bitlakelab.cavstudio.ui.components.ListFilter
import com.bitlakelab.cavstudio.ui.components.ListFooter
import com.bitlakelab.cavstudio.ui.components.ListStatus
import com.bitlakelab.cavstudio.ui.components.LoadMoreTrigger
import com.bitlakelab.cavstudio.ui.components.NewItemsBanner
import com.bitlakelab.cavstudio.ui.components.OnEvents
import com.bitlakelab.cavstudio.ui.components.SearchBar
import com.bitlakelab.cavstudio.ui.components.SortMenu
import com.bitlakelab.cavstudio.ui.components.collect
import com.bitlakelab.cavstudio.ui.components.rangeText
import com.bitlakelab.cavstudio.ui.components.rememberPagedList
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
    val notifier = LocalNotifier.current
    var creating by remember { mutableStateOf(false) }
    var variantFrom by remember { mutableStateOf<Pair<Dataset, DatasetVersion>?>(null) }
    var deleting by remember { mutableStateOf<Dataset?>(null) }
    var selected by remember { mutableStateOf<Dataset?>(null) }
    var versionId by remember { mutableStateOf<String?>(null) }

    val datasets = rememberPagedList<Dataset>(studio = studio, initial = ListQuery(sort = "-created"), key = { it.id }) { q ->
        studio.api.datasets(q).also { studio.catalog.seenDatasets(it.items) }
    }
    val page by datasets.collect()
    OnEvents(studio, datasets) { e ->
        if (e is Event.Activity && (e.item.kind == "dataset_created" || e.item.kind == "version_created")) datasets.noteNew()
    }
    // keep the selection when it is still listed, else take the first row
    val current = selected?.let { s -> page.items.firstOrNull { it.id == s.id } ?: s } ?: page.items.firstOrNull()

    Column(Modifier.fillMaxSize()) {
        ScreenHeader(stringResource(Res.string.nav_data), stringResource(Res.string.data_subtitle)) {
            PrimaryButton(stringResource(Res.string.data_new), { creating = true }, Modifier.testTag("new-dataset"), icon = Icons.Outlined.Add)
        }
        if (page.loaded && page.items.isEmpty() && page.query.unfiltered) {
            Panel(Modifier.padding(horizontal = 28.dp).fillMaxWidth()) {
                EmptyState(Icons.Outlined.Dataset, stringResource(Res.string.data_empty), stringResource(Res.string.data_empty_body), Modifier.fillMaxWidth()) {
                    PrimaryButton(stringResource(Res.string.data_new), { creating = true })
                }
            }
        } else Row(Modifier.fillMaxSize().padding(start = 28.dp, end = 28.dp, bottom = 28.dp), horizontalArrangement = Arrangement.spacedBy(18.dp)) {
            Column(Modifier.width(320.dp).fillMaxHeight(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                var q by remember { mutableStateOf(page.query.q) }
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    SearchBar(q, { q = it; datasets.search(it) }, stringResource(Res.string.data_search), Modifier.weight(1f), tag = "datasets-search")
                    SortMenu(
                        listOf("-created" to stringResource(Res.string.sort_newest), "name" to stringResource(Res.string.sort_name)),
                        page.query.sort, { datasets.setSort(it) }, tag = "datasets-sort",
                    )
                }
                FilterChips(
                    listOf(ListFilter("kind", "", DatasetKind.entries.map { it.name.lowercase() to it.label() })),
                    page.query, { k, v -> datasets.setFilter(k, v) }, tagPrefix = "datasets-filter",
                )
                NewItemsBanner(page.newCount, { datasets.refresh() }, tag = "datasets-new")
                LazyColumn(Modifier.fillMaxWidth().weight(1f).testTag("datasets"), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    if (page.items.isEmpty()) item { ListStatus(page, { datasets.refresh() }) }
                    items(page.items, key = { it.id }) { d ->
                        val on = d.id == current?.id
                        Panel(
                            Modifier.fillMaxWidth().testTag("dataset-${d.id}"), highlighted = on,
                            onClick = { selected = d; versionId = null }, padding = PaddingValues(14.dp),
                        ) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(d.name, Modifier.weight(1f), style = MaterialTheme.typography.titleSmall, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                Tag(d.kind.label())
                            }
                            Spacer(Modifier.height(4.dp))
                            Text(
                                versionCount(d.versionCount) +
                                    (d.latest?.let { " · " + Fmt.int(it.stats.records) + " " + stringResource(Res.string.data_records) } ?: ""),
                                style = MaterialTheme.typography.bodySmall, color = Brand.TextDim,
                            )
                        }
                    }
                    item {
                        if (page.hasMore) LoadMoreTrigger(datasets)
                        ListFooter(page, { datasets.loadMore() }, tag = "datasets-more")
                    }
                }
            }
            if (current != null) {
                DatasetDetail(
                    studio, current, versionId, Modifier.weight(1f).fillMaxHeight(),
                    onSelectVersion = { versionId = it },
                    onVariant = { v -> variantFrom = current to v },
                    onDelete = { deleting = current },
                )
            }
        }
    }

    if (creating) CreateDatasetDialog(studio, onDismiss = { creating = false }) { d -> selected = d; versionId = null; datasets.refresh() }
    variantFrom?.let { (d, v) ->
        VariantDialog(studio, d, v, onDismiss = { variantFrom = null }) { nv ->
            versionId = nv.id
            selected = studio.catalog.datasets[d.id] ?: d
            datasets.patch(selected!!)
        }
    }
    deleting?.let { d ->
        ConfirmDialog(
            stringResource(Res.string.data_delete_title, d.name), stringResource(Res.string.data_delete_body), stringResource(Res.string.action_delete),
            onConfirm = { notifier.launch { studio.catalog.deleteDataset(d.id); datasets.remove(d.id); selected = null } }, onDismiss = { deleting = null }, danger = true,
        )
    }
}

/** A dataset's versions (paged, searchable, as a tree of the rows loaded) and the preview of one. */
@Composable
private fun DatasetDetail(
    studio: Studio,
    dataset: Dataset,
    versionId: String?,
    modifier: Modifier,
    onSelectVersion: (String) -> Unit,
    onVariant: (DatasetVersion) -> Unit,
    onDelete: () -> Unit,
) {
    val versions = rememberPagedList<DatasetVersion>(dataset.id, dataset.versionCount, studio = studio, initial = ListQuery(sort = "created", limit = 50), key = { it.id }) { q ->
        studio.api.versions(dataset.id, q).also { studio.catalog.seenVersions(it.items) }
    }
    val page by versions.collect()
    val version = page.items.firstOrNull { it.id == versionId }
        ?: versionId?.let { id -> studio.catalog.versions[id] }
        ?: dataset.latest ?: page.items.lastOrNull()
    Column(modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(14.dp)) {
        Panel(Modifier.fillMaxWidth()) {
            SectionHeader(dataset.name, subtitle = dataset.kind.label() + " · " + dataset.id) {
                SmallIconButton(Icons.Outlined.Delete, stringResource(Res.string.action_delete), onDelete)
            }
            Spacer(Modifier.height(12.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                Caption(stringResource(Res.string.data_versions_tree), Modifier.weight(1f))
                var q by remember(dataset.id) { mutableStateOf("") }
                if (dataset.versionCount > 8 || q.isNotEmpty()) {
                    SearchBar(q, { q = it; versions.search(it) }, stringResource(Res.string.data_versions_search), Modifier.width(240.dp), tag = "versions-search")
                }
            }
            Spacer(Modifier.height(6.dp))
            if (page.items.isEmpty()) ListStatus(page, { versions.refresh() })
            val tree = versionTree(page.items)
            tree.forEach { (v, depth) ->
                VersionRow(v, depth, v.id == version?.id, orphan = depth == 0 && v.parent != null, onSelect = { onSelectVersion(v.id) }, onVariant = { onVariant(v) })
            }
            ListFooter(page, { versions.loadMore() }, tag = "versions-more")
        }
        if (version != null) PreviewPanel(studio, dataset, version)
    }
}
/**
 * Versions in tree order (each parent before its children) with their depth. Only the versions
 * loaded are drawn: one whose parent is not loaded starts a tree of its own.
 */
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
private fun VersionRow(v: DatasetVersion, depth: Int, selected: Boolean, orphan: Boolean, onSelect: () -> Unit, onVariant: () -> Unit) {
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
                if (orphan) {
                    Spacer(Modifier.width(8.dp))
                    Mono(stringResource(Res.string.data_from_version, v.parent.orEmpty()), color = Brand.TextFaint, size = 11f)
                }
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

private enum class PreviewSplit(val wire: String) { All("all"), Train("train"), Holdout("holdout") }

/** One page of a version's records, by split and searched by the control, with pages back and forth. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun PreviewPanel(studio: Studio, dataset: Dataset, version: DatasetVersion) {
    var split by remember(version.id) { mutableStateOf(PreviewSplit.All) }
    var q by remember(version.id) { mutableStateOf("") }
    var query by remember(version.id) { mutableStateOf("") }
    // cursors of the pages before this one (keyset paging: back = the cursor we came with)
    val cursors = remember(version.id, split, query) { mutableStateListOf<String?>(null) }
    var preview by remember(version.id) { mutableStateOf<DatasetPreview?>(null) }
    var error by remember(version.id) { mutableStateOf<String?>(null) }
    var loading by remember(version.id) { mutableStateOf(false) }
    LaunchedEffect(q) {
        kotlinx.coroutines.delay(PagedList.SEARCH_DEBOUNCE_MS)
        query = q
    }
    val cursor = cursors.last()
    LaunchedEffect(version.id, split, query, cursor) {
        loading = true
        runCatching { studio.api.preview(dataset.id, version.id, split.wire, query, cursor, PREVIEW_PAGE) }
            .onSuccess { preview = it; error = null }
            .onFailure { error = com.bitlakelab.cavstudio.ui.Notifier.describe(it) }
        loading = false
    }
    Panel(Modifier.fillMaxWidth().testTag("preview")) {
        SectionHeader(stringResource(Res.string.data_preview_title, version.label), subtitle = stringResource(Res.string.data_preview_note))
        Spacer(Modifier.height(10.dp))
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Segmented(PreviewSplit.entries, split, { split = it }, {
                stringResource(
                    when (it) {
                        PreviewSplit.All -> Res.string.split_all
                        PreviewSplit.Train -> Res.string.split_train
                        PreviewSplit.Holdout -> Res.string.split_holdout
                    },
                )
            }, tagPrefix = "preview-split")
            SearchBar(q, { q = it }, stringResource(Res.string.data_preview_search), Modifier.weight(1f), tag = "preview-search")
        }
        Spacer(Modifier.height(8.dp))
        error?.let { Text(it, color = Brand.Bad, style = MaterialTheme.typography.bodySmall) }
        val p = preview
        if (p != null && p.records.isEmpty() && !loading) {
            Text(stringResource(Res.string.list_empty_search), Modifier.padding(vertical = 8.dp), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
        }
        p?.records?.forEach { r ->
            Row(Modifier.fillMaxWidth().padding(vertical = 4.dp).testTag("record-${r.index}"), verticalAlignment = Alignment.CenterVertically) {
                Mono(Fmt.int(r.index + 1), color = Brand.TextFaint, size = 11f, modifier = Modifier.width(64.dp))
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
        if (p != null && (cursors.size > 1 || p.nextCursor != null)) {
            Spacer(Modifier.height(6.dp))
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                SmallIconButton(Icons.AutoMirrored.Outlined.KeyboardArrowLeft, stringResource(Res.string.page_prev), { cursors.removeAt(cursors.lastIndex) }, Modifier.testTag("preview-prev"), enabled = cursors.size > 1 && !loading)
                val first = (cursors.size - 1).toLong() * PREVIEW_PAGE + 1
                Text(
                    if (p.records.isEmpty()) "" else rangeText(first, first + p.records.size - 1, p.total ?: if (p.nextCursor == null) first + p.records.size - 1 else null),
                    Modifier.testTag("preview-range"), style = MaterialTheme.typography.labelMedium, color = Brand.TextDim,
                )
                SmallIconButton(Icons.AutoMirrored.Outlined.KeyboardArrowRight, stringResource(Res.string.page_next), { cursors.add(p.nextCursor) }, Modifier.testTag("preview-next"), enabled = p.nextCursor != null && !loading)
            }
        }
        val cats = p?.categories.orEmpty()
        if (cats.isNotEmpty()) {
            Spacer(Modifier.height(10.dp))
            Caption(stringResource(Res.string.data_categories))
            Spacer(Modifier.height(6.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(5.dp), verticalArrangement = Arrangement.spacedBy(5.dp)) {
                cats.entries.take(200).forEach { (w, g) -> Tag("$w → $g") }
            }
        }
    }
}

private const val PREVIEW_PAGE = 20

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

private enum class SourceTab { Synthetic, Text, Files, Path }

@Composable
fun TextSplit.label(): String = stringResource(
    when (this) {
        TextSplit.Lines -> Res.string.split_lines
        TextSplit.Paragraphs -> Res.string.split_paragraphs
        TextSplit.Document -> Res.string.split_document
    },
)

@Composable
fun CreateDatasetDialog(studio: Studio, onDismiss: () -> Unit, onCreated: (Dataset) -> Unit) {
    val notifier = LocalNotifier.current
    val platform = LocalPlatform.current
    val expert = LocalExpert.current
    val local = LocalControlIsLocal.current
    val scope = rememberCoroutineScope()
    var name by remember { mutableStateOf("") }
    var kind by remember { mutableStateOf(DatasetKind.Text) }
    var tab by remember { mutableStateOf(SourceTab.Synthetic) }
    var records by remember { mutableStateOf(2000) }
    var seed by remember { mutableStateOf(42L) }
    var text by remember { mutableStateOf("") }
    val files = remember { mutableStateListOf<PickedFile>() }
    var path by remember { mutableStateOf("") }
    var split by remember { mutableStateOf(TextSplit.Lines) }
    var busy by remember { mutableStateOf(false) }
    val filesTitle = stringResource(Res.string.data_pick_files)
    val folderTitle = stringResource(Res.string.data_pick_folder)
    val fileTitle = stringResource(Res.string.data_pick_file)

    val source: DatasetSource? = when (tab) {
        SourceTab.Synthetic -> DatasetSource.Synthetic("semantic_toy", records, seed)
        SourceTab.Text -> text.takeIf { it.isNotBlank() }?.let { if (kind == DatasetKind.Text && !looksLikeJsonl(it)) DatasetSource.Text(it, split) else DatasetSource.Jsonl(it) }
        SourceTab.Files -> files.takeIf { it.isNotEmpty() }?.let { fs -> DatasetSource.Files(fs.map { SourceFile(it.name, it.text) }, split) }
        SourceTab.Path -> path.trim().takeIf { it.isNotEmpty() }?.let { DatasetSource.Path(it, split) }
    }
    // only text kinds read plain text; pairs and labeled records come as JSONL
    val fileKindError = tab == SourceTab.Files && kind != DatasetKind.Text && files.any { !it.name.endsWith(".jsonl", true) }
    val defaultName = when (tab) {
        SourceTab.Synthetic -> "semantic_toy ${kind.name.lowercase()}"
        SourceTab.Files -> files.firstOrNull()?.name?.substringBeforeLast('.') ?: ""
        SourceTab.Path -> path.trimEnd('/', '\\').substringAfterLast('/').substringAfterLast('\\').substringBeforeLast('.')
        SourceTab.Text -> ""
    }
    val showSplit = kind == DatasetKind.Text && tab != SourceTab.Synthetic

    StudioDialog(stringResource(Res.string.data_new), onDismiss, width = 660.dp, subtitle = stringResource(Res.string.data_new_intro), tag = "create-dataset", actions = {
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
        Segmented(SourceTab.entries.filter { it != SourceTab.Path || local }, tab, { tab = it }, {
            stringResource(
                when (it) {
                    SourceTab.Synthetic -> Res.string.source_synthetic
                    SourceTab.Text -> Res.string.source_text
                    SourceTab.Files -> Res.string.source_files
                    SourceTab.Path -> Res.string.source_path
                },
            )
        }, tagPrefix = "source")
        when (tab) {
            SourceTab.Synthetic -> {
                FormRow {
                    Select(stringResource(Res.string.data_generator), listOf("semantic_toy"), "semantic_toy", {}, { it }, Modifier.weight(1f), tag = "generator")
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
            SourceTab.Files -> {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    SecondaryButton(filesTitle, {
                        scope.launch {
                            runCatching { platform.pickTextFiles(filesTitle, listOf("txt", "md", "jsonl")) }
                                .onSuccess { picked -> picked.forEach { f -> if (files.none { it.name == f.name }) files += f } }
                                .onFailure { notifier.error(it) }
                        }
                    }, Modifier.testTag("pick-files"), icon = Icons.Outlined.FileOpen)
                    if (files.isNotEmpty()) {
                        Text(
                            stringResource(Res.string.data_files_summary, files.size.toString(), Fmt.bytes(files.sumOf { it.text.length.toLong() })),
                            style = MaterialTheme.typography.bodySmall, color = Brand.TextDim,
                        )
                    }
                }
                files.forEachIndexed { i, f ->
                    Row(Modifier.fillMaxWidth().testTag("picked-$i"), verticalAlignment = Alignment.CenterVertically) {
                        Mono(f.name, Modifier.weight(1f), color = Brand.Text, size = 12.5f, maxLines = 1)
                        Text(stringResource(Res.string.data_lines, f.text.lines().count { it.isNotBlank() }.toString()), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
                        SmallIconButton(Icons.Outlined.Close, stringResource(Res.string.action_remove), { files.removeAt(i) })
                    }
                }
                if (fileKindError) InfoNote(stringResource(Res.string.data_file_kind_error), color = Brand.Warn)
                else InfoNote(stringResource(Res.string.data_files_note))
            }
            SourceTab.Path -> {
                FormRow {
                    Field(path, { path = it }, stringResource(Res.string.data_path), Modifier.weight(1f).testTag("dataset-path"), mono = true, placeholder = "/data/corpus")
                    FieldSlot {
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            SecondaryButton(stringResource(Res.string.data_folder), { scope.launch { platform.pickPath(folderTitle, folder = true)?.let { path = it } } }, Modifier.testTag("pick-folder"))
                            SecondaryButton(stringResource(Res.string.data_file), { scope.launch { platform.pickPath(fileTitle, folder = false)?.let { path = it } } }, Modifier.testTag("pick-path-file"))
                        }
                    }
                }
                InfoNote(stringResource(Res.string.data_path_note))
            }
        }
        if (showSplit) {
            Caption(stringResource(Res.string.data_split))
            Segmented(TextSplit.entries, split, { split = it }, { it.label() }, tagPrefix = "split")
            Text(
                stringResource(
                    when (split) {
                        TextSplit.Lines -> Res.string.split_lines_desc
                        TextSplit.Paragraphs -> Res.string.split_paragraphs_desc
                        TextSplit.Document -> Res.string.split_document_desc
                    },
                ),
                style = MaterialTheme.typography.bodySmall, color = Brand.TextDim,
            )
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
        Field(label, { label = it }, stringResource(Res.string.variant_label), Modifier.fillMaxWidth(), placeholder = "v${dataset.versionCount + 1}")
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
                    FormRow(spacing = 10) {
                        NumberField(op.fraction, { onChange(op.copy(fraction = it)) }, stringResource(Res.string.op_fraction), parseDouble(0.0001, 1.0), Modifier.weight(1f))
                        if (expert) NumberField(op.seed, { onChange(op.copy(seed = it)) }, stringResource(Res.string.field_seed), parseLong(0), Modifier.weight(1f))
                    }
                }
                is DatasetOp.Shuffle -> { if (expert) NumberField(op.seed, { onChange(op.copy(seed = it)) }, stringResource(Res.string.field_seed), parseLong(0), Modifier.width(200.dp)) }
                is DatasetOp.Filter -> {
                    val byRegex = op.regex != null
                    FormRow(spacing = 10) {
                        FieldSlot {
                            Segmented(listOf(false, true), byRegex, { r ->
                                val v = op.contains ?: op.regex ?: ""
                                onChange(if (r) op.copy(contains = null, regex = v) else op.copy(contains = v, regex = null))
                            }, { stringResource(if (it) Res.string.op_filter_regex else Res.string.op_filter_contains) })
                        }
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
                    FormRow(spacing = 10) {
                        NumberField(op.fraction, { onChange(op.copy(fraction = it)) }, stringResource(Res.string.op_fraction), parseDouble(0.0, 0.9), Modifier.weight(1f))
                        if (expert) NumberField(op.seed, { onChange(op.copy(seed = it)) }, stringResource(Res.string.field_seed), parseLong(0), Modifier.weight(1f))
                    }
                }
                is DatasetOp.WordDropout -> {
                    FormRow(spacing = 10) {
                        NumberField(op.p, { onChange(op.copy(p = it)) }, stringResource(Res.string.op_dropout_p), parseDouble(0.0, 0.9), Modifier.weight(1f))
                        NumberField(op.copies, { onChange(op.copy(copies = it)) }, stringResource(Res.string.op_copies), parseInt(1, 20), Modifier.weight(1f))
                        if (expert) NumberField(op.seed, { onChange(op.copy(seed = it)) }, stringResource(Res.string.field_seed), parseLong(0), Modifier.weight(1f))
                    }
                }
            }
        }

    }
}
