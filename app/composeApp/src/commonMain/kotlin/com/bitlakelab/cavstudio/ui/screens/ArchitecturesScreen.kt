package com.bitlakelab.cavstudio.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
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
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.ArrowDownward
import androidx.compose.material.icons.outlined.ArrowUpward
import androidx.compose.material.icons.outlined.AutoAwesome
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material.icons.outlined.ContentPaste
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material.icons.outlined.DragIndicator
import androidx.compose.material.icons.outlined.ErrorOutline
import androidx.compose.material.icons.outlined.ExpandLess
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.FileOpen
import androidx.compose.material.icons.outlined.FilterNone
import androidx.compose.material.icons.outlined.ForkRight
import androidx.compose.material.icons.outlined.Save
import androidx.compose.material.icons.outlined.WarningAmber
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.zIndex
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.app.LocalPlatform
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.domain.Fmt
import com.bitlakelab.cavstudio.model.ActivationFunction
import com.bitlakelab.cavstudio.model.Analysis
import com.bitlakelab.cavstudio.model.AnalyzeRequest
import com.bitlakelab.cavstudio.model.Architecture
import com.bitlakelab.cavstudio.model.ArchitectureSpec
import com.bitlakelab.cavstudio.model.InputSpec
import com.bitlakelab.cavstudio.model.Layer
import com.bitlakelab.cavstudio.model.LayerAnalysis
import com.bitlakelab.cavstudio.model.MlpActivation
import com.bitlakelab.cavstudio.model.Norm2dKind
import com.bitlakelab.cavstudio.model.NormKind
import com.bitlakelab.cavstudio.model.PoolKind
import com.bitlakelab.cavstudio.model.PrettyJson
import com.bitlakelab.cavstudio.model.Recipes
import com.bitlakelab.cavstudio.model.RnnCell
import com.bitlakelab.cavstudio.model.Rope
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.model.Template
import com.bitlakelab.cavstudio.model.children
import com.bitlakelab.cavstudio.model.isGroup
import com.bitlakelab.cavstudio.resources.*
import com.bitlakelab.cavstudio.ui.LocalExpert
import com.bitlakelab.cavstudio.ui.LocalNotifier
import com.bitlakelab.cavstudio.ui.ScreenHeader
import com.bitlakelab.cavstudio.ui.color
import com.bitlakelab.cavstudio.ui.components.Caption
import com.bitlakelab.cavstudio.ui.components.ConfirmDialog
import com.bitlakelab.cavstudio.ui.components.Field
import com.bitlakelab.cavstudio.ui.components.FieldSlot
import com.bitlakelab.cavstudio.ui.components.FilterChips
import com.bitlakelab.cavstudio.ui.components.FormRow
import com.bitlakelab.cavstudio.ui.components.InfoNote
import com.bitlakelab.cavstudio.ui.components.KeyValue
import com.bitlakelab.cavstudio.ui.components.LabeledSwitch
import com.bitlakelab.cavstudio.ui.components.ListFilter
import com.bitlakelab.cavstudio.ui.components.ListFooter
import com.bitlakelab.cavstudio.ui.components.ListStatus
import com.bitlakelab.cavstudio.ui.components.LoadMoreTrigger
import com.bitlakelab.cavstudio.ui.components.Mono
import com.bitlakelab.cavstudio.ui.components.NumberField
import com.bitlakelab.cavstudio.ui.components.OptionalIntField
import com.bitlakelab.cavstudio.ui.components.Panel
import com.bitlakelab.cavstudio.ui.components.PrimaryButton
import com.bitlakelab.cavstudio.ui.components.SearchBar
import com.bitlakelab.cavstudio.ui.components.SecondaryButton
import com.bitlakelab.cavstudio.ui.components.Segmented
import com.bitlakelab.cavstudio.ui.components.Select
import com.bitlakelab.cavstudio.ui.components.SmallIconButton
import com.bitlakelab.cavstudio.ui.components.SortMenu
import com.bitlakelab.cavstudio.ui.components.Tag
import com.bitlakelab.cavstudio.ui.components.collect
import com.bitlakelab.cavstudio.ui.components.parseDouble
import com.bitlakelab.cavstudio.ui.components.parseInt
import com.bitlakelab.cavstudio.ui.components.rememberPagedList
import com.bitlakelab.cavstudio.ui.description
import com.bitlakelab.cavstudio.ui.label
import com.bitlakelab.cavstudio.ui.theme.Brand
import com.bitlakelab.cavstudio.ui.title
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject
import org.jetbrains.compose.resources.getString
import org.jetbrains.compose.resources.stringResource
import kotlin.math.roundToInt

/**
 * One block of the editor with a stable id, so it keeps its identity while it moves. A group
 * ([Layer.Residual], [Layer.Repeat]) keeps its inner blocks in [children] (its [layer]'s own list
 * stays empty); [toLayer] puts them back.
 */
data class Block(val id: Long, val layer: Layer, val children: List<Block> = emptyList()) {
    fun toLayer(): Layer = when (layer) {
        is Layer.Residual -> Layer.Residual(children.map { it.toLayer() })
        is Layer.Repeat -> layer.copy(layers = children.map { it.toLayer() })
        else -> layer
    }

    val isGroup: Boolean get() = layer.isGroup
}

/** A group's layer without its inner layers (they live in [Block.children]). */
private fun Layer.shell(): Layer = when (this) {
    is Layer.Residual -> Layer.Residual(emptyList())
    is Layer.Repeat -> copy(layers = emptyList())
    else -> this
}

/** Tasks of contract v1, and the blocks it knew: a spec that only uses them is saved as schema 1. */
private val v1Tasks = setOf(Task.EmbeddingSgns, Task.EmbeddingContrastive, Task.Classifier)

private fun Layer.isV1(): Boolean = when (this) {
    is Layer.Embedding -> !scaleBySqrtDim
    Layer.MeanPool, Layer.LayerNorm, Layer.L2Normalize, is Layer.Linear, is Layer.Dropout -> true
    is Layer.Activation -> function == ActivationFunction.Relu || function == ActivationFunction.Gelu || function == ActivationFunction.Tanh
    else -> false
}

/** The architecture being edited: a tree of blocks. */
class ArchitectureEditor {
    var name by mutableStateOf("")
    var task by mutableStateOf(Task.EmbeddingSgns)
    var input by mutableStateOf<InputSpec?>(null)
    var blocks by mutableStateOf<List<Block>>(emptyList())
        private set

    /** What the next save records as `source`. */
    var source by mutableStateOf<String?>(null)

    /** The saved architecture this one came from, if any. */
    var baseId by mutableStateOf<String?>(null)
    var selected by mutableStateOf<Long?>(null)

    /** Groups shown folded. */
    val collapsed = mutableStateMapOf<Long, Boolean>()
    private var nextId = 1L

    /** Counts [load]s: each one is another architecture, whose analysis is not the last one's. */
    var loads by mutableIntStateOf(0)
        private set

    fun load(spec: ArchitectureSpec, source: String?, baseId: String? = null) {
        loads++
        name = spec.name
        task = spec.task
        input = spec.input
        blocks = spec.layers.map { wrap(it) }
        this.source = source
        this.baseId = baseId
        selected = null
        collapsed.clear()
    }

    private fun wrap(layer: Layer): Block = Block(nextId++, layer.shell(), layer.children.map { wrap(it) })

    private fun copyOf(block: Block): Block = Block(nextId++, block.layer, block.children.map { copyOf(it) })

    fun spec(): ArchitectureSpec {
        val layers = blocks.map { it.toLayer() }
        val v1 = input == null && task in v1Tasks && allLayers(layers).all { it.isV1() }
        return ArchitectureSpec(schema = if (v1) 1 else 2, name = name.ifBlank { "architecture" }, task = task, input = input, layers = layers)
    }

    fun find(id: Long, list: List<Block> = blocks): Block? {
        for (b in list) {
            if (b.id == id) return b
            find(id, b.children)?.let { return it }
        }
        return null
    }

    /** The group holding [id], or null at the top level. */
    fun parentOf(id: Long, list: List<Block> = blocks, parent: Long? = null): Long? {
        for (b in list) {
            if (b.id == id) return parent
            if (find(id, b.children) != null) return parentOf(id, b.children, b.id)
        }
        return null
    }

    /** The blocks next to [id] (its container). */
    fun siblings(id: Long): List<Block> = parentOf(id)?.let { find(it)?.children } ?: blocks

    private fun mapTree(list: List<Block>, f: (Block) -> Block): List<Block> = list.map { b ->
        val n = f(b)
        n.copy(children = mapTree(n.children, f))
    }

    private fun mapContainer(parent: Long?, f: (List<Block>) -> List<Block>) {
        blocks = if (parent == null) f(blocks) else mapTree(blocks) { b -> if (b.id == parent) b.copy(children = f(b.children)) else b }
    }

    /** Where [add] puts the next block: inside the selected group (open), after the selected block, or at the end. */
    fun target(): Pair<Long?, Int> {
        val sel = selected?.let { find(it) } ?: return null to blocks.size
        if (sel.isGroup && collapsed[sel.id] != true) return sel.id to sel.children.size
        val parent = parentOf(sel.id)
        val list = siblings(sel.id)
        return parent to list.indexOfFirst { it.id == sel.id } + 1
    }

    fun add(layer: Layer) {
        val block = wrap(layer)
        val (parent, at) = target()
        mapContainer(parent) { list -> list.toMutableList().apply { add(at.coerceIn(0, size), block) } }
        selected = block.id
    }

    fun remove(id: Long) {
        val removed = find(id) ?: return
        mapContainer(parentOf(id)) { list -> list.filterNot { it.id == id } }
        if (selected == id || selected?.let { find(it, removed.children) } != null) selected = null
    }

    fun move(id: Long, delta: Int): Boolean {
        val list = siblings(id)
        val i = list.indexOfFirst { it.id == id }
        val j = i + delta
        if (i < 0 || j !in list.indices) return false
        mapContainer(parentOf(id)) { l -> l.toMutableList().apply { add(j, removeAt(i)) } }
        return true
    }

    fun update(id: Long, layer: Layer) {
        blocks = mapTree(blocks) { b -> if (b.id == id) b.copy(layer = layer.shell()) else b }
    }

    /** Puts a copy of [id] (with its inner blocks) right after it. */
    fun duplicate(id: Long) {
        val block = find(id) ?: return
        val copy = copyOf(block)
        mapContainer(parentOf(id)) { list -> list.toMutableList().apply { add(indexOfFirst { it.id == id } + 1, copy) } }
        selected = copy.id
    }

    fun toggle(id: Long) {
        collapsed[id] = collapsed[id] != true
    }

    companion object {
        fun allLayers(layers: List<Layer>): List<Layer> = layers.flatMap { listOf(it) + allLayers(it.children) }
    }
}

/** The palette: one default block of each kind, in sections. */
val paletteSections: List<Pair<org.jetbrains.compose.resources.StringResource, List<Layer>>> = listOf(
    Res.string.palette_basic to listOf(
        Layer.Embedding(64), Layer.PositionalEmbedding(512), Layer.MeanPool, Layer.ClsPool, Layer.Linear(64), Layer.Activation(ActivationFunction.Gelu),
        Layer.LayerNorm, Layer.Norm(NormKind.Rms), Layer.Dropout(0.1f), Layer.L2Normalize,
    ),
    Res.string.palette_transformer to listOf(
        Layer.Attention(heads = 8, kvHeads = 8, rope = Rope(10_000f)), Layer.Mlp(1024, MlpActivation.Swiglu),
        Layer.Moe(experts = 8, topK = 2, hidden = 512, activation = MlpActivation.Swiglu), Layer.LmHead(tieEmbeddings = true),
    ),
    Res.string.palette_groups to listOf(Layer.Residual(emptyList()), Layer.Repeat(4, emptyList())),
    Res.string.palette_sequence to listOf(Layer.Recurrent(RnnCell.Lstm, 256), Layer.Ssm(state = 16, conv = 4, expand = 2)),
    Res.string.palette_vision_audio to listOf(
        Layer.PatchEmbed(16, 384), Layer.Conv2d(64, 3), Layer.Conv1d(64, 3), Layer.Norm2d(Norm2dKind.Batch), Layer.Pool2d(PoolKind.Max, 2),
        Layer.GlobalPool, Layer.Flatten, Layer.Upsample(2), Layer.UNet(64, 3, 2, listOf(2)),
    ),
)

/** Every block of the palette. */
val paletteLayers: List<Layer> = paletteSections.flatMap { it.second }

/** A spec from pasted or imported JSON (schema 1 or 2): a bare spec, or an object that carries one in `spec`. */
fun parseSpecJson(text: String): ArchitectureSpec {
    val element = PrettyJson.parseToJsonElement(text.trim())
    val obj = element.jsonObject
    val specObj = (obj["spec"] as? JsonObject) ?: obj
    return PrettyJson.decodeFromJsonElement(ArchitectureSpec.serializer(), specObj)
}

@Composable
fun ArchitecturesScreen(studio: Studio) {
    val notifier = LocalNotifier.current
    val platform = LocalPlatform.current
    val scope = rememberCoroutineScope()
    val editor = remember { ArchitectureEditor() }
    var vocabSize by remember { mutableIntStateOf(5000) }
    var numLabels by remember { mutableIntStateOf(4) }
    var analysis by remember { mutableStateOf<Analysis?>(null) }
    var analyzing by remember { mutableStateOf(false) }
    var deleting by remember { mutableStateOf<Architecture?>(null) }
    var catalog by remember { mutableStateOf(false) }
    val pickTitle = stringResource(Res.string.arch_import)

    val saved = rememberPagedList<Architecture>(studio = studio, initial = ListQuery(sort = "-created"), key = { it.id }) { q -> studio.api.architectures(q) }
    val savedPage by saved.collect()

    // an empty editor starts from the first template of the catalog
    LaunchedEffect(Unit) {
        if (editor.blocks.isEmpty()) {
            runCatching { studio.api.templates(ListQuery(limit = 1)).items.firstOrNull() }.getOrNull()?.let { t ->
                if (editor.blocks.isEmpty()) {
                    editor.load(t.spec, "template:${t.id}")
                    vocabSize = t.referenceVocab
                }
            }
        }
    }

    // another architecture loaded: the last analysis is not about it (an edit keeps it until the next one)
    LaunchedEffect(editor.loads) { analysis = null }
    val spec = editor.spec()
    LaunchedEffect(spec, vocabSize, numLabels) {
        if (spec.layers.isEmpty()) { analysis = null; return@LaunchedEffect }
        delay(300)
        analyzing = true
        analysis = runCatching {
            studio.catalog.analyze(
                AnalyzeRequest(spec, vocabSize, if (spec.task == Task.Classifier) numLabels else null, if (spec.task.trainable) Recipes.default(spec.task) else null),
            )
        }.getOrNull()
        analyzing = false
    }

    Column(Modifier.fillMaxSize()) {
        ScreenHeader(stringResource(Res.string.nav_architectures), stringResource(Res.string.arch_subtitle)) {
            SecondaryButton(stringResource(Res.string.arch_template), { catalog = true }, Modifier.testTag("arch-template"), icon = Icons.Outlined.AutoAwesome)
            SecondaryButton(stringResource(Res.string.arch_paste), {
                val text = platform.pasteText()
                runCatching { parseSpecJson(text.orEmpty()) }
                    .onSuccess { editor.load(it, "import"); scope.launch { notifier.info(getString(Res.string.arch_pasted)) } }
                    .onFailure { e -> scope.launch { notifier.info(getString(Res.string.arch_bad_json) + ": " + (e.message ?: "")) } }
            }, Modifier.testTag("arch-paste"), icon = Icons.Outlined.ContentPaste)
            SecondaryButton(pickTitle, {
                scope.launch {
                    val f = platform.pickTextFile(pickTitle, listOf("json")) ?: return@launch
                    runCatching { parseSpecJson(f.text) }
                        .onSuccess { editor.load(it, "import") }
                        .onFailure { e -> notifier.info(getString(Res.string.arch_bad_json) + ": " + (e.message ?: "")) }
                }
            }, icon = Icons.Outlined.FileOpen)
            SecondaryButton(stringResource(Res.string.arch_copy_json), {
                platform.copyText(PrettyJson.encodeToString(ArchitectureSpec.serializer(), editor.spec()))
                scope.launch { notifier.info(getString(Res.string.arch_copied)) }
            }, Modifier.testTag("arch-copy"), icon = Icons.Outlined.ContentCopy)
            PrimaryButton(stringResource(Res.string.action_save), {
                notifier.launch {
                    val source = editor.source ?: editor.baseId?.let { "fork:$it" } ?: "user"
                    val a = studio.catalog.saveArchitecture(editor.name.ifBlank { "architecture" }, editor.spec(), source)
                    editor.baseId = a.id
                    editor.source = null
                    saved.refresh()
                    notifier.info(getString(Res.string.arch_saved, a.name))
                }
            }, Modifier.testTag("arch-save"), enabled = analysis?.valid != false && editor.blocks.isNotEmpty(), icon = Icons.Outlined.Save)
        }
        Row(Modifier.fillMaxSize().padding(start = 28.dp, end = 28.dp, bottom = 24.dp), horizontalArrangement = Arrangement.spacedBy(16.dp)) {
            // saved architectures
            Column(Modifier.width(280.dp).fillMaxHeight(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Caption(stringResource(Res.string.arch_saved_title))
                var q by remember { mutableStateOf("") }
                SearchBar(q, { q = it; saved.search(it) }, stringResource(Res.string.arch_search), Modifier.fillMaxWidth(), tag = "arch-search")
                Row(verticalAlignment = Alignment.CenterVertically) {
                    SortMenu(
                        listOf(
                            "-created" to stringResource(Res.string.sort_newest), "name" to stringResource(Res.string.sort_name),
                            "params" to stringResource(Res.string.sort_params),
                        ),
                        savedPage.query.sort, { saved.setSort(it) }, tag = "arch-sort",
                    )
                }
                FilterChips(
                    listOf(
                        ListFilter(
                            "source", "",
                            listOf(
                                "template" to stringResource(Res.string.arch_source_template), "user" to stringResource(Res.string.arch_source_user),
                                "import" to stringResource(Res.string.arch_source_import), "fork" to stringResource(Res.string.arch_source_fork),
                            ),
                        ),
                    ),
                    savedPage.query, { k, v -> saved.setFilter(k, v) }, tagPrefix = "arch-filter",
                )
                LazyColumn(Modifier.weight(1f).fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    if (savedPage.items.isEmpty()) {
                        item {
                            ListStatus(savedPage, { saved.refresh() }) {
                                Text(stringResource(Res.string.arch_none_saved), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
                            }
                        }
                    }
                    items(savedPage.items, key = { it.id }) { a ->
                        Panel(Modifier.fillMaxWidth().testTag("arch-${a.id}"), highlighted = editor.baseId == a.id, onClick = { editor.load(a.spec, null, a.id) }, padding = PaddingValues(12.dp)) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Column(Modifier.weight(1f)) {
                                    Text(a.name, style = MaterialTheme.typography.titleSmall, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                    Text(
                                        a.spec.task.label() + " · " + a.source + (a.params?.let { " · " + Fmt.compact(it.toDouble()) } ?: ""),
                                        style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, maxLines = 1, overflow = TextOverflow.Ellipsis,
                                    )
                                }
                                SmallIconButton(Icons.Outlined.ForkRight, stringResource(Res.string.arch_duplicate), {
                                    notifier.launch {
                                        val name = a.name + " " + getString(Res.string.arch_copy_suffix)
                                        val copy = studio.catalog.saveArchitecture(name, a.spec.copy(name = name), "fork:${a.id}")
                                        editor.load(copy.spec, null, copy.id)
                                        saved.refresh()
                                    }
                                }, Modifier.testTag("arch-fork-${a.id}"))
                                SmallIconButton(Icons.Outlined.Delete, stringResource(Res.string.action_delete), { deleting = a })
                            }
                        }
                    }
                    item {
                        if (savedPage.hasMore) LoadMoreTrigger(saved)
                        ListFooter(savedPage, { saved.loadMore() }, tag = "arch-more")
                    }
                }
            }
            // editor
            Column(Modifier.weight(1f).fillMaxHeight()) {
                Panel(Modifier.fillMaxWidth()) {
                    FormRow {
                        Field(editor.name, { editor.name = it }, stringResource(Res.string.field_name), Modifier.weight(1f).testTag("arch-name"))
                        Select(stringResource(Res.string.arch_task), Task.entries, editor.task, { editor.task = it }, { it.label() }, Modifier.width(240.dp), tag = "arch-task")
                    }
                    Spacer(Modifier.height(8.dp))
                    InputEditor(editor.input, { editor.input = it })
                    Spacer(Modifier.height(6.dp))
                    Text(stringResource(taskRule(editor.task)), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
                }
                Spacer(Modifier.height(12.dp))
                BlockChain(editor, analysis, Modifier.weight(1f).fillMaxWidth())
            }
            // palette + analysis
            Column(Modifier.width(300.dp).fillMaxHeight().verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                AnalysisPanel(analysis, analyzing, editor.task, vocabSize, { vocabSize = it }, numLabels, { numLabels = it })
                Panel(Modifier.fillMaxWidth()) {
                    Caption(stringResource(Res.string.arch_palette))
                    Spacer(Modifier.height(4.dp))
                    val (parent, _) = editor.target()
                    val sel = editor.selected?.let { editor.find(it) }
                    Text(
                        when {
                            parent != null && sel?.id == parent -> stringResource(Res.string.arch_palette_into, sel.layer.title())
                            sel != null -> stringResource(Res.string.arch_palette_after, sel.layer.title())
                            else -> stringResource(Res.string.arch_palette_end)
                        },
                        style = MaterialTheme.typography.bodySmall, color = Brand.TextFaint, modifier = Modifier.testTag("palette-target"),
                    )
                    paletteSections.forEach { (title, layers) ->
                        Spacer(Modifier.height(10.dp))
                        Caption(stringResource(title))
                        Spacer(Modifier.height(4.dp))
                        layers.forEach { layer -> PaletteItem(layer) { editor.add(layer) } }
                    }
                }
            }
        }
    }

    if (catalog) {
        TemplateCatalogDialog(studio, onDismiss = { catalog = false }) { t, name ->
            editor.load(t.spec.copy(name = name), "template:${t.id}")
            vocabSize = t.referenceVocab
        }
    }
    deleting?.let { a ->
        ConfirmDialog(
            stringResource(Res.string.arch_delete_title, a.name), stringResource(Res.string.arch_delete_body), stringResource(Res.string.action_delete),
            onConfirm = {
                notifier.launch {
                    studio.catalog.deleteArchitecture(a.id)
                    saved.remove(a.id)
                    if (editor.baseId == a.id) editor.baseId = null
                }
            },
            onDismiss = { deleting = null }, danger = true,
        )
    }
}

fun taskRule(task: Task) = when (task) {
    Task.EmbeddingSgns -> Res.string.arch_rule_sgns
    Task.EmbeddingContrastive -> Res.string.arch_rule_contrastive
    Task.Classifier -> Res.string.arch_rule_classifier
    Task.CausalLm -> Res.string.arch_rule_causal_lm
    Task.ImageClassifier -> Res.string.arch_rule_image_classifier
    Task.ImageDiffusion -> Res.string.arch_rule_image_diffusion
    Task.SpeechToText -> Res.string.arch_rule_speech_to_text
}

private enum class InputKind { Auto, Tokens, Image, Audio }

/** What goes into the first layer: tokens (the default), an image or a spectrogram (design only). */
@Composable
private fun InputEditor(input: InputSpec?, onChange: (InputSpec?) -> Unit) {
    val kind = when (input) {
        null -> InputKind.Auto
        is InputSpec.Tokens -> InputKind.Tokens
        is InputSpec.Image -> InputKind.Image
        is InputSpec.Audio -> InputKind.Audio
    }
    FormRow(Modifier.testTag("input-row")) {
        Select(
            stringResource(Res.string.arch_input_kind), InputKind.entries, kind,
            { k ->
                onChange(
                    when (k) {
                        InputKind.Auto -> null
                        InputKind.Tokens -> InputSpec.Tokens(512)
                        InputKind.Image -> InputSpec.Image(3, 224, 224)
                        InputKind.Audio -> InputSpec.Audio(80, 3000)
                    },
                )
            },
            {
                stringResource(
                    when (it) {
                        InputKind.Auto -> Res.string.input_auto
                        InputKind.Tokens -> Res.string.input_tokens
                        InputKind.Image -> Res.string.input_image
                        InputKind.Audio -> Res.string.input_audio
                    },
                )
            },
            Modifier.width(220.dp), tag = "input-kind",
        )
        when (input) {
            null -> Unit
            is InputSpec.Tokens -> NumberField(input.maxLen, { onChange(InputSpec.Tokens(it)) }, stringResource(Res.string.input_max_len), parseInt(1, 1_048_576), Modifier.width(150.dp).testTag("input-max-len"))
            is InputSpec.Image -> {
                NumberField(input.channels, { onChange(input.copy(channels = it)) }, stringResource(Res.string.input_channels), parseInt(1, 64), Modifier.width(110.dp))
                NumberField(input.height, { onChange(input.copy(height = it)) }, stringResource(Res.string.input_height), parseInt(1, 8192), Modifier.width(110.dp))
                NumberField(input.width, { onChange(input.copy(width = it)) }, stringResource(Res.string.input_width), parseInt(1, 8192), Modifier.width(110.dp))
            }
            is InputSpec.Audio -> {
                NumberField(input.mels, { onChange(input.copy(mels = it)) }, stringResource(Res.string.input_mels), parseInt(1, 512), Modifier.width(110.dp))
                NumberField(input.frames, { onChange(input.copy(frames = it)) }, stringResource(Res.string.input_frames), parseInt(1, 100_000), Modifier.width(110.dp))
            }
        }
    }
}

@Composable
private fun PaletteItem(layer: Layer, onAdd: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().padding(vertical = 2.dp).clip(RoundedCornerShape(8.dp)).background(Brand.Panel).border(1.dp, Brand.Border, RoundedCornerShape(8.dp))
            .clickable(onClick = onAdd).testTag("palette-${layerKind(layer)}").padding(horizontal = 10.dp, vertical = 7.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(Modifier.size(6.dp, 18.dp).clip(RoundedCornerShape(3.dp)).background(layerColor(layer)))
        Spacer(Modifier.width(9.dp))
        Text(layer.title(), Modifier.weight(1f), style = MaterialTheme.typography.labelLarge, color = Brand.Text)
        Icon(Icons.Outlined.Add, null, Modifier.size(16.dp), tint = Brand.TextDim)
    }
}

fun layerKind(layer: Layer) = when (layer) {
    is Layer.Embedding -> "embedding"
    is Layer.PositionalEmbedding -> "positional_embedding"
    Layer.MeanPool -> "mean_pool"
    Layer.ClsPool -> "cls_pool"
    is Layer.Linear -> "linear"
    is Layer.Activation -> "activation"
    Layer.LayerNorm -> "layer_norm"
    is Layer.Norm -> "norm"
    is Layer.Dropout -> "dropout"
    Layer.L2Normalize -> "l2_normalize"
    is Layer.Attention -> "attention"
    is Layer.Mlp -> "mlp"
    is Layer.Moe -> "moe"
    is Layer.Recurrent -> "recurrent"
    is Layer.Ssm -> "ssm"
    is Layer.Residual -> "residual"
    is Layer.Repeat -> "repeat"
    is Layer.LmHead -> "lm_head"
    is Layer.PatchEmbed -> "patch_embed"
    is Layer.Conv2d -> "conv2d"
    is Layer.Conv1d -> "conv1d"
    is Layer.Norm2d -> "norm2d"
    is Layer.Pool2d -> "pool2d"
    Layer.GlobalPool -> "global_pool"
    Layer.Flatten -> "flatten"
    is Layer.Upsample -> "upsample"
    is Layer.UNet -> "u_net"
}

fun layerColor(layer: Layer): Color = when (layer) {
    is Layer.Embedding, is Layer.PositionalEmbedding -> Brand.Violet.copy(red = 0.55f, green = 0.35f)
    Layer.MeanPool, Layer.ClsPool, Layer.GlobalPool, is Layer.Pool2d, Layer.Flatten -> Brand.Blue
    is Layer.Linear, is Layer.LmHead -> Brand.Azure
    is Layer.Activation -> Brand.Cyan
    Layer.LayerNorm, is Layer.Norm, is Layer.Norm2d -> Color(0xFF7FDBFF)
    is Layer.Dropout -> Brand.Warn
    Layer.L2Normalize -> Brand.Good
    is Layer.Attention -> Color(0xFFB794F6)
    is Layer.Mlp, is Layer.Moe -> Color(0xFF63B3ED)
    is Layer.Recurrent, is Layer.Ssm -> Color(0xFF68D391)
    is Layer.Residual, is Layer.Repeat -> Brand.TextDim
    is Layer.PatchEmbed, is Layer.Conv2d, is Layer.Conv1d, is Layer.Upsample, is Layer.UNet -> Color(0xFFF6AD55)
}

/** Analysis rows by path; a v1 control answers no paths, so its top-level rows go by index. */
private fun analysisByPath(analysis: Analysis?): Map<String, LayerAnalysis> {
    val rows = analysis?.layers.orEmpty()
    return if (rows.any { it.path.isNotEmpty() }) rows.associateBy { it.path } else rows.associateBy { it.index.toString() }
}

/** The vertical chain of blocks: drag by the handle or use the arrows to reorder. */
@Composable
private fun BlockChain(editor: ArchitectureEditor, analysis: Analysis?, modifier: Modifier) {
    val infos = analysisByPath(analysis)
    Column(
        modifier.clip(RoundedCornerShape(12.dp)).background(Brand.Panel.copy(alpha = 0.6f)).border(1.dp, Brand.Border, RoundedCornerShape(12.dp))
            .verticalScroll(rememberScrollState()).padding(18.dp).testTag("block-chain"),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Endpoint(inputText(editor.input))
        BlockList(editor, editor.blocks, null, "", "", infos, connectors = true)
        Connector()
        val last = analysis?.layers?.lastOrNull { it.depth == 0 }
        Endpoint(stringResource(Res.string.arch_output) + (last?.outputShape?.let { "  $it" } ?: ""))
        if (editor.blocks.isEmpty()) {
            Spacer(Modifier.height(12.dp))
            Text(stringResource(Res.string.arch_empty_chain), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
        }
    }
}

@Composable
private fun inputText(input: InputSpec?): String = when (input) {
    null -> stringResource(Res.string.arch_input)
    is InputSpec.Tokens -> stringResource(Res.string.arch_input_tokens, input.maxLen.toString())
    is InputSpec.Image -> stringResource(Res.string.arch_input_image, "${input.channels}×${input.height}×${input.width}")
    is InputSpec.Audio -> stringResource(Res.string.arch_input_audio, "${input.mels}×${input.frames}")
}

/**
 * The blocks of one container (the top level or a group), reorderable by drag within it. [path]
 * is the editor's position (`2.0.1`, for tags); [analysisPath] the analysis's (`2.r0.1`).
 */
@Composable
private fun BlockList(
    editor: ArchitectureEditor,
    list: List<Block>,
    parent: Long?,
    path: String,
    analysisPath: String,
    infos: Map<String, LayerAnalysis>,
    connectors: Boolean,
) {
    val heights = remember { mutableStateMapOf<Long, Int>() }
    var dragging by remember { mutableStateOf<Long?>(null) }
    var dragOffset by remember { mutableStateOf(0f) }
    val gap = with(androidx.compose.ui.platform.LocalDensity.current) { (if (connectors) 18.dp else 8.dp).toPx() }
    list.forEachIndexed { index, block ->
        key(block.id) {
            if (connectors) Connector() else Spacer(Modifier.height(8.dp))
            val isDragging = dragging == block.id
            val p = if (path.isEmpty()) "$index" else "$path.$index"
            val ap = if (analysisPath.isEmpty()) "$index" else "$analysisPath.$index"
            Box(
                Modifier.fillMaxWidth()
                    .onGloballyPositioned { heights[block.id] = it.size.height }
                    .zIndex(if (isDragging) 1f else 0f)
                    .offset { IntOffset(0, if (isDragging) dragOffset.roundToInt() else 0) },
            ) {
                val handle = Modifier.pointerInput(block.id) {
                    detectDragGestures(
                        onDragStart = { dragging = block.id; dragOffset = 0f; editor.selected = block.id },
                        onDragEnd = { dragging = null; dragOffset = 0f },
                        onDragCancel = { dragging = null; dragOffset = 0f },
                    ) { change, amount ->
                        change.consume()
                        dragOffset += amount.y
                        val siblings = editor.siblings(block.id)
                        val i = siblings.indexOfFirst { it.id == block.id }
                        val next = siblings.getOrNull(i + 1)
                        val prev = siblings.getOrNull(i - 1)
                        if (next != null && dragOffset > ((heights[next.id] ?: 0) + gap) / 2) {
                            if (editor.move(block.id, 1)) dragOffset -= (heights[next.id] ?: 0) + gap
                        } else if (prev != null && dragOffset < -((heights[prev.id] ?: 0) + gap) / 2) {
                            if (editor.move(block.id, -1)) dragOffset += (heights[prev.id] ?: 0) + gap
                        }
                    }
                }
                if (block.isGroup) {
                    GroupCard(editor, block, index, list.size, p, ap, infos, isDragging, handle)
                } else {
                    val lastOfClassifier = parent == null && index == list.size - 1 && editor.task == Task.Classifier
                    BlockCard(editor, block, index, list.size, p, infos[ap], isDragging, handle, lastOfClassifier)
                }
            }
        }
    }
}

@Composable
private fun Endpoint(text: String) {
    Box(Modifier.clip(RoundedCornerShape(50)).background(Brand.SurfaceHigher).border(1.dp, Brand.BorderStrong, RoundedCornerShape(50)).padding(horizontal = 14.dp, vertical = 5.dp)) {
        Mono(text, color = Brand.TextDim, size = 11.5f)
    }
}

@Composable
private fun Connector() {
    Box(Modifier.width(2.dp).height(18.dp).background(Brand.BorderStrong))
}

@Composable
private fun BlockTools(editor: ArchitectureEditor, block: Block, index: Int, count: Int, path: String) {
    SmallIconButton(Icons.Outlined.FilterNone, stringResource(Res.string.arch_duplicate), { editor.duplicate(block.id) }, Modifier.testTag("dup-$path"))
    Column {
        SmallIconButton(Icons.Outlined.ArrowUpward, stringResource(Res.string.arch_move_up), { editor.move(block.id, -1) }, Modifier.testTag("up-$path"), enabled = index > 0)
        SmallIconButton(Icons.Outlined.ArrowDownward, stringResource(Res.string.arch_move_down), { editor.move(block.id, 1) }, Modifier.testTag("down-$path"), enabled = index < count - 1)
    }
    SmallIconButton(Icons.Outlined.Close, stringResource(Res.string.action_remove), { editor.remove(block.id) }, Modifier.padding(end = 6.dp).testTag("remove-$path"))
}

@Composable
private fun InfoLine(info: LayerAnalysis?) {
    if (info == null) return
    Mono(info.outputShape, color = Brand.Cyan, size = 11.5f, maxLines = 1)
    Spacer(Modifier.width(10.dp))
    Mono(Fmt.compact(info.params.toDouble()) + " params", color = Brand.TextFaint, size = 11.5f, maxLines = 1)
}

/** A group: its header (count for a Repeat, fold, tools) and, unfolded, its blocks indented. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun GroupCard(
    editor: ArchitectureEditor,
    block: Block,
    index: Int,
    count: Int,
    path: String,
    analysisPath: String,
    infos: Map<String, LayerAnalysis>,
    dragging: Boolean,
    handle: Modifier,
) {
    val layer = block.layer
    val selected = editor.selected == block.id
    val folded = editor.collapsed[block.id] == true
    val color = if (layer is Layer.Repeat) Brand.Accent else Brand.Cyan
    Column(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(11.dp))
            .background(if (dragging) Brand.SurfaceHigher else Brand.Surface.copy(alpha = 0.7f))
            .border(1.dp, if (selected || dragging) color.copy(alpha = 0.8f) else Brand.BorderStrong, RoundedCornerShape(11.dp))
            .testTag("block-$path"),
    ) {
        Row(
            Modifier.fillMaxWidth().clickable { editor.selected = if (selected) null else block.id }.padding(vertical = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(Modifier.width(5.dp).height(40.dp).background(color))
            Icon(Icons.Outlined.DragIndicator, stringResource(Res.string.arch_drag), handle.padding(horizontal = 6.dp).size(20.dp).testTag("drag-$path"), tint = Brand.TextFaint)
            SmallIconButton(
                if (folded) Icons.Outlined.ExpandMore else Icons.Outlined.ExpandLess,
                stringResource(if (folded) Res.string.arch_unfold else Res.string.arch_fold),
                { editor.toggle(block.id) }, Modifier.testTag("toggle-$path"),
            )
            Column(Modifier.weight(1f).padding(vertical = 4.dp)) {
                // wraps rather than squeezing the figures when the card is narrow (nested groups)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Mono(path, color = color, size = 11.5f, modifier = Modifier.align(Alignment.CenterVertically))
                    Text(layer.title(), Modifier.align(Alignment.CenterVertically), style = MaterialTheme.typography.titleSmall, color = Brand.Text)
                    Text(
                        stringResource(Res.string.arch_group_blocks, block.children.size.toString()),
                        Modifier.align(Alignment.CenterVertically), style = MaterialTheme.typography.labelSmall, color = Brand.TextFaint,
                    )
                    Row(Modifier.align(Alignment.CenterVertically), verticalAlignment = Alignment.CenterVertically) { InfoLine(infos[analysisPath]) }
                }
                Text(layer.description(), style = MaterialTheme.typography.bodySmall, color = Brand.TextFaint, maxLines = 1, overflow = TextOverflow.Ellipsis)
                if (layer is Layer.Repeat) {
                    Spacer(Modifier.height(4.dp))
                    NumberField(layer.count, { editor.update(block.id, layer.copy(count = it)) }, stringResource(Res.string.arch_repeat_count), parseInt(1, 1024), Modifier.width(110.dp).testTag("count-$path"))
                }
            }
            BlockTools(editor, block, index, count, path)
        }
        if (!folded) {
            Column(
                Modifier.fillMaxWidth().padding(start = 18.dp, end = 10.dp, bottom = 10.dp)
                    .border(width = 0.dp, color = Color.Transparent),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                val inner = if (layer is Layer.Repeat) "$analysisPath.r0" else analysisPath
                BlockList(editor, block.children, block.id, path, inner, infos, connectors = false)
                if (block.children.isEmpty()) {
                    Spacer(Modifier.height(6.dp))
                    Text(stringResource(Res.string.arch_group_empty), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, modifier = Modifier.testTag("group-empty-$path"))
                }
            }
        }
    }
}

@Composable
private fun BlockCard(
    editor: ArchitectureEditor,
    block: Block,
    index: Int,
    count: Int,
    path: String,
    info: LayerAnalysis?,
    dragging: Boolean,
    handle: Modifier,
    lastOfClassifier: Boolean,
) {
    val layer = block.layer
    val selected = editor.selected == block.id
    val color = layerColor(layer)
    Row(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(11.dp))
            .background(if (dragging) Brand.SurfaceHigher else Brand.Surface)
            .border(1.dp, if (selected || dragging) color.copy(alpha = 0.8f) else Brand.Border, RoundedCornerShape(11.dp))
            .clickable { editor.selected = if (selected) null else block.id }
            .testTag("block-$path"),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(Modifier.width(5.dp).height(72.dp).background(color))
        Icon(Icons.Outlined.DragIndicator, stringResource(Res.string.arch_drag), handle.padding(horizontal = 6.dp).size(20.dp).testTag("drag-$path"), tint = Brand.TextFaint)
        Column(Modifier.weight(1f).padding(vertical = 10.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Mono(path.substringAfterLast('.').toInt().plus(1).toString(), color = color, size = 11.5f)
                Spacer(Modifier.width(8.dp))
                Text(layer.title(), style = MaterialTheme.typography.titleSmall, color = Brand.Text)
                Spacer(Modifier.width(10.dp))
                InfoLine(info)
            }
            Text(layer.description(), style = MaterialTheme.typography.bodySmall, color = Brand.TextFaint, maxLines = 1, overflow = TextOverflow.Ellipsis)
            BlockParams(layer, lastOfClassifier, path) { editor.update(block.id, it) }
        }
        BlockTools(editor, block, index, count, path)
    }
}

private val F = Modifier.width(124.dp)

/** The block's fields; every control sits in a field slot so a row lines up. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun BlockParams(layer: Layer, lastOfClassifier: Boolean, path: String, onChange: (Layer) -> Unit) {
    val expert = LocalExpert.current
    @Composable
    fun Toggle(label: String, value: Boolean, tag: String, set: (Boolean) -> Unit) {
        FieldSlot(Modifier.width(150.dp)) { LabeledSwitch(label, value, set, Modifier.fillMaxWidth(), tag = "$tag-$path") }
    }
    @Composable
    fun IntParam(value: Int, label: String, min: Int, max: Int, tag: String? = null, supporting: String? = null, set: (Int) -> Unit) {
        NumberField(value, set, label, parseInt(min, max), F.let { if (tag != null) it.testTag("$tag-$path") else it }, supporting = supporting)
    }
    val content: @Composable () -> Unit = {
        when (layer) {
            is Layer.Embedding -> {
                IntParam(layer.dim, stringResource(Res.string.arch_dim), 1, 65_536, "dim") { onChange(layer.copy(dim = it)) }
                if (expert || layer.scaleBySqrtDim) Toggle("× √dim", layer.scaleBySqrtDim, "scale") { onChange(layer.copy(scaleBySqrtDim = it)) }
            }
            is Layer.PositionalEmbedding -> IntParam(layer.maxLen, "max_len", 1, 1_048_576) { onChange(layer.copy(maxLen = it)) }
            is Layer.Linear -> {
                IntParam(layer.out, stringResource(Res.string.arch_out), 0, 1_048_576, "out", if (lastOfClassifier) stringResource(Res.string.arch_out_labels) else null) { onChange(layer.copy(out = it)) }
                Toggle(stringResource(Res.string.arch_bias), layer.bias, "bias") { onChange(layer.copy(bias = it)) }
            }
            is Layer.Activation -> FieldSlot { Segmented(ActivationFunction.entries, layer.function, { onChange(Layer.Activation(it)) }, { it.label() }) }
            is Layer.Norm -> {
                FieldSlot { Segmented(NormKind.entries, layer.kind, { onChange(layer.copy(kind = it)) }, { it.label() }, tagPrefix = "norm-$path") }
                if (expert) NumberField(layer.eps.toDouble(), { onChange(layer.copy(eps = it.toFloat())) }, "eps", parseDouble(0.0, 0.1), F)
            }
            is Layer.Dropout -> NumberField(layer.p.toDouble(), { onChange(Layer.Dropout(it.toFloat())) }, "p", parseDouble(0.0, 0.95), F)
            is Layer.Attention -> {
                IntParam(layer.heads, stringResource(Res.string.arch_heads), 1, 512, "heads") { onChange(layer.copy(heads = it)) }
                IntParam(layer.kvHeads, stringResource(Res.string.arch_kv_heads), 1, 512, "kv-heads") { onChange(layer.copy(kvHeads = it)) }
                if (expert || layer.headDim != null) OptionalIntField(layer.headDim, { onChange(layer.copy(headDim = it)) }, stringResource(Res.string.arch_head_dim), 1, 1024, F)
                Toggle(stringResource(Res.string.arch_causal), layer.causal, "causal") { onChange(layer.copy(causal = it)) }
                Toggle("RoPE", layer.rope != null, "rope") { onChange(layer.copy(rope = if (it) Rope(10_000f) else null)) }
                layer.rope?.let { r ->
                    if (expert) NumberField(r.theta.toDouble(), { onChange(layer.copy(rope = Rope(it.toFloat()))) }, "θ", parseDouble(1.0, 1e9), F)
                }
                if (expert || layer.window != null) OptionalIntField(layer.window, { onChange(layer.copy(window = it)) }, stringResource(Res.string.arch_window), 1, 1_048_576, F)
                if (layer.window != null && (expert || layer.windowAhead != null)) OptionalIntField(layer.windowAhead, { onChange(layer.copy(windowAhead = it)) }, stringResource(Res.string.arch_window_ahead), 0, 1_048_576, F)
                if (expert || layer.qkNorm) Toggle("QK-norm", layer.qkNorm, "qk-norm") { onChange(layer.copy(qkNorm = it)) }
                if (expert || layer.bias) Toggle(stringResource(Res.string.arch_bias), layer.bias, "attn-bias") { onChange(layer.copy(bias = it)) }
            }
            is Layer.Mlp -> {
                IntParam(layer.hidden, stringResource(Res.string.arch_hidden), 1, 1_048_576, "hidden") { onChange(layer.copy(hidden = it)) }
                Select(stringResource(Res.string.arch_activation), MlpActivation.entries, layer.activation, { onChange(layer.copy(activation = it)) }, { it.label() }, Modifier.width(140.dp), tag = "mlp-act-$path")
                if (expert || layer.bias) Toggle(stringResource(Res.string.arch_bias), layer.bias, "mlp-bias") { onChange(layer.copy(bias = it)) }
            }
            is Layer.Moe -> {
                IntParam(layer.experts, stringResource(Res.string.arch_experts), 1, 1024, "experts") { onChange(layer.copy(experts = it)) }
                IntParam(layer.topK, "top_k", 1, 64, "top-k") { onChange(layer.copy(topK = it)) }
                IntParam(layer.hidden, stringResource(Res.string.arch_hidden), 1, 1_048_576) { onChange(layer.copy(hidden = it)) }
                Select(stringResource(Res.string.arch_activation), MlpActivation.entries, layer.activation, { onChange(layer.copy(activation = it)) }, { it.label() }, Modifier.width(140.dp))
                IntParam(layer.sharedExperts, stringResource(Res.string.arch_shared_experts), 0, 64) { onChange(layer.copy(sharedExperts = it)) }
            }
            is Layer.Recurrent -> {
                FieldSlot { Segmented(RnnCell.entries, layer.cell, { onChange(layer.copy(cell = it)) }, { it.label() }) }
                IntParam(layer.hidden, stringResource(Res.string.arch_hidden), 1, 65_536) { onChange(layer.copy(hidden = it)) }
            }
            is Layer.Ssm -> {
                IntParam(layer.state, stringResource(Res.string.arch_ssm_state), 1, 1024) { onChange(layer.copy(state = it)) }
                IntParam(layer.conv, stringResource(Res.string.arch_ssm_conv), 1, 64) { onChange(layer.copy(conv = it)) }
                IntParam(layer.expand, stringResource(Res.string.arch_ssm_expand), 1, 16) { onChange(layer.copy(expand = it)) }
            }
            is Layer.LmHead -> Toggle(stringResource(Res.string.arch_tie), layer.tieEmbeddings, "tie") { onChange(layer.copy(tieEmbeddings = it)) }
            is Layer.PatchEmbed -> {
                IntParam(layer.patch, stringResource(Res.string.arch_patch), 1, 256) { onChange(layer.copy(patch = it)) }
                IntParam(layer.dim, stringResource(Res.string.arch_dim), 1, 65_536) { onChange(layer.copy(dim = it)) }
            }
            is Layer.Conv2d -> {
                IntParam(layer.out, stringResource(Res.string.arch_channels_out), 1, 65_536) { onChange(layer.copy(out = it)) }
                IntParam(layer.kernel, stringResource(Res.string.arch_kernel), 1, 31) { onChange(layer.copy(kernel = it)) }
                IntParam(layer.stride, stringResource(Res.string.arch_stride), 1, 16) { onChange(layer.copy(stride = it)) }
                if (expert || layer.padding != null) OptionalIntField(layer.padding, { onChange(layer.copy(padding = it)) }, stringResource(Res.string.arch_padding), 0, 31, F)
                if (expert || !layer.bias) Toggle(stringResource(Res.string.arch_bias), layer.bias, "conv-bias") { onChange(layer.copy(bias = it)) }
            }
            is Layer.Conv1d -> {
                IntParam(layer.out, stringResource(Res.string.arch_channels_out), 1, 65_536) { onChange(layer.copy(out = it)) }
                IntParam(layer.kernel, stringResource(Res.string.arch_kernel), 1, 31) { onChange(layer.copy(kernel = it)) }
                IntParam(layer.stride, stringResource(Res.string.arch_stride), 1, 16) { onChange(layer.copy(stride = it)) }
                if (expert || layer.padding != null) OptionalIntField(layer.padding, { onChange(layer.copy(padding = it)) }, stringResource(Res.string.arch_padding), 0, 31, F)
                if (expert || !layer.bias) Toggle(stringResource(Res.string.arch_bias), layer.bias, "conv-bias") { onChange(layer.copy(bias = it)) }
            }
            is Layer.Norm2d -> {
                FieldSlot { Segmented(Norm2dKind.entries, layer.kind, { onChange(layer.copy(kind = it, groups = if (it == Norm2dKind.Group) layer.groups ?: 32 else null)) }, { it.label() }) }
                if (layer.kind == Norm2dKind.Group) OptionalIntField(layer.groups, { onChange(layer.copy(groups = it)) }, stringResource(Res.string.arch_groups), 1, 1024, F)
            }
            is Layer.Pool2d -> {
                FieldSlot { Segmented(PoolKind.entries, layer.kind, { onChange(layer.copy(kind = it)) }, { it.label() }) }
                IntParam(layer.kernel, stringResource(Res.string.arch_kernel), 1, 31) { onChange(layer.copy(kernel = it)) }
                OptionalIntField(layer.stride, { onChange(layer.copy(stride = it)) }, stringResource(Res.string.arch_stride), 1, 31, F)
            }
            is Layer.Upsample -> IntParam(layer.factor, stringResource(Res.string.arch_factor), 1, 16) { onChange(layer.copy(factor = it)) }
            is Layer.UNet -> {
                IntParam(layer.channels, stringResource(Res.string.arch_channels), 1, 4096) { onChange(layer.copy(channels = it)) }
                IntParam(layer.levels, stringResource(Res.string.arch_levels), 1, 8) { onChange(layer.copy(levels = it)) }
                IntParam(layer.blocksPerLevel, stringResource(Res.string.arch_blocks_per_level), 1, 8) { onChange(layer.copy(blocksPerLevel = it)) }
                var text by remember(path) { mutableStateOf(layer.attentionLevels.joinToString(", ")) }
                Field(text, { t ->
                    text = t
                    val levels = t.split(',', ' ').mapNotNull { it.trim().toIntOrNull() }
                    onChange(layer.copy(attentionLevels = levels))
                }, stringResource(Res.string.arch_attention_levels), Modifier.width(160.dp), mono = true, placeholder = "1, 2")
            }
            Layer.MeanPool, Layer.ClsPool, Layer.LayerNorm, Layer.L2Normalize, Layer.GlobalPool, Layer.Flatten, is Layer.Residual, is Layer.Repeat -> Unit
        }
    }
    val hasFields = when (layer) {
        Layer.MeanPool, Layer.ClsPool, Layer.LayerNorm, Layer.L2Normalize, Layer.GlobalPool, Layer.Flatten, is Layer.Residual, is Layer.Repeat -> false
        else -> true
    }
    if (hasFields) {
        FlowRow(
            Modifier.padding(top = 6.dp, end = 8.dp).testTag("params-$path"),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) { content() }
    }
}

@Composable
private fun AnalysisPanel(
    analysis: Analysis?,
    analyzing: Boolean,
    task: Task,
    vocabSize: Int,
    onVocab: (Int) -> Unit,
    numLabels: Int,
    onLabels: (Int) -> Unit,
) {
    Panel(Modifier.fillMaxWidth().testTag("analysis")) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Caption(stringResource(Res.string.arch_analysis), Modifier.weight(1f))
            if (analyzing) Text("…", color = Brand.TextFaint)
        }
        Spacer(Modifier.height(8.dp))
        FormRow(spacing = 8) {
            NumberField(vocabSize, onVocab, stringResource(Res.string.arch_vocab_size), parseInt(2, 2_000_000), Modifier.weight(1f).testTag("analysis-vocab"))
            if (task == Task.Classifier) NumberField(numLabels, onLabels, stringResource(Res.string.arch_num_labels), parseInt(2, 10_000), Modifier.weight(1f))
        }
        Spacer(Modifier.height(10.dp))
        if (analysis == null) {
            Text(stringResource(Res.string.arch_no_analysis), style = MaterialTheme.typography.bodySmall, color = Brand.TextFaint)
        } else {
            AnalysisFacts(analysis)
            Spacer(Modifier.height(10.dp))
            LayerTree(analysis)
        }
        Spacer(Modifier.height(10.dp))
        InfoNote(stringResource(Res.string.arch_share_note))
    }
}

/** Parameters, cost and what can train it; used by the editor and the template catalog. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun AnalysisFacts(analysis: Analysis) {
    Text(
        Fmt.compact(analysis.params.toDouble()),
        style = MaterialTheme.typography.headlineMedium, color = if (analysis.valid) Brand.Text else Brand.TextFaint,
        modifier = Modifier.testTag("analysis-params"),
    )
    Text(stringResource(Res.string.arch_params_total), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
    Spacer(Modifier.height(8.dp))
    if (analysis.activeParams > 0 && analysis.activeParams != analysis.params) {
        KeyValue(stringResource(Res.string.arch_active_params), Fmt.compact(analysis.activeParams.toDouble()), Modifier.testTag("analysis-active"))
    }
    KeyValue(stringResource(Res.string.arch_flops), Fmt.compact(analysis.flopsPerExample.toDouble()))
    KeyValue(stringResource(Res.string.arch_memory), Fmt.bytes(analysis.trainMemoryBytes))
    analysis.kvCacheBytesPerToken?.let { KeyValue(stringResource(Res.string.arch_kv_cache), Fmt.bytes(it) + " / token", Modifier.testTag("analysis-kv")) }
    analysis.suggestedTokens?.let { KeyValue(stringResource(Res.string.arch_suggested_tokens), Fmt.compact(it.toDouble()), Modifier.testTag("analysis-tokens")) }
    Spacer(Modifier.height(8.dp))
    TrainableBadges(analysis.trainableWith, Modifier.testTag("analysis-trainable"))
    analysis.errors.forEach { e -> Issue(e, Brand.Bad, Icons.Outlined.ErrorOutline) }
    analysis.warnings.forEach { w -> Issue(w, Brand.Warn, Icons.Outlined.WarningAmber) }
    if (analysis.valid && analysis.errors.isEmpty() && analysis.trainableWith.isNotEmpty()) {
        Spacer(Modifier.height(6.dp))
        Text(stringResource(Res.string.arch_valid), style = MaterialTheme.typography.labelMedium, color = Brand.Good, modifier = Modifier.testTag("analysis-valid"))
    }
}

/** "Nativo", "PyTorch" badges, or "solo diseño" when no engine trains it yet. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun TrainableBadges(engines: List<com.bitlakelab.cavstudio.model.EngineKind>, modifier: Modifier = Modifier) {
    FlowRow(modifier, horizontalArrangement = Arrangement.spacedBy(5.dp), verticalArrangement = Arrangement.spacedBy(5.dp)) {
        if (engines.isEmpty()) {
            Tag(stringResource(Res.string.design_only), color = Brand.TextFaint)
        } else {
            engines.forEach { Tag(it.label(), color = it.color) }
        }
    }
}

/** The analysis rows as a tree: path, kind, output shape and parameters. */
@Composable
fun LayerTree(analysis: Analysis, max: Int = 300) {
    if (analysis.layers.isEmpty()) return
    Caption(stringResource(Res.string.arch_layer_tree))
    Spacer(Modifier.height(4.dp))
    Column(Modifier.fillMaxWidth().testTag("layer-tree")) {
        analysis.layers.take(max).forEach { l ->
            Row(Modifier.fillMaxWidth().padding(start = (l.depth * 12).dp, top = 1.dp, bottom = 1.dp), verticalAlignment = Alignment.CenterVertically) {
                Mono(l.path.ifEmpty { l.index.toString() }, color = Brand.TextFaint, size = 10.5f, modifier = Modifier.width(64.dp), maxLines = 1)
                Text(l.kind, Modifier.weight(1f), style = MaterialTheme.typography.labelMedium, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Mono(l.outputShape, color = Brand.Cyan, size = 10.5f, maxLines = 1)
                Spacer(Modifier.width(6.dp))
                Mono(Fmt.compact(l.params.toDouble()), color = Brand.TextDim, size = 10.5f, modifier = Modifier.width(52.dp), maxLines = 1)
            }
        }
        if (analysis.layers.size > max) Text("…", color = Brand.TextFaint)
    }
}

@Composable
private fun Issue(text: String, color: Color, icon: androidx.compose.ui.graphics.vector.ImageVector) {
    Row(Modifier.fillMaxWidth().padding(top = 6.dp).testTag("analysis-issue"), verticalAlignment = Alignment.Top) {
        Icon(icon, null, Modifier.size(15.dp).padding(top = 2.dp), tint = color)
        Spacer(Modifier.width(6.dp))
        Text(text, style = MaterialTheme.typography.bodySmall, color = color)
    }
}
