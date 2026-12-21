package com.bitlakelab.cavstudio.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.ArrowDownward
import androidx.compose.material.icons.outlined.ArrowUpward
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material.icons.outlined.ContentPaste
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material.icons.outlined.DragIndicator
import androidx.compose.material.icons.outlined.FileOpen
import androidx.compose.material.icons.outlined.ForkRight
import androidx.compose.material.icons.outlined.Save
import androidx.compose.material.icons.outlined.WarningAmber
import androidx.compose.material.icons.outlined.ErrorOutline
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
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
import com.bitlakelab.cavstudio.app.LocalPlatform
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.domain.Fmt
import com.bitlakelab.cavstudio.model.ActivationFunction
import com.bitlakelab.cavstudio.model.Analysis
import com.bitlakelab.cavstudio.model.AnalyzeRequest
import com.bitlakelab.cavstudio.model.Architecture
import com.bitlakelab.cavstudio.model.ArchitectureSpec
import com.bitlakelab.cavstudio.model.Layer
import com.bitlakelab.cavstudio.model.PrettyJson
import com.bitlakelab.cavstudio.model.Recipes
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.model.Template
import com.bitlakelab.cavstudio.resources.*
import com.bitlakelab.cavstudio.ui.LocalNotifier
import com.bitlakelab.cavstudio.ui.ScreenHeader
import com.bitlakelab.cavstudio.ui.components.Caption
import com.bitlakelab.cavstudio.ui.components.ConfirmDialog
import com.bitlakelab.cavstudio.ui.components.Field
import com.bitlakelab.cavstudio.ui.components.InfoNote
import com.bitlakelab.cavstudio.ui.components.KeyValue
import com.bitlakelab.cavstudio.ui.components.LabeledSwitch
import com.bitlakelab.cavstudio.ui.components.Mono
import com.bitlakelab.cavstudio.ui.components.NumberField
import com.bitlakelab.cavstudio.ui.components.Panel
import com.bitlakelab.cavstudio.ui.components.PrimaryButton
import com.bitlakelab.cavstudio.ui.components.SecondaryButton
import com.bitlakelab.cavstudio.ui.components.Segmented
import com.bitlakelab.cavstudio.ui.components.Select
import com.bitlakelab.cavstudio.ui.components.SmallIconButton
import com.bitlakelab.cavstudio.ui.components.Tag
import com.bitlakelab.cavstudio.ui.components.parseDouble
import com.bitlakelab.cavstudio.ui.components.parseInt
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

/** One block of the editor with a stable id, so it keeps its identity while it moves. */
data class Block(val id: Long, val layer: Layer)

/** The architecture being edited. */
class ArchitectureEditor {
    var name by mutableStateOf("")
    var task by mutableStateOf(Task.EmbeddingSgns)
    val blocks = mutableStateListOf<Block>()
    /** What the next save records as `source`. */
    var source by mutableStateOf<String?>(null)
    /** The saved architecture this one came from, if any. */
    var baseId by mutableStateOf<String?>(null)
    var selected by mutableStateOf<Long?>(null)
    private var nextId = 1L

    fun load(spec: ArchitectureSpec, source: String?, baseId: String? = null) {
        name = spec.name
        task = spec.task
        blocks.clear()
        spec.layers.forEach { blocks += Block(nextId++, it) }
        this.source = source
        this.baseId = baseId
        selected = null
    }

    fun spec() = ArchitectureSpec(schema = 1, name = name.ifBlank { "architecture" }, task = task, layers = blocks.map { it.layer })

    /** Adds [layer] after the selected block, or at the end. */
    fun add(layer: Layer) {
        val at = blocks.indexOfFirst { it.id == selected }.let { if (it < 0) blocks.size else it + 1 }
        val block = Block(nextId++, layer)
        blocks.add(at, block)
        selected = block.id
    }

    fun remove(id: Long) {
        blocks.removeAll { it.id == id }
        if (selected == id) selected = null
    }

    fun move(id: Long, delta: Int): Boolean {
        val i = blocks.indexOfFirst { it.id == id }
        val j = i + delta
        if (i < 0 || j !in blocks.indices) return false
        val b = blocks.removeAt(i)
        blocks.add(j, b)
        return true
    }

    fun update(id: Long, layer: Layer) {
        val i = blocks.indexOfFirst { it.id == id }
        if (i >= 0) blocks[i] = blocks[i].copy(layer = layer)
    }
}

/** The palette: one default block of each kind. */
val paletteLayers: List<Layer> = listOf(
    Layer.Embedding(64), Layer.MeanPool, Layer.Linear(64), Layer.Activation(ActivationFunction.Gelu),
    Layer.LayerNorm, Layer.Dropout(0.1f), Layer.L2Normalize,
)

/** A spec from pasted or imported JSON: a bare spec, or an object that carries one in `spec`. */
fun parseSpecJson(text: String): ArchitectureSpec {
    val element = PrettyJson.parseToJsonElement(text.trim())
    val obj = element.jsonObject
    val specObj = (obj["spec"] as? JsonObject) ?: obj
    return PrettyJson.decodeFromJsonElement(ArchitectureSpec.serializer(), specObj)
}

@Composable
fun ArchitecturesScreen(studio: Studio) {
    val templates by studio.catalog.templates.collectAsState()
    val saved by studio.catalog.architectures.collectAsState()
    val notifier = LocalNotifier.current
    val platform = LocalPlatform.current
    val scope = rememberCoroutineScope()
    val editor = remember { ArchitectureEditor() }
    var vocabSize by remember { mutableIntStateOf(5000) }
    var numLabels by remember { mutableIntStateOf(4) }
    var analysis by remember { mutableStateOf<Analysis?>(null) }
    var analyzing by remember { mutableStateOf(false) }
    var deleting by remember { mutableStateOf<Architecture?>(null) }
    val pickTitle = stringResource(Res.string.arch_import)

    LaunchedEffect(templates) {
        if (editor.blocks.isEmpty() && templates.isNotEmpty()) templates.first().let { editor.load(it.spec, "template:${it.id}") }
    }
    LaunchedEffect(Unit) { runCatching { studio.catalog.refreshArchitectures() } }

    val spec = editor.spec()
    LaunchedEffect(spec, vocabSize, numLabels) {
        if (spec.layers.isEmpty()) { analysis = null; return@LaunchedEffect }
        delay(300)
        analyzing = true
        analysis = runCatching {
            studio.catalog.analyze(
                AnalyzeRequest(spec, vocabSize, if (spec.task == Task.Classifier) numLabels else null, Recipes.default(spec.task)),
            )
        }.getOrNull()
        analyzing = false
    }

    Column(Modifier.fillMaxSize()) {
        ScreenHeader(stringResource(Res.string.nav_architectures), stringResource(Res.string.arch_subtitle)) {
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
                    notifier.info(getString(Res.string.arch_saved, a.name))
                }
            }, Modifier.testTag("arch-save"), enabled = analysis?.valid != false && editor.blocks.isNotEmpty(), icon = Icons.Outlined.Save)
        }
        Row(Modifier.fillMaxSize().padding(start = 28.dp, end = 28.dp, bottom = 24.dp), horizontalArrangement = Arrangement.spacedBy(16.dp)) {
            // gallery
            Column(Modifier.width(280.dp).fillMaxHeight().verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Caption(stringResource(Res.string.arch_templates))
                templates.forEach { t -> TemplateCard(t, editor.source == "template:${t.id}") { editor.load(t.spec, "template:${t.id}") } }
                Spacer(Modifier.height(8.dp))
                Caption(stringResource(Res.string.arch_saved_title))
                if (saved.isEmpty()) Text(stringResource(Res.string.arch_none_saved), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
                saved.forEach { a ->
                    Panel(Modifier.fillMaxWidth().testTag("arch-${a.id}"), highlighted = editor.baseId == a.id, onClick = { editor.load(a.spec, null, a.id) }, padding = PaddingValues(12.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Column(Modifier.weight(1f)) {
                                Text(a.name, style = MaterialTheme.typography.titleSmall, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
                                Text(a.spec.task.label() + " · " + a.source, style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, maxLines = 1, overflow = TextOverflow.Ellipsis)
                            }
                            SmallIconButton(Icons.Outlined.ForkRight, stringResource(Res.string.arch_duplicate), {
                                notifier.launch {
                                    val copy = studio.catalog.saveArchitecture(a.name + " " + getString(Res.string.arch_copy_suffix), a.spec.copy(name = a.name + " " + getString(Res.string.arch_copy_suffix)), "fork:${a.id}")
                                    editor.load(copy.spec, null, copy.id)
                                }
                            }, Modifier.testTag("arch-fork-${a.id}"))
                            SmallIconButton(Icons.Outlined.Delete, stringResource(Res.string.action_delete), { deleting = a })
                        }
                    }
                }
            }
            // editor
            Column(Modifier.weight(1f).fillMaxHeight()) {
                Panel(Modifier.fillMaxWidth()) {
                    Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
                        Field(editor.name, { editor.name = it }, stringResource(Res.string.field_name), Modifier.weight(1f).testTag("arch-name"))
                        Select(stringResource(Res.string.arch_task), Task.entries, editor.task, { editor.task = it }, { it.label() }, Modifier.width(240.dp), tag = "arch-task")
                    }
                    Spacer(Modifier.height(8.dp))
                    Text(stringResource(taskRule(editor.task)), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
                }
                Spacer(Modifier.height(12.dp))
                BlockChain(editor, analysis, Modifier.weight(1f).fillMaxWidth())
            }
            // palette + analysis
            Column(Modifier.width(290.dp).fillMaxHeight().verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Panel(Modifier.fillMaxWidth()) {
                    Caption(stringResource(Res.string.arch_palette))
                    Spacer(Modifier.height(4.dp))
                    Text(stringResource(Res.string.arch_palette_note), style = MaterialTheme.typography.bodySmall, color = Brand.TextFaint)
                    Spacer(Modifier.height(8.dp))
                    paletteLayers.forEach { layer -> PaletteItem(layer) { editor.add(layer) } }
                }
                AnalysisPanel(analysis, analyzing, editor.task, vocabSize, { vocabSize = it }, numLabels, { numLabels = it })
            }
        }
    }

    deleting?.let { a ->
        ConfirmDialog(
            stringResource(Res.string.arch_delete_title, a.name), stringResource(Res.string.arch_delete_body), stringResource(Res.string.action_delete),
            onConfirm = { notifier.launch { studio.catalog.deleteArchitecture(a.id); if (editor.baseId == a.id) editor.baseId = null } },
            onDismiss = { deleting = null }, danger = true,
        )
    }
}

fun taskRule(task: Task) = when (task) {
    Task.EmbeddingSgns -> Res.string.arch_rule_sgns
    Task.EmbeddingContrastive -> Res.string.arch_rule_contrastive
    Task.Classifier -> Res.string.arch_rule_classifier
}

@Composable
private fun TemplateCard(t: Template, selected: Boolean, onClick: () -> Unit) {
    Panel(Modifier.fillMaxWidth().testTag("template-${t.id}"), highlighted = selected, onClick = onClick, padding = PaddingValues(12.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(8.dp).clip(RoundedCornerShape(2.dp)).background(Brand.accent))
            Spacer(Modifier.width(8.dp))
            Text(t.title, Modifier.weight(1f), style = MaterialTheme.typography.titleSmall, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
        Spacer(Modifier.height(4.dp))
        Text(t.description, style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, maxLines = 3, overflow = TextOverflow.Ellipsis)
        Spacer(Modifier.height(6.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(5.dp)) {
            Tag(t.spec.task.label(), color = Brand.Accent)
            Tag(t.datasetKind.label())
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
    Layer.MeanPool -> "mean_pool"
    is Layer.Linear -> "linear"
    is Layer.Activation -> "activation"
    Layer.LayerNorm -> "layer_norm"
    is Layer.Dropout -> "dropout"
    Layer.L2Normalize -> "l2_normalize"
}

fun layerColor(layer: Layer): Color = when (layer) {
    is Layer.Embedding -> Brand.Violet.copy(red = 0.55f, green = 0.35f)
    Layer.MeanPool -> Brand.Blue
    is Layer.Linear -> Brand.Azure
    is Layer.Activation -> Brand.Cyan
    Layer.LayerNorm -> Color(0xFF7FDBFF)
    is Layer.Dropout -> Brand.Warn
    Layer.L2Normalize -> Brand.Good
}

/** The vertical chain of blocks: drag by the handle or use the arrows to reorder. */
@Composable
private fun BlockChain(editor: ArchitectureEditor, analysis: Analysis?, modifier: Modifier) {
    val heights = remember { mutableStateMapOf<Long, Int>() }
    var dragging by remember { mutableStateOf<Long?>(null) }
    var dragOffset by remember { mutableStateOf(0f) }
    val gap = with(androidx.compose.ui.platform.LocalDensity.current) { 18.dp.toPx() }
    Column(
        modifier.clip(RoundedCornerShape(12.dp)).background(Brand.Panel.copy(alpha = 0.6f)).border(1.dp, Brand.Border, RoundedCornerShape(12.dp))
            .verticalScroll(rememberScrollState()).padding(18.dp).testTag("block-chain"),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Endpoint(stringResource(Res.string.arch_input))
        editor.blocks.forEachIndexed { index, block ->
            key(block.id) {
                Connector()
                val isDragging = dragging == block.id
                Box(
                    Modifier.fillMaxWidth()
                        .onGloballyPositioned { heights[block.id] = it.size.height }
                        .zIndex(if (isDragging) 1f else 0f)
                        .offset { IntOffset(0, if (isDragging) dragOffset.roundToInt() else 0) },
                ) {
                    BlockCard(
                        editor, block, index, editor.blocks.size, analysis?.layers?.firstOrNull { it.index == index },
                        dragging = isDragging,
                        handle = Modifier.pointerInput(block.id) {
                            detectDragGestures(
                                onDragStart = { dragging = block.id; dragOffset = 0f; editor.selected = block.id },
                                onDragEnd = { dragging = null; dragOffset = 0f },
                                onDragCancel = { dragging = null; dragOffset = 0f },
                            ) { change, amount ->
                                change.consume()
                                dragOffset += amount.y
                                val i = editor.blocks.indexOfFirst { it.id == block.id }
                                val next = editor.blocks.getOrNull(i + 1)
                                val prev = editor.blocks.getOrNull(i - 1)
                                if (next != null && dragOffset > ((heights[next.id] ?: 0) + gap) / 2) {
                                    if (editor.move(block.id, 1)) dragOffset -= (heights[next.id] ?: 0) + gap
                                } else if (prev != null && dragOffset < -((heights[prev.id] ?: 0) + gap) / 2) {
                                    if (editor.move(block.id, -1)) dragOffset += (heights[prev.id] ?: 0) + gap
                                }
                            }
                        },
                    )
                }
            }
        }
        Connector()
        Endpoint(stringResource(Res.string.arch_output) + (analysis?.layers?.lastOrNull()?.outputShape?.let { "  $it" } ?: ""))
        if (editor.blocks.isEmpty()) {
            Spacer(Modifier.height(12.dp))
            Text(stringResource(Res.string.arch_empty_chain), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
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
private fun BlockCard(
    editor: ArchitectureEditor,
    block: Block,
    index: Int,
    count: Int,
    info: com.bitlakelab.cavstudio.model.LayerAnalysis?,
    dragging: Boolean,
    handle: Modifier,
) {
    val layer = block.layer
    val selected = editor.selected == block.id
    val color = layerColor(layer)
    Row(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(11.dp))
            .background(if (dragging) Brand.SurfaceHigher else Brand.Surface)
            .border(1.dp, if (selected || dragging) color.copy(alpha = 0.8f) else Brand.Border, RoundedCornerShape(11.dp))
            .clickable { editor.selected = if (selected) null else block.id }
            .testTag("block-$index"),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(Modifier.width(5.dp).height(72.dp).background(color))
        Icon(Icons.Outlined.DragIndicator, stringResource(Res.string.arch_drag), handle.padding(horizontal = 6.dp).size(20.dp).testTag("drag-$index"), tint = Brand.TextFaint)
        Column(Modifier.weight(1f).padding(vertical = 10.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Mono("${index + 1}", color = color, size = 11.5f)
                Spacer(Modifier.width(8.dp))
                Text(layer.title(), style = MaterialTheme.typography.titleSmall, color = Brand.Text)
                Spacer(Modifier.width(10.dp))
                if (info != null) {
                    Mono(info.outputShape, color = Brand.Cyan, size = 11.5f)
                    Spacer(Modifier.width(10.dp))
                    Mono(Fmt.compact(info.params.toDouble()) + " params", color = Brand.TextFaint, size = 11.5f)
                }
            }
            Text(layer.description(), style = MaterialTheme.typography.bodySmall, color = Brand.TextFaint, maxLines = 1, overflow = TextOverflow.Ellipsis)
            BlockParams(layer, index == count - 1 && editor.task == Task.Classifier) { editor.update(block.id, it) }
        }
        Column(Modifier.padding(end = 6.dp)) {
            SmallIconButton(Icons.Outlined.ArrowUpward, stringResource(Res.string.arch_move_up), { editor.move(block.id, -1) }, Modifier.testTag("up-$index"), enabled = index > 0)
            SmallIconButton(Icons.Outlined.ArrowDownward, stringResource(Res.string.arch_move_down), { editor.move(block.id, 1) }, Modifier.testTag("down-$index"), enabled = index < count - 1)
        }
        SmallIconButton(Icons.Outlined.Close, stringResource(Res.string.action_remove), { editor.remove(block.id) }, Modifier.padding(end = 6.dp).testTag("remove-$index"))
    }
}

@Composable
private fun BlockParams(layer: Layer, lastOfClassifier: Boolean, onChange: (Layer) -> Unit) {
    when (layer) {
        is Layer.Embedding -> Row(Modifier.padding(top = 6.dp)) {
            NumberField(layer.dim, { onChange(Layer.Embedding(it)) }, stringResource(Res.string.arch_dim), parseInt(1, 8192), Modifier.width(140.dp))
        }
        is Layer.Linear -> Row(Modifier.padding(top = 6.dp), horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
            NumberField(
                layer.out, { onChange(layer.copy(out = it)) }, stringResource(Res.string.arch_out), parseInt(0, 16384), Modifier.width(140.dp),
                supporting = if (lastOfClassifier) stringResource(Res.string.arch_out_labels) else null,
            )
            LabeledSwitch(stringResource(Res.string.arch_bias), layer.bias, { onChange(layer.copy(bias = it)) }, Modifier.width(130.dp))
        }
        is Layer.Activation -> Row(Modifier.padding(top = 6.dp)) {
            Segmented(ActivationFunction.entries, layer.function, { onChange(Layer.Activation(it)) }, { it.label() })
        }
        is Layer.Dropout -> Row(Modifier.padding(top = 6.dp)) {
            NumberField(layer.p.toDouble(), { onChange(Layer.Dropout(it.toFloat())) }, "p", parseDouble(0.0, 0.95), Modifier.width(140.dp))
        }
        else -> {}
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
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            NumberField(vocabSize, onVocab, stringResource(Res.string.arch_vocab_size), parseInt(2, 2_000_000), Modifier.weight(1f))
            if (task == Task.Classifier) NumberField(numLabels, onLabels, stringResource(Res.string.arch_num_labels), parseInt(2, 10_000), Modifier.weight(1f))
        }
        Spacer(Modifier.height(10.dp))
        if (analysis == null) {
            Text(stringResource(Res.string.arch_no_analysis), style = MaterialTheme.typography.bodySmall, color = Brand.TextFaint)
        } else {
            Text(
                Fmt.compact(analysis.params.toDouble()),
                style = MaterialTheme.typography.headlineMedium, color = if (analysis.valid) Brand.Text else Brand.TextFaint,
                modifier = Modifier.testTag("analysis-params"),
            )
            Text(stringResource(Res.string.arch_params_total), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
            Spacer(Modifier.height(8.dp))
            KeyValue(stringResource(Res.string.arch_flops), Fmt.compact(analysis.flopsPerExample.toDouble()))
            KeyValue(stringResource(Res.string.arch_memory), Fmt.bytes(analysis.trainMemoryBytes))
            analysis.errors.forEach { e -> Issue(e, Brand.Bad, Icons.Outlined.ErrorOutline) }
            analysis.warnings.forEach { w -> Issue(w, Brand.Warn, Icons.Outlined.WarningAmber) }
            if (analysis.valid && analysis.errors.isEmpty()) {
                Spacer(Modifier.height(6.dp))
                Text(stringResource(Res.string.arch_valid), style = MaterialTheme.typography.labelMedium, color = Brand.Good, modifier = Modifier.testTag("analysis-valid"))
            }
        }
        Spacer(Modifier.height(10.dp))
        InfoNote(stringResource(Res.string.arch_share_note))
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
