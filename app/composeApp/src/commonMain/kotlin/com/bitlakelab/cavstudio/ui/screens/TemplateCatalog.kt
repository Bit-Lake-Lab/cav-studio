package com.bitlakelab.cavstudio.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.domain.Fmt
import com.bitlakelab.cavstudio.model.Analysis
import com.bitlakelab.cavstudio.model.AnalyzeRequest
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.model.Template
import com.bitlakelab.cavstudio.model.TemplateFamily
import com.bitlakelab.cavstudio.resources.*
import com.bitlakelab.cavstudio.ui.components.Caption
import com.bitlakelab.cavstudio.ui.components.Field
import com.bitlakelab.cavstudio.ui.components.FormRow
import com.bitlakelab.cavstudio.ui.components.FieldSlot
import com.bitlakelab.cavstudio.ui.components.ListFilter
import com.bitlakelab.cavstudio.ui.components.Mono
import com.bitlakelab.cavstudio.ui.components.PickerDialog
import com.bitlakelab.cavstudio.ui.components.PrimaryButton
import com.bitlakelab.cavstudio.ui.components.Tag
import com.bitlakelab.cavstudio.ui.label
import com.bitlakelab.cavstudio.ui.theme.Brand
import com.bitlakelab.cavstudio.ui.wire
import kotlinx.coroutines.delay
import org.jetbrains.compose.resources.stringResource

/**
 * The template catalog: search, family chips, "trainable only", a sort and pages; the highlighted
 * template is described on the right (layers, presets, what trains it) and used with a name.
 */
@Composable
fun TemplateCatalogDialog(
    studio: Studio,
    onDismiss: () -> Unit,
    trainableOnly: Boolean = false,
    onUse: (Template, String) -> Unit,
) {
    val names = remember { mutableStateMapOf<String, String>() }
    PickerDialog<Template>(
        title = stringResource(Res.string.catalog_title),
        subtitle = stringResource(Res.string.catalog_subtitle),
        key = { it.id },
        load = { q -> studio.api.templates(q).also { studio.catalog.templates.putAll(it.items) } },
        onDismiss = onDismiss,
        onPick = { picked -> picked.firstOrNull()?.let { t -> onUse(t, names[t.id]?.takeIf { it.isNotBlank() } ?: t.spec.name) } },
        row = { t, on -> TemplateRow(t, on) },
        tag = "template-picker",
        filters = listOf(
            ListFilter("family", "", TemplateFamily.entries.map { it.wire to it.label() }),
            ListFilter("trainable", "", listOf("true" to stringResource(Res.string.catalog_trainable_only)), multi = false),
        ),
        sorts = listOf(
            null to stringResource(Res.string.sort_catalog),
            "params" to stringResource(Res.string.sort_params_up),
            "-params" to stringResource(Res.string.sort_params_down),
            "title" to stringResource(Res.string.sort_title),
        ),
        initial = ListQuery(filters = if (trainableOnly) mapOf("trainable" to listOf("true")) else emptyMap(), limit = 20),
        searchPlaceholder = stringResource(Res.string.catalog_search),
        width = 1100.dp,
        height = 720.dp,
        pickOnClick = false,
        detail = { state, t ->
            if (t != null) {
                TemplateDetail(studio, t, names[t.id] ?: t.spec.name, { names[t.id] = it }) {
                    onUse(t, names[t.id]?.takeIf { it.isNotBlank() } ?: t.spec.name)
                    onDismiss()
                }
            }
        },
    )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun TemplateRow(t: Template, highlighted: Boolean) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(t.title, Modifier.weight(1f, fill = false), style = MaterialTheme.typography.titleSmall, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Spacer(Modifier.width(8.dp))
                Tag(t.family.label(), color = Brand.Accent)
            }
            Text(t.description, style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, maxLines = 1, overflow = TextOverflow.Ellipsis)
            if (t.tags.isNotEmpty()) {
                Spacer(Modifier.height(4.dp))
                FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalArrangement = Arrangement.spacedBy(4.dp), maxLines = 1) {
                    t.tags.take(5).forEach { Tag(it) }
                }
            }
        }
        Spacer(Modifier.width(10.dp))
        Column(horizontalAlignment = Alignment.End) {
            // a control that does not count a template's parameters sends 0: nothing to show then
            Mono(if (t.params > 0) Fmt.compact(t.params.toDouble()) else "—", color = if (highlighted) Brand.Text else Brand.TextDim, size = 13f, modifier = Modifier.testTag("template-params-${t.id}"))
            Spacer(Modifier.height(4.dp))
            TrainableBadges(t.trainableWith)
        }
    }
}

/** The right pane: what the template is, its layers (from the control's analysis) and its presets. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun TemplateDetail(studio: Studio, t: Template, name: String, onName: (String) -> Unit, onUse: () -> Unit) {
    var analysis by remember(t.id) { mutableStateOf<Analysis?>(null) }
    LaunchedEffect(t.id) {
        delay(120)
        analysis = runCatching {
            studio.catalog.analyze(AnalyzeRequest(t.spec, t.referenceVocab, if (t.spec.task == Task.Classifier) 4 else null, null))
        }.getOrNull()
    }
    Column(
        Modifier.fillMaxSize().clip(RoundedCornerShape(12.dp)).background(Brand.Panel).border(1.dp, Brand.Border, RoundedCornerShape(12.dp))
            .padding(16.dp).testTag("template-detail"),
    ) {
        Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) {
            Text(t.title, style = MaterialTheme.typography.titleLarge, color = Brand.Text)
            Spacer(Modifier.height(4.dp))
            FlowRow(horizontalArrangement = Arrangement.spacedBy(5.dp), verticalArrangement = Arrangement.spacedBy(5.dp)) {
                Tag(t.family.label(), color = Brand.Accent)
                Tag(t.spec.task.label(), color = Brand.Cyan)
                t.datasetKind?.let { Tag(it.label()) }
                t.tags.forEach { Tag(it) }
            }
            Spacer(Modifier.height(8.dp))
            Text(t.description, style = MaterialTheme.typography.bodyMedium, color = Brand.TextDim)
            Spacer(Modifier.height(10.dp))
            // the catalog's count, else the analysis of the template at its reference vocabulary
            val params = t.params.takeIf { it > 0 } ?: analysis?.params
            if (params != null) Row(verticalAlignment = Alignment.CenterVertically) {
                Text(Fmt.compact(params.toDouble()), style = MaterialTheme.typography.headlineSmall, color = Brand.Text)
                Spacer(Modifier.width(8.dp))
                Text(stringResource(Res.string.catalog_params_at, Fmt.int(t.referenceVocab.toLong())), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
            }
            Spacer(Modifier.height(6.dp))
            TrainableBadges(t.trainableWith)
            val a = analysis
            if (a != null) {
                Spacer(Modifier.height(8.dp))
                a.kvCacheBytesPerToken?.let { Text(stringResource(Res.string.arch_kv_cache) + ": " + Fmt.bytes(it) + " / token", style = MaterialTheme.typography.bodySmall, color = Brand.TextDim) }
                a.suggestedTokens?.let { Text(stringResource(Res.string.arch_suggested_tokens) + ": " + Fmt.compact(it.toDouble()), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim) }
                if (a.activeParams > 0 && a.activeParams != a.params) {
                    Text(stringResource(Res.string.arch_active_params) + ": " + Fmt.compact(a.activeParams.toDouble()), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
                }
            }
            if (t.presets.isNotEmpty()) {
                Spacer(Modifier.height(12.dp))
                Caption(stringResource(Res.string.catalog_presets))
                Spacer(Modifier.height(4.dp))
                FlowRow(horizontalArrangement = Arrangement.spacedBy(5.dp), verticalArrangement = Arrangement.spacedBy(5.dp)) {
                    t.presets.forEach { (preset, r) -> Tag("$preset · ${r.rounds} × ${r.innerSteps}") }
                }
            }
            Spacer(Modifier.height(12.dp))
            if (a == null) {
                Text(stringResource(Res.string.list_loading), style = MaterialTheme.typography.bodySmall, color = Brand.TextFaint)
            } else {
                LayerTree(a, max = 120)
            }
        }
        Spacer(Modifier.height(10.dp))
        FormRow {
            Field(name, onName, stringResource(Res.string.catalog_name), Modifier.weight(1f).testTag("template-name"))
            FieldSlot { PrimaryButton(stringResource(Res.string.catalog_use), onUse, Modifier.testTag("template-use")) }
        }
    }
}
