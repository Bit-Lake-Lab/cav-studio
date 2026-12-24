package com.bitlakelab.cavstudio.ui.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.app.LocalPlatform
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.domain.Fmt
import com.bitlakelab.cavstudio.model.PretrainedBase
import com.bitlakelab.cavstudio.resources.*
import com.bitlakelab.cavstudio.ui.LocalControlIsLocal
import com.bitlakelab.cavstudio.ui.LocalNotifier
import com.bitlakelab.cavstudio.ui.components.ConfirmDialog
import com.bitlakelab.cavstudio.ui.components.Field
import com.bitlakelab.cavstudio.ui.components.FieldSlot
import com.bitlakelab.cavstudio.ui.components.FormRow
import com.bitlakelab.cavstudio.ui.components.InfoNote
import com.bitlakelab.cavstudio.ui.components.Mono
import com.bitlakelab.cavstudio.ui.components.PickerDialog
import com.bitlakelab.cavstudio.ui.components.PickerRow
import com.bitlakelab.cavstudio.ui.components.PickerState
import com.bitlakelab.cavstudio.ui.components.PrimaryButton
import com.bitlakelab.cavstudio.ui.components.SecondaryButton
import com.bitlakelab.cavstudio.ui.components.SmallIconButton
import com.bitlakelab.cavstudio.ui.components.StudioDialog
import com.bitlakelab.cavstudio.ui.label
import com.bitlakelab.cavstudio.ui.theme.Brand
import kotlinx.coroutines.launch
import org.jetbrains.compose.resources.getString
import org.jetbrains.compose.resources.stringResource

/** The pretrained models of the control: choose one, import another from a folder, or delete one. */
@Composable
fun BasePickerDialog(studio: Studio, onDismiss: () -> Unit, onPick: (PretrainedBase) -> Unit) {
    val notifier = LocalNotifier.current
    var importing by remember { mutableStateOf<PickerState<PretrainedBase>?>(null) }
    var deleting by remember { mutableStateOf<Pair<PretrainedBase, PickerState<PretrainedBase>>?>(null) }
    var state by remember { mutableStateOf<PickerState<PretrainedBase>?>(null) }
    PickerDialog<PretrainedBase>(
        title = stringResource(Res.string.base_title),
        subtitle = stringResource(Res.string.base_subtitle),
        key = { it.id },
        load = { q -> studio.api.bases(q) },
        onDismiss = onDismiss,
        onPick = { it.firstOrNull()?.let(onPick) },
        row = { b, _ ->
            PickerRow(
                b.name,
                "${b.modelType} · ${b.specs.first().task.label()} · " + Fmt.bytes(b.bytes),
                trailing = {
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Mono(Fmt.compact(b.params.toDouble()), color = Brand.TextDim, size = 12f)
                        SmallIconButton(Icons.Outlined.Delete, stringResource(Res.string.action_delete), { state?.let { deleting = b to it } }, Modifier.testTag("base-delete-${b.id}"))
                    }
                },
            )
        },
        tag = "base-picker",
        sorts = listOf("-created" to stringResource(Res.string.sort_newest), "name" to stringResource(Res.string.sort_name), "params" to stringResource(Res.string.sort_params)),
        initial = ListQuery(sort = "-created"),
        extra = { s ->
            state = s
            SecondaryButton(stringResource(Res.string.base_import), { importing = s }, Modifier.testTag("base-import"), icon = Icons.Outlined.Add)
        },
    )
    importing?.let { s ->
        ImportBaseDialog(studio, onDismiss = { importing = null }) { s.list.refresh() }
    }
    deleting?.let { (b, s) ->
        ConfirmDialog(
            stringResource(Res.string.action_delete) + " " + b.name, stringResource(Res.string.base_delete_body), stringResource(Res.string.action_delete),
            { notifier.launch { studio.catalog.deleteBase(b.id); s.list.refresh() } }, { deleting = null }, danger = true,
        )
    }
}

@Composable
private fun ImportBaseDialog(studio: Studio, onDismiss: () -> Unit, onImported: (PretrainedBase) -> Unit) {
    val notifier = LocalNotifier.current
    val platform = LocalPlatform.current
    val scope = rememberCoroutineScope()
    var path by remember { mutableStateOf("") }
    var name by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    val folder = stringResource(Res.string.data_folder)
    val defaultName = path.trim().trimEnd('/', '\\').substringAfterLast('/').substringAfterLast('\\')
    StudioDialog(stringResource(Res.string.base_import), onDismiss, width = 620.dp, subtitle = stringResource(Res.string.base_import_intro), tag = "import-base", actions = {
        SecondaryButton(stringResource(Res.string.action_cancel), onDismiss)
        PrimaryButton(
            stringResource(Res.string.base_import), {
                busy = true
                notifier.launch {
                    try {
                        val b = studio.catalog.createBase(name.ifBlank { defaultName }, path.trim())
                        onImported(b)
                        onDismiss()
                        notifier.info(getString(Res.string.base_imported, b.name))
                    } finally {
                        busy = false
                    }
                }
            },
            Modifier.testTag("import-base-ok"), enabled = path.isNotBlank() && !busy,
        )
    }) {
        FormRow {
            Field(path, { path = it }, stringResource(Res.string.base_path), Modifier.weight(1f).testTag("base-path"), mono = true, placeholder = "/models/mmBERT-small")
            if (LocalControlIsLocal.current) {
                FieldSlot { SecondaryButton(folder, { scope.launch { platform.pickPath(folder, folder = true)?.let { path = it } } }, Modifier.testTag("base-pick-folder")) }
            }
        }
        Field(name, { name = it }, stringResource(Res.string.field_name), Modifier.fillMaxWidth().testTag("base-name"), placeholder = defaultName.ifBlank { null })
        InfoNote(stringResource(if (busy) Res.string.base_importing else Res.string.base_import_note))
    }
}
