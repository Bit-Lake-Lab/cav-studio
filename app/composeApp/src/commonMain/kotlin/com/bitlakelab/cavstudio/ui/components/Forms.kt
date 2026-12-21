package com.bitlakelab.cavstudio.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import com.bitlakelab.cavstudio.ui.theme.Brand

/*
 * Form geometry. The misalignment of "dropdown + text field" rows came from two different
 * controls: the old select was a bare box with its label inside (no space above it), while a text
 * field reserves the floating-label slot above its border and is taller. Every control is now a
 * [Field] underneath, so they share the label slot, the box height and the supporting slot; rows
 * align them at the top ([FormRow]) and give non-field controls the same box ([FieldSlot]).
 */

/** Space a field reserves above its box for the floating label. */
val FieldLabelSlot = 8.dp

/** Height of a field's box (Material's minimum text field height). */
val FieldBoxHeight = 56.dp

/** A row of form controls, aligned on the top of their boxes. */
@Composable
fun FormRow(modifier: Modifier = Modifier, spacing: Int = 12, content: @Composable RowScope.() -> Unit) {
    Row(modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(spacing.dp), verticalAlignment = Alignment.Top, content = content)
}

/** A button, switch or segmented control placed in a [FormRow]: centered on the fields' boxes. */
@Composable
fun FieldSlot(modifier: Modifier = Modifier, content: @Composable () -> Unit) {
    Box(modifier.padding(top = FieldLabelSlot).height(FieldBoxHeight), contentAlignment = Alignment.CenterStart) { content() }
}

/**
 * A field that shows a choice and opens something on click (a menu, a picker): a read-only
 * [Field] with a click target over it, so it looks and lines up like every other field.
 */
@Composable
fun ChoiceField(
    label: String,
    value: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    tag: String? = null,
    supporting: String? = null,
    placeholder: String? = null,
    icon: ImageVector = Icons.Outlined.ExpandMore,
    isError: Boolean = false,
) {
    Box(modifier) {
        Field(
            value = value,
            onValueChange = {},
            label = label,
            modifier = Modifier.fillMaxWidth(),
            readOnly = true,
            enabled = enabled,
            supporting = supporting,
            placeholder = placeholder,
            isError = isError,
            trailing = { Icon(icon, null, Modifier.size(18.dp), tint = if (enabled) Brand.TextDim else Brand.TextFaint) },
        )
        Box(
            Modifier.matchParentSize()
                .clickable(enabled = enabled, role = Role.DropdownList, onClick = onClick)
                .let { if (tag != null) it.testTag(tag) else it },
        )
    }
}

/**
 * A short closed choice (a task, a schedule kind, an activation): a field with a menu. Lists that
 * can grow use [PickerField] instead.
 */
@Composable
fun <T> Select(
    label: String,
    options: List<T>,
    selected: T?,
    onSelect: (T) -> Unit,
    display: @Composable (T) -> String,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    tag: String? = null,
    supporting: String? = null,
) {
    var open by remember { mutableStateOf(false) }
    Box(modifier) {
        ChoiceField(
            label = label,
            value = selected?.let { display(it) } ?: "—",
            onClick = { open = true },
            modifier = Modifier.fillMaxWidth(),
            enabled = enabled,
            tag = tag,
            supporting = supporting,
        )
        DropdownMenu(open, { open = false }, Modifier.background(Brand.SurfaceHigh).widthIn(min = 200.dp)) {
            options.forEachIndexed { index, option ->
                DropdownMenuItem(
                    text = { Text(display(option), style = MaterialTheme.typography.bodyMedium) },
                    onClick = {
                        open = false
                        onSelect(option)
                    },
                    modifier = if (tag != null) Modifier.testTag("$tag-$index") else Modifier,
                )
            }
        }
    }
}

/** An optional whole number: blank means "not set" (`null`). */
@Composable
fun OptionalIntField(
    value: Int?,
    onValueChange: (Int?) -> Unit,
    label: String,
    min: Int,
    max: Int,
    modifier: Modifier = Modifier,
    placeholder: String = "—",
) {
    var text by remember { mutableStateOf(value?.toString().orEmpty()) }
    var error by remember { mutableStateOf(false) }
    androidx.compose.runtime.LaunchedEffect(value) {
        val parsed = text.trim().toIntOrNull()
        if (parsed != value && !(text.isBlank() && value == null)) {
            text = value?.toString().orEmpty()
            error = false
        }
    }
    Field(
        text,
        { t ->
            text = t
            if (t.isBlank()) {
                error = false
                onValueChange(null)
            } else {
                val parsed = t.trim().toIntOrNull()?.takeIf { it in min..max }
                error = parsed == null
                if (parsed != null) onValueChange(parsed)
            }
        },
        label, modifier, mono = true, isError = error, placeholder = placeholder,
    )
}
