package com.bitlakelab.cavstudio.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material.icons.outlined.Done
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.Info
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.bitlakelab.cavstudio.app.LocalPlatform
import com.bitlakelab.cavstudio.resources.Res
import com.bitlakelab.cavstudio.resources.action_cancel
import com.bitlakelab.cavstudio.resources.action_copied
import com.bitlakelab.cavstudio.resources.action_copy
import com.bitlakelab.cavstudio.ui.theme.Brand
import com.bitlakelab.cavstudio.ui.theme.LocalMono
import kotlinx.coroutines.delay
import org.jetbrains.compose.resources.stringResource

/** A bordered panel on the graphite base. */
@Composable
fun Panel(
    modifier: Modifier = Modifier,
    padding: PaddingValues = PaddingValues(16.dp),
    highlighted: Boolean = false,
    onClick: (() -> Unit)? = null,
    content: @Composable ColumnScope.() -> Unit,
) {
    val shape = RoundedCornerShape(12.dp)
    Column(
        modifier
            .clip(shape)
            .background(Brand.Surface)
            .border(1.dp, if (highlighted) Brand.Accent.copy(alpha = 0.7f) else Brand.Border, shape)
            .let { if (onClick != null) it.clickable(onClick = onClick) else it }
            .padding(padding),
        content = content,
    )
}

@Composable
fun SectionHeader(title: String, modifier: Modifier = Modifier, subtitle: String? = null, actions: @Composable RowScope.() -> Unit = {}) {
    Row(modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.titleMedium, color = Brand.Text)
            if (subtitle != null) Text(subtitle, style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically, content = actions)
    }
}

/** Small uppercase caption above a value. */
@Composable
fun Caption(text: String, modifier: Modifier = Modifier, color: Color = Brand.TextFaint) {
    Text(text.uppercase(), modifier, style = MaterialTheme.typography.labelSmall, color = color, maxLines = 1, overflow = TextOverflow.Ellipsis)
}

@Composable
fun Mono(text: String, modifier: Modifier = Modifier, color: Color = Brand.Text, size: Float = 12.5f, weight: FontWeight = FontWeight.Normal, maxLines: Int = Int.MAX_VALUE) {
    Text(
        text, modifier,
        style = TextStyle(fontFamily = LocalMono.current, fontSize = size.sp, fontWeight = weight, lineHeight = (size * 1.45f).sp),
        color = color, maxLines = maxLines, overflow = TextOverflow.Ellipsis,
    )
}

/** A key figure: caption, big value, optional note. */
@Composable
fun StatTile(label: String, value: String, modifier: Modifier = Modifier, note: String? = null, accent: Color = Brand.Accent, icon: ImageVector? = null) {
    Panel(modifier, padding = PaddingValues(horizontal = 16.dp, vertical = 14.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            if (icon != null) {
                Box(Modifier.size(26.dp).clip(RoundedCornerShape(7.dp)).background(accent.copy(alpha = 0.14f)), contentAlignment = Alignment.Center) {
                    Icon(icon, null, Modifier.size(15.dp), tint = accent)
                }
                Spacer(Modifier.width(10.dp))
            }
            Caption(label)
        }
        Spacer(Modifier.height(10.dp))
        Text(value, style = MaterialTheme.typography.headlineMedium, color = Brand.Text, maxLines = 1)
        if (note != null) Text(note, style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
}

/** A pill with a status dot. */
@Composable
fun StateChip(text: String, color: Color, modifier: Modifier = Modifier) {
    Row(
        modifier.clip(CircleShape).background(color.copy(alpha = 0.13f)).border(1.dp, color.copy(alpha = 0.35f), CircleShape)
            .padding(horizontal = 9.dp, vertical = 3.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(Modifier.size(7.dp).clip(CircleShape).background(color))
        Spacer(Modifier.width(6.dp))
        Text(text, style = MaterialTheme.typography.labelMedium, color = color, maxLines = 1)
    }
}

/** A quiet tag (labels, kinds). */
@Composable
fun Tag(text: String, modifier: Modifier = Modifier, color: Color = Brand.TextDim, onClick: (() -> Unit)? = null) {
    Text(
        text,
        modifier.clip(RoundedCornerShape(6.dp)).background(Brand.SurfaceHigher)
            .let { if (onClick != null) it.clickable(onClick = onClick) else it }
            .padding(horizontal = 7.dp, vertical = 2.dp),
        style = MaterialTheme.typography.labelMedium, color = color, maxLines = 1,
    )
}

@Composable
fun Dot(color: Color, size: Dp = 8.dp, modifier: Modifier = Modifier) {
    Box(modifier.size(size).clip(CircleShape).background(color))
}

/** A thin progress bar in the accent gradient. */
@Composable
fun ProgressBar(fraction: Double, modifier: Modifier = Modifier, height: Dp = 6.dp, color: Color? = null) {
    Box(modifier.height(height).clip(CircleShape).background(Brand.SurfaceHigher)) {
        val f = fraction.toFloat().coerceIn(0f, 1f)
        if (f > 0f) {
            Box(
                Modifier.fillMaxWidth(f).height(height).clip(CircleShape)
                    .let { if (color != null) it.background(color) else it.background(Brand.accentHorizontal) },
            )
        }
    }
}

/** The main action: the accent gradient. */
@Composable
fun PrimaryButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true, icon: ImageVector? = null) {
    Button(
        onClick, modifier.heightIn(min = 36.dp), enabled = enabled,
        colors = ButtonDefaults.buttonColors(containerColor = Color.Transparent, disabledContainerColor = Brand.SurfaceHigher),
        contentPadding = PaddingValues(0.dp),
        shape = RoundedCornerShape(9.dp),
    ) {
        Row(
            Modifier.let { if (enabled) it.background(Brand.accentHorizontal) else it }.padding(horizontal = 16.dp, vertical = 9.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            if (icon != null) {
                Icon(icon, null, Modifier.size(17.dp), tint = if (enabled) Color.White else Brand.TextFaint)
                Spacer(Modifier.width(7.dp))
            }
            Text(text, color = if (enabled) Color.White else Brand.TextFaint, style = MaterialTheme.typography.labelLarge)
        }
    }
}

@Composable
fun SecondaryButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true, icon: ImageVector? = null, color: Color = Brand.Text) {
    OutlinedButton(
        onClick, modifier.heightIn(min = 36.dp), enabled = enabled,
        shape = RoundedCornerShape(9.dp),
        border = BorderStroke(1.dp, if (enabled) Brand.BorderStrong else Brand.Border),
        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp),
        colors = ButtonDefaults.outlinedButtonColors(contentColor = color),
    ) {
        if (icon != null) {
            Icon(icon, null, Modifier.size(16.dp))
            Spacer(Modifier.width(6.dp))
        }
        Text(text, style = MaterialTheme.typography.labelLarge)
    }
}

/** A text field in the app's style. */
@Composable
fun Field(
    value: String,
    onValueChange: (String) -> Unit,
    label: String,
    modifier: Modifier = Modifier,
    singleLine: Boolean = true,
    minLines: Int = 1,
    mono: Boolean = false,
    isError: Boolean = false,
    supporting: String? = null,
    placeholder: String? = null,
    enabled: Boolean = true,
    trailing: @Composable (() -> Unit)? = null,
) {
    OutlinedTextField(
        value, onValueChange, modifier,
        label = { Text(label) },
        singleLine = singleLine,
        minLines = minLines,
        enabled = enabled,
        isError = isError,
        placeholder = placeholder?.let { { Text(it, color = Brand.TextFaint) } },
        supportingText = supporting?.let { { Text(it) } },
        trailingIcon = trailing,
        textStyle = if (mono) TextStyle(fontFamily = LocalMono.current, fontSize = 13.sp) else MaterialTheme.typography.bodyMedium,
        shape = RoundedCornerShape(9.dp),
        colors = OutlinedTextFieldDefaults.colors(
            unfocusedBorderColor = Brand.Border,
            focusedBorderColor = Brand.Accent,
            unfocusedContainerColor = Brand.Panel,
            focusedContainerColor = Brand.Panel,
            disabledContainerColor = Brand.Panel,
        ),
    )
}

/**
 * A number field that keeps what is typed and reports parsed values: [parse] returns null for
 * text that is not (yet) a valid value, which marks the field in error and reports nothing.
 */
@Composable
fun <T : Any> NumberField(
    value: T,
    onValueChange: (T) -> Unit,
    label: String,
    parse: (String) -> T?,
    modifier: Modifier = Modifier,
    format: (T) -> String = { it.toString() },
    supporting: String? = null,
    enabled: Boolean = true,
) {
    var text by remember { mutableStateOf(format(value)) }
    var error by remember { mutableStateOf(false) }
    LaunchedEffect(value) {
        if (parse(text) != value) {
            text = format(value)
            error = false
        }
    }
    Field(
        text,
        { t ->
            text = t
            val parsed = parse(t.trim())
            error = parsed == null
            if (parsed != null) onValueChange(parsed)
        },
        label, modifier, mono = true, isError = error, supporting = supporting, enabled = enabled,
    )
}

fun parseInt(min: Int = Int.MIN_VALUE, max: Int = Int.MAX_VALUE): (String) -> Int? = { s -> s.toIntOrNull()?.takeIf { it in min..max } }
fun parseLong(min: Long = Long.MIN_VALUE, max: Long = Long.MAX_VALUE): (String) -> Long? = { s -> s.toLongOrNull()?.takeIf { it in min..max } }
fun parseDouble(min: Double = -Double.MAX_VALUE, max: Double = Double.MAX_VALUE): (String) -> Double? =
    { s -> s.replace(',', '.').toDoubleOrNull()?.takeIf { it in min..max && !it.isNaN() } }

/** A select box: the current choice, a menu of [options] on click. */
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
) {
    var open by remember { mutableStateOf(false) }
    Box(modifier) {
        Column(
            Modifier.fillMaxWidth().clip(RoundedCornerShape(9.dp)).background(Brand.Panel)
                .border(1.dp, Brand.Border, RoundedCornerShape(9.dp))
                .clickable(enabled = enabled) { open = true }
                .let { if (tag != null) it.testTag(tag) else it }
                .padding(horizontal = 12.dp, vertical = 7.dp),
        ) {
            Text(label, style = MaterialTheme.typography.labelSmall, color = Brand.TextFaint)
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    selected?.let { display(it) } ?: "—", Modifier.weight(1f),
                    style = MaterialTheme.typography.bodyMedium, color = if (enabled) Brand.Text else Brand.TextFaint,
                    maxLines = 1, overflow = TextOverflow.Ellipsis,
                )
                Icon(Icons.Outlined.ExpandMore, null, Modifier.size(18.dp), tint = Brand.TextDim)
            }
        }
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

/** Segmented choice between a few options. */
@Composable
fun <T> Segmented(options: List<T>, selected: T, onSelect: (T) -> Unit, display: @Composable (T) -> String, modifier: Modifier = Modifier, tagPrefix: String? = null) {
    Row(
        modifier.clip(RoundedCornerShape(9.dp)).background(Brand.Panel).border(1.dp, Brand.Border, RoundedCornerShape(9.dp)).padding(3.dp),
        horizontalArrangement = Arrangement.spacedBy(3.dp),
    ) {
        options.forEach { option ->
            val on = option == selected
            Text(
                display(option),
                Modifier.clip(RoundedCornerShape(7.dp))
                    .background(if (on) Brand.SurfaceHigher else Color.Transparent)
                    .clickable { onSelect(option) }
                    .let { if (tagPrefix != null) it.testTag("$tagPrefix-$option") else it }
                    .padding(horizontal = 12.dp, vertical = 6.dp),
                style = MaterialTheme.typography.labelLarge,
                color = if (on) Brand.Text else Brand.TextDim,
            )
        }
    }
}

@Composable
fun LabeledSwitch(label: String, checked: Boolean, onChange: (Boolean) -> Unit, modifier: Modifier = Modifier, note: String? = null, tag: String? = null) {
    Row(modifier, verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text(label, style = MaterialTheme.typography.bodyMedium, color = Brand.Text)
            if (note != null) Text(note, style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
        }
        Switch(
            checked, onChange, Modifier.let { if (tag != null) it.testTag(tag) else it },
            colors = SwitchDefaults.colors(checkedTrackColor = Brand.Accent, uncheckedTrackColor = Brand.SurfaceHigher, uncheckedBorderColor = Brand.BorderStrong),
        )
    }
}

/** A command or code in a mono box with a copy button. */
@Composable
fun CopyBox(text: String, modifier: Modifier = Modifier, label: String? = null, tag: String? = null) {
    val platform = LocalPlatform.current
    var copied by remember { mutableStateOf(false) }
    LaunchedEffect(copied) {
        if (copied) {
            delay(1500)
            copied = false
        }
    }
    Column(modifier) {
        if (label != null) {
            Caption(label)
            Spacer(Modifier.height(5.dp))
        }
        Row(
            Modifier.fillMaxWidth().clip(RoundedCornerShape(9.dp)).background(Brand.BgBottom).border(1.dp, Brand.Border, RoundedCornerShape(9.dp))
                .padding(start = 12.dp, end = 4.dp, top = 4.dp, bottom = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            SelectionContainer(Modifier.weight(1f)) { Mono(text, color = Brand.Text, size = 12.5f) }
            TextButton(
                onClick = { platform.copyText(text); copied = true },
                modifier = Modifier.let { if (tag != null) it.testTag(tag) else it },
            ) {
                Icon(if (copied) Icons.Outlined.Done else Icons.Outlined.ContentCopy, null, Modifier.size(15.dp), tint = if (copied) Brand.Good else Brand.TextDim)
                Spacer(Modifier.width(5.dp))
                Text(stringResource(if (copied) Res.string.action_copied else Res.string.action_copy), style = MaterialTheme.typography.labelMedium, color = if (copied) Brand.Good else Brand.TextDim)
            }
        }
    }
}

/** A short explanation with an info icon. */
@Composable
fun InfoNote(text: String, modifier: Modifier = Modifier, color: Color = Brand.Info) {
    Row(
        modifier.clip(RoundedCornerShape(9.dp)).background(color.copy(alpha = 0.08f)).border(1.dp, color.copy(alpha = 0.22f), RoundedCornerShape(9.dp)).padding(10.dp),
        verticalAlignment = Alignment.Top,
    ) {
        Icon(Icons.Outlined.Info, null, Modifier.size(16.dp).padding(top = 1.dp), tint = color)
        Spacer(Modifier.width(8.dp))
        Text(text, style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
    }
}

/** Nothing here yet: what this place is for and what to do first. */
@Composable
fun EmptyState(icon: ImageVector, title: String, body: String, modifier: Modifier = Modifier, action: @Composable (() -> Unit)? = null) {
    Column(modifier.padding(32.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        Box(Modifier.size(52.dp).clip(RoundedCornerShape(14.dp)).background(Brand.SurfaceHigh).border(1.dp, Brand.Border, RoundedCornerShape(14.dp)), contentAlignment = Alignment.Center) {
            Icon(icon, null, Modifier.size(24.dp), tint = Brand.Accent)
        }
        Spacer(Modifier.height(14.dp))
        Text(title, style = MaterialTheme.typography.titleMedium, color = Brand.Text)
        Spacer(Modifier.height(4.dp))
        Text(body, style = MaterialTheme.typography.bodyMedium, color = Brand.TextDim, modifier = Modifier.widthIn(max = 460.dp))
        if (action != null) {
            Spacer(Modifier.height(16.dp))
            action()
        }
    }
}

@Composable
fun ConfirmDialog(title: String, body: String, confirm: String, onConfirm: () -> Unit, onDismiss: () -> Unit, danger: Boolean = false) {
    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = Brand.SurfaceHigh,
        title = { Text(title, style = MaterialTheme.typography.titleLarge) },
        text = { Text(body, style = MaterialTheme.typography.bodyMedium, color = Brand.TextDim) },
        confirmButton = {
            Button(
                onClick = { onConfirm(); onDismiss() },
                colors = ButtonDefaults.buttonColors(containerColor = if (danger) Brand.Bad else Brand.Accent, contentColor = Color.White),
                modifier = Modifier.testTag("confirm"),
            ) { Text(confirm) }
        },
        dismissButton = { TextButton(onDismiss) { Text(stringResource(Res.string.action_cancel), color = Brand.TextDim) } },
    )
}

/** A key/value line in detail lists. */
@Composable
fun KeyValue(key: String, value: String, modifier: Modifier = Modifier, mono: Boolean = true, valueColor: Color = Brand.Text) {
    Row(modifier.fillMaxWidth().padding(vertical = 2.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(key, Modifier.weight(1f), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, maxLines = 1)
        if (mono) Mono(value, color = valueColor, size = 12f, maxLines = 1)
        else Text(value, style = MaterialTheme.typography.bodySmall, color = valueColor, maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
}

@Composable
fun SmallIconButton(icon: ImageVector, description: String?, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true, tint: Color = Brand.TextDim) {
    IconButton(onClick, modifier.size(30.dp), enabled = enabled) {
        Icon(icon, description, Modifier.size(17.dp), tint = if (enabled) tint else Brand.TextFaint.copy(alpha = 0.5f))
    }
}
