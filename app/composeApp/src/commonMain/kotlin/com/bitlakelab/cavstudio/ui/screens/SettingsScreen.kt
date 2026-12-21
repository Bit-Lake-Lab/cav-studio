package com.bitlakelab.cavstudio.ui.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import com.bitlakelab.cavstudio.app.AppSettings
import com.bitlakelab.cavstudio.app.Connection
import com.bitlakelab.cavstudio.app.ControlMode
import com.bitlakelab.cavstudio.app.LocalPlatform
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.domain.Fmt
import com.bitlakelab.cavstudio.resources.*
import com.bitlakelab.cavstudio.ui.ScreenHeader
import com.bitlakelab.cavstudio.ui.components.Caption
import com.bitlakelab.cavstudio.ui.components.CopyBox
import com.bitlakelab.cavstudio.ui.components.Field
import com.bitlakelab.cavstudio.ui.components.InfoNote
import com.bitlakelab.cavstudio.ui.components.KeyValue
import com.bitlakelab.cavstudio.ui.components.LabeledSwitch
import com.bitlakelab.cavstudio.ui.components.NumberField
import com.bitlakelab.cavstudio.ui.components.FormRow
import com.bitlakelab.cavstudio.ui.components.Panel
import com.bitlakelab.cavstudio.ui.components.PrimaryButton
import com.bitlakelab.cavstudio.ui.components.SecondaryButton
import com.bitlakelab.cavstudio.ui.components.Segmented
import com.bitlakelab.cavstudio.ui.components.parseInt
import com.bitlakelab.cavstudio.ui.theme.Brand
import org.jetbrains.compose.resources.stringResource

@Composable
fun SettingsScreen(
    studio: Studio?,
    settings: AppSettings,
    onSettings: ((AppSettings) -> AppSettings) -> Unit,
    connection: Connection?,
    onReconnect: () -> Unit,
) {
    val platform = LocalPlatform.current
    var mode by remember(settings) { mutableStateOf(settings.mode) }
    var dataDir by remember(settings) { mutableStateOf(settings.dataDir.orEmpty()) }
    var port by remember(settings) { mutableStateOf(settings.port) }
    var url by remember(settings) { mutableStateOf(settings.remoteUrl) }
    var token by remember(settings) { mutableStateOf(settings.remoteToken) }
    val draft = settings.copy(mode = mode, dataDir = dataDir.trim().ifEmpty { null }, port = port, remoteUrl = url.trim(), remoteToken = token.trim())
    val changed = draft.controlDiffers(settings)

    Column(Modifier.fillMaxSize()) {
        ScreenHeader(stringResource(Res.string.nav_settings), stringResource(Res.string.settings_subtitle))
        Column(
            Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(start = 28.dp, end = 28.dp, bottom = 28.dp).widthIn(max = 860.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Panel(Modifier.fillMaxWidth()) {
                Caption(stringResource(Res.string.settings_control))
                Spacer(Modifier.height(10.dp))
                Segmented(ControlMode.entries, mode, { mode = it }, {
                    stringResource(if (it == ControlMode.Local) Res.string.control_local else Res.string.control_remote)
                }, tagPrefix = "mode")
                Spacer(Modifier.height(8.dp))
                Text(
                    stringResource(if (mode == ControlMode.Local) Res.string.settings_local_note else Res.string.settings_remote_note),
                    style = MaterialTheme.typography.bodySmall, color = Brand.TextDim,
                )
                Spacer(Modifier.height(12.dp))
                if (mode == ControlMode.Local) {
                    FormRow(Modifier.testTag("settings-local-row")) {
                        Field(
                            dataDir, { dataDir = it }, stringResource(Res.string.settings_data_dir), Modifier.weight(1f).testTag("settings-data-dir"), mono = true,
                            placeholder = platform.defaultDataDir(), supporting = stringResource(Res.string.settings_default_dir, platform.defaultDataDir()),
                        )
                        NumberField(port, { port = it }, stringResource(Res.string.settings_port), parseInt(1, 65535), Modifier.width(140.dp).testTag("settings-port"))
                    }
                    connection?.binary?.let {
                        Spacer(Modifier.height(8.dp))
                        KeyValue(stringResource(Res.string.settings_binary), it)
                    }
                } else {
                    Field(url, { url = it }, stringResource(Res.string.settings_url), Modifier.fillMaxWidth().testTag("settings-url"), mono = true, placeholder = "http://192.168.1.20:7700")
                    Spacer(Modifier.height(8.dp))
                    Field(token, { token = it }, stringResource(Res.string.settings_token), Modifier.fillMaxWidth().testTag("settings-token"), mono = true)
                    Spacer(Modifier.height(6.dp))
                    InfoNote(stringResource(Res.string.settings_token_note))
                }
                Spacer(Modifier.height(12.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    PrimaryButton(
                        stringResource(if (mode == ControlMode.Local) Res.string.settings_apply_local else Res.string.settings_apply_remote),
                        { if (changed) onSettings { draft } else onReconnect() },
                        Modifier.testTag("settings-apply"),
                        enabled = mode == ControlMode.Local || url.isNotBlank(),
                    )
                    if (changed) SecondaryButton(stringResource(Res.string.action_cancel), {
                        mode = settings.mode; dataDir = settings.dataDir.orEmpty(); port = settings.port; url = settings.remoteUrl; token = settings.remoteToken
                    })
                }
            }
            Panel(Modifier.fillMaxWidth()) {
                Caption(stringResource(Res.string.settings_interface))
                Spacer(Modifier.height(10.dp))
                LabeledSwitch(
                    stringResource(Res.string.settings_expert), settings.expert, { on -> onSettings { it.copy(expert = on) } },
                    Modifier.fillMaxWidth(), note = stringResource(Res.string.settings_expert_note), tag = "settings-expert",
                )
                Spacer(Modifier.height(12.dp))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(stringResource(Res.string.settings_language), Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium, color = Brand.Text)
                    Segmented(listOf("es", "en"), settings.language, { lang -> onSettings { it.copy(language = lang) } }, { if (it == "es") "Español" else "English" }, tagPrefix = "lang")
                }
            }
            if (studio != null) StatusPanel(studio, connection)
        }
    }
}

@Composable
private fun StatusPanel(studio: Studio, connection: Connection?) {
    val status by studio.status.collectAsState()
    val platform = LocalPlatform.current
    Panel(Modifier.fillMaxWidth().testTag("settings-status")) {
        Caption(stringResource(Res.string.settings_status))
        Spacer(Modifier.height(10.dp))
        connection?.let { KeyValue(stringResource(Res.string.settings_url), it.url) }
        connection?.dataDir?.let { KeyValue(stringResource(Res.string.settings_data_dir), it) }
        status?.let { s ->
            KeyValue("API", s.apiVersion)
            KeyValue(stringResource(Res.string.settings_control_version), s.controlVersion)
            KeyValue(stringResource(Res.string.settings_started), Fmt.timeOfDay(s.startedAt, platform.utcOffsetMs(s.startedAt)))
            Spacer(Modifier.height(10.dp))
            if (s.serverUrls.isNotEmpty()) {
                Text(stringResource(Res.string.settings_agent_urls), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
                Spacer(Modifier.height(6.dp))
                s.serverUrls.forEach { u ->
                    CopyBox(u)
                    Spacer(Modifier.height(6.dp))
                }
            }
        }
    }
}
