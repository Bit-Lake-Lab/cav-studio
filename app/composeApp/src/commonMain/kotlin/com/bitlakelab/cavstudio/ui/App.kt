package com.bitlakelab.cavstudio.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.outlined.AccountTree
import androidx.compose.material.icons.outlined.Dataset
import androidx.compose.material.icons.outlined.Dns
import androidx.compose.material.icons.outlined.ModelTraining
import androidx.compose.material.icons.outlined.Science
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.SpaceDashboard
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Snackbar
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.produceState
import com.bitlakelab.cavstudio.app.LocalPlatform
import kotlinx.coroutines.delay
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.bitlakelab.cavstudio.app.AppController
import com.bitlakelab.cavstudio.app.AppSettings
import com.bitlakelab.cavstudio.app.Connection
import com.bitlakelab.cavstudio.app.ConnectionState
import com.bitlakelab.cavstudio.app.ControlMode
import com.bitlakelab.cavstudio.data.LinkState
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.resources.*
import com.bitlakelab.cavstudio.ui.components.Caption
import com.bitlakelab.cavstudio.ui.components.Dot
import com.bitlakelab.cavstudio.ui.components.Mono
import com.bitlakelab.cavstudio.ui.components.PrimaryButton
import com.bitlakelab.cavstudio.ui.components.SecondaryButton
import com.bitlakelab.cavstudio.ui.screens.ArchitecturesScreen
import com.bitlakelab.cavstudio.ui.screens.DataScreen
import com.bitlakelab.cavstudio.ui.screens.InstancesScreen
import com.bitlakelab.cavstudio.ui.screens.PanelScreen
import com.bitlakelab.cavstudio.ui.screens.PlaygroundScreen
import com.bitlakelab.cavstudio.ui.screens.RunDetailScreen
import com.bitlakelab.cavstudio.ui.screens.RunsScreen
import com.bitlakelab.cavstudio.ui.screens.SettingsScreen
import com.bitlakelab.cavstudio.ui.theme.Brand
import org.jetbrains.compose.resources.StringResource
import org.jetbrains.compose.resources.stringResource

/** The whole app for one [AppController]: the start screen until a control answers, then the studio. */
@Composable
fun StudioApp(controller: AppController, ui: UiState = remember { UiState() }, ticking: Boolean = true) {
    val state by controller.state.collectAsState()
    val settings by controller.settings.collectAsState()
    val snackbar = remember { SnackbarHostState() }
    val scope = rememberCoroutineScope()
    val notifier = remember { Notifier(snackbar, scope) }
    val platform = LocalPlatform.current
    val now by produceState(platform.nowMillis(), ticking) {
        while (ticking) {
            delay(1000)
            value = platform.nowMillis()
        }
    }
    CompositionLocalProvider(LocalNotifier provides notifier, LocalExpert provides settings.expert, LocalNow provides now) {
        Box(Modifier.fillMaxSize().background(Brand.background)) {
            when (val s = state) {
                is ConnectionState.Ready -> StudioShell(s.studio, ui, settings, controller::updateSettings, s.connection, onReconnect = controller::connect)
                is ConnectionState.Starting -> if (ui.screen == Screen.Settings) {
                    SettingsOnly(ui, settings, controller)
                } else StartScreen(s.mode, s.log, null, onRetry = null, onSettings = { ui.section(Screen.Settings) })
                is ConnectionState.Failed -> if (ui.screen == Screen.Settings) {
                    SettingsOnly(ui, settings, controller)
                } else StartScreen(s.mode, s.log, s.message, onRetry = controller::connect, onSettings = { ui.section(Screen.Settings) })
            }
            SnackbarHost(snackbar, Modifier.align(Alignment.BottomCenter).padding(20.dp)) { data ->
                Snackbar(data, containerColor = Brand.SurfaceHigher, contentColor = Brand.Text, shape = RoundedCornerShape(10.dp))
            }
        }
    }
}

@Composable
private fun SettingsOnly(ui: UiState, settings: AppSettings, controller: AppController) {
    Column(Modifier.fillMaxSize()) {
        Row(Modifier.padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
            SecondaryButton(stringResource(Res.string.action_back), { ui.section(Screen.Panel) }, icon = Icons.AutoMirrored.Outlined.ArrowBack)
        }
        SettingsScreen(null, settings, controller::updateSettings, null, onReconnect = { controller.connect(); ui.section(Screen.Panel) })
    }
}

/** The screen shown while the control starts, or when it could not be reached. */
@Composable
fun StartScreen(mode: ControlMode, log: List<String>, error: String?, onRetry: (() -> Unit)?, onSettings: () -> Unit) {
    Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
        Column(Modifier.widthIn(max = 620.dp).padding(32.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            BrandMark(big = true)
            Spacer(Modifier.height(28.dp))
            if (error == null) {
                CircularProgressIndicator(Modifier.size(28.dp), color = Brand.Accent, strokeWidth = 2.5.dp)
                Spacer(Modifier.height(14.dp))
                Text(
                    stringResource(if (mode == ControlMode.Local) Res.string.start_local else Res.string.start_remote),
                    style = MaterialTheme.typography.titleMedium, color = Brand.Text,
                )
            } else {
                Text(stringResource(Res.string.start_failed), style = MaterialTheme.typography.titleLarge, color = Brand.Text)
                Spacer(Modifier.height(6.dp))
                Text(error, style = MaterialTheme.typography.bodyMedium, color = Brand.Bad, modifier = Modifier.testTag("start-error"))
                Spacer(Modifier.height(16.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    if (onRetry != null) PrimaryButton(stringResource(Res.string.action_retry), onRetry)
                    SecondaryButton(stringResource(Res.string.nav_settings), onSettings)
                }
            }
            if (log.isNotEmpty()) {
                Spacer(Modifier.height(20.dp))
                Column(
                    Modifier.fillMaxWidth().heightIn(max = 220.dp).clip(RoundedCornerShape(10.dp)).background(Brand.BgBottom)
                        .border(1.dp, Brand.Border, RoundedCornerShape(10.dp)).verticalScroll(rememberScrollState()).padding(12.dp),
                ) {
                    log.takeLast(40).forEach { Mono(it, color = Brand.TextDim, size = 11.5f) }
                }
            }
        }
    }
}

@Composable
fun BrandMark(big: Boolean = false) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        val s = if (big) 44.dp else 30.dp
        Box(Modifier.size(s).clip(RoundedCornerShape(if (big) 12.dp else 8.dp)).background(Brand.accent), contentAlignment = Alignment.Center) {
            Text("C", color = Color.White, style = if (big) MaterialTheme.typography.headlineMedium else MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
        }
        Spacer(Modifier.width(if (big) 14.dp else 10.dp))
        Column {
            Text("CavStudio", style = if (big) MaterialTheme.typography.headlineMedium else MaterialTheme.typography.titleMedium, color = Brand.Text)
            if (big) Text(stringResource(Res.string.app_tagline), style = MaterialTheme.typography.bodyMedium, color = Brand.TextDim)
        }
    }
}

private data class NavItem(val screen: Screen, val label: StringResource, val icon: ImageVector, val tag: String)

private val navItems = listOf(
    NavItem(Screen.Panel, Res.string.nav_panel, Icons.Outlined.SpaceDashboard, "nav-panel"),
    NavItem(Screen.Instances, Res.string.nav_instances, Icons.Outlined.Dns, "nav-instances"),
    NavItem(Screen.Data, Res.string.nav_data, Icons.Outlined.Dataset, "nav-data"),
    NavItem(Screen.Architectures, Res.string.nav_architectures, Icons.Outlined.AccountTree, "nav-architectures"),
    NavItem(Screen.Runs, Res.string.nav_runs, Icons.Outlined.ModelTraining, "nav-runs"),
    NavItem(Screen.Playground, Res.string.nav_playground, Icons.Outlined.Science, "nav-playground"),
    NavItem(Screen.Settings, Res.string.nav_settings, Icons.Outlined.Settings, "nav-settings"),
)

/** The studio for one connected control: sidebar and the current screen. */
@Composable
fun StudioShell(
    studio: Studio,
    ui: UiState,
    settings: AppSettings,
    onSettings: ((AppSettings) -> AppSettings) -> Unit,
    connection: Connection?,
    onReconnect: () -> Unit = {},
) {
    Row(Modifier.fillMaxSize()) {
        Sidebar(studio, ui, connection)
        androidx.compose.runtime.CompositionLocalProvider(LocalControlIsLocal provides (connection?.local != false)) {
        Box(Modifier.weight(1f).fillMaxHeight()) {
            when (val screen = ui.screen) {
                Screen.Panel -> PanelScreen(studio, ui)
                Screen.Instances -> InstancesScreen(studio, ui)
                Screen.Data -> DataScreen(studio)
                Screen.Architectures -> ArchitecturesScreen(studio)
                Screen.Runs -> RunsScreen(studio, ui)
                is Screen.RunDetail -> RunDetailScreen(studio, ui, screen.id)
                Screen.Playground -> PlaygroundScreen(studio, ui)
                Screen.Settings -> SettingsScreen(studio, settings, onSettings, connection, onReconnect)
            }
        }
        }
    }
}

@Composable
private fun Sidebar(studio: Studio, ui: UiState, connection: Connection?) {
    val link by studio.link.collectAsState()
    val status by studio.status.collectAsState()
    Column(
        Modifier.width(232.dp).fillMaxHeight().background(Brand.Panel.copy(alpha = 0.85f)).padding(horizontal = 14.dp, vertical = 18.dp),
    ) {
        Box(Modifier.padding(horizontal = 6.dp)) { BrandMark() }
        Spacer(Modifier.height(26.dp))
        navItems.forEach { item ->
            val selected = ui.screen == item.screen || (item.screen == Screen.Runs && ui.screen is Screen.RunDetail)
            NavRow(stringResource(item.label), item.icon, selected, item.tag) { ui.section(item.screen) }
            if (item.screen == Screen.Playground) Spacer(Modifier.height(10.dp))
        }
        Spacer(Modifier.weight(1f))
        Column(
            Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(Brand.Surface).border(1.dp, Brand.Border, RoundedCornerShape(10.dp)).padding(12.dp),
        ) {
            Caption(stringResource(if (connection?.local != false) Res.string.control_local else Res.string.control_remote))
            Spacer(Modifier.height(6.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                val (color, text) = when (link) {
                    LinkState.Live -> Brand.Good to stringResource(Res.string.link_live)
                    LinkState.Connecting -> Brand.Warn to stringResource(Res.string.link_connecting)
                    LinkState.Reconnecting -> Brand.Warn to stringResource(Res.string.link_reconnecting)
                }
                Dot(color)
                Spacer(Modifier.width(7.dp))
                Text(text, style = MaterialTheme.typography.labelLarge, color = Brand.Text, modifier = Modifier.testTag("link-state"))
            }
            connection?.url?.let {
                Spacer(Modifier.height(4.dp))
                Mono(it.removePrefix("http://"), color = Brand.TextFaint, size = 11f, maxLines = 1)
            }
            status?.let {
                Spacer(Modifier.height(2.dp))
                Mono("control ${it.controlVersion} · API ${it.apiVersion}", color = Brand.TextFaint, size = 10.5f, maxLines = 1)
            }
        }
    }
}

@Composable
private fun NavRow(label: String, icon: ImageVector, selected: Boolean, tag: String, onClick: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().padding(vertical = 1.dp).clip(RoundedCornerShape(9.dp))
            .background(if (selected) Brand.SurfaceHigh else Color.Transparent)
            .clickable(onClick = onClick).testTag(tag).padding(horizontal = 10.dp, vertical = 9.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(Modifier.width(3.dp).height(16.dp).clip(RoundedCornerShape(2.dp)).background(if (selected) Brand.accent else androidx.compose.ui.graphics.SolidColor(Color.Transparent)))
        Spacer(Modifier.width(9.dp))
        Icon(icon, null, Modifier.size(18.dp), tint = if (selected) Brand.Cyan else Brand.TextDim)
        Spacer(Modifier.width(11.dp))
        Text(label, style = MaterialTheme.typography.labelLarge, color = if (selected) Brand.Text else Brand.TextDim, maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
}

/** The title row of a screen: back arrow when there is history, title, subtitle, actions. */
@Composable
fun ScreenHeader(title: String, subtitle: String? = null, ui: UiState? = null, actions: @Composable RowScope.() -> Unit = {}) {
    Row(Modifier.fillMaxWidth().padding(start = 28.dp, end = 28.dp, top = 22.dp, bottom = 14.dp), verticalAlignment = Alignment.CenterVertically) {
        if (ui?.canGoBack == true) {
            Box(
                Modifier.size(32.dp).clip(RoundedCornerShape(8.dp)).border(1.dp, Brand.Border, RoundedCornerShape(8.dp)).clickable { ui.goBack() }.testTag("back"),
                contentAlignment = Alignment.Center,
            ) { Icon(Icons.AutoMirrored.Outlined.ArrowBack, null, Modifier.size(17.dp), tint = Brand.TextDim) }
            Spacer(Modifier.width(12.dp))
        }
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.headlineSmall, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
            if (subtitle != null) Text(subtitle, style = MaterialTheme.typography.bodyMedium, color = Brand.TextDim, maxLines = 2, overflow = TextOverflow.Ellipsis)
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically, content = actions)
    }
}
