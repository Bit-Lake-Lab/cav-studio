package com.bitlakelab.cavstudio

import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.remember
import androidx.compose.ui.unit.DpSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import androidx.compose.ui.window.rememberWindowState
import com.bitlakelab.cavstudio.api.KtorStudioApi
import com.bitlakelab.cavstudio.app.AppController
import com.bitlakelab.cavstudio.app.LocalPlatform
import com.bitlakelab.cavstudio.desktop.AppDirs
import com.bitlakelab.cavstudio.desktop.ControlLauncher
import com.bitlakelab.cavstudio.desktop.DesktopPlatform
import com.bitlakelab.cavstudio.desktop.DesktopSettingsStore
import com.bitlakelab.cavstudio.ui.StudioApp
import com.bitlakelab.cavstudio.ui.theme.CavStudioTheme
import io.ktor.client.engine.okhttp.OkHttp
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import java.util.Locale

fun main() {
    // The app is dark: ask macOS for a dark title bar too. Must be set before the first AWT window.
    if (System.getProperty("os.name").orEmpty().lowercase().startsWith("mac")) {
        System.setProperty("apple.awt.application.appearance", "NSAppearanceNameDarkAqua")
    }
    val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    val launcher = ControlLauncher()
    lateinit var controller: AppController
    controller = AppController(
        store = DesktopSettingsStore(AppDirs.configDir().resolve("settings.json")),
        connector = launcher,
        // every request names the interface language: the control answers messages in it
        apiFactory = { KtorStudioApi(it.url, it.token, OkHttp.create(), language = { controller.settings.value.language }) },
        scope = scope,
        clock = System::currentTimeMillis,
    )
    controller.start()
    application {
        val settings by controller.settings.collectAsState()
        val windowState = rememberWindowState(size = DpSize(1440.dp, 920.dp))
        Window(
            onCloseRequest = {
                controller.shutdown()
                exitApplication()
            },
            title = "CavStudio",
            state = windowState,
        ) {
            window.minimumSize = java.awt.Dimension(1100, 720)
            val platform = remember { DesktopPlatform { window } }
            // Compose resources pick strings by the default locale: switch it, then rebuild the tree.
            Locale.setDefault(Locale.forLanguageTag(settings.language))
            key(settings.language) {
                CompositionLocalProvider(LocalPlatform provides platform) {
                    CavStudioTheme { StudioApp(controller) }
                }
            }
        }
    }
}
