package com.bitlakelab.cavstudio.desktop

import java.io.File

/**
 * Where the app keeps its things. The system property `cavstudio.home` (or the environment
 * `CAV_STUDIO_HOME`) puts everything under one folder instead: tests and development runs use it
 * so they never touch the user's real folders.
 */
object AppDirs {
    private val os = System.getProperty("os.name").lowercase()
    private val userHome = File(System.getProperty("user.home"))

    fun home(): File? =
        (System.getProperty("cavstudio.home") ?: System.getenv("CAV_STUDIO_HOME"))?.takeIf { it.isNotBlank() }?.let(::File)

    /** The OS data folder, as Rust's `dirs::data_dir` (so the app and the control agree on the default). */
    fun osDataDir(): File = when {
        os.startsWith("mac") -> userHome.resolve("Library/Application Support")
        os.startsWith("windows") -> System.getenv("APPDATA")?.let(::File) ?: userHome.resolve("AppData/Roaming")
        else -> System.getenv("XDG_DATA_HOME")?.takeIf { it.isNotBlank() }?.let(::File) ?: userHome.resolve(".local/share")
    }

    private fun osConfigDir(): File = when {
        os.startsWith("mac") || os.startsWith("windows") -> osDataDir()
        else -> System.getenv("XDG_CONFIG_HOME")?.takeIf { it.isNotBlank() }?.let(::File) ?: userHome.resolve(".config")
    }

    /** The app's settings folder. */
    fun configDir(): File = home()?.resolve("config") ?: osConfigDir().resolve("CavStudio")

    /** The local control's default data folder: `<OS data>/CavStudio/control`. */
    fun defaultControlDataDir(): File = home()?.resolve("control") ?: osDataDir().resolve("CavStudio/control")

    val isWindows get() = os.startsWith("windows")
}
