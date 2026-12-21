package com.bitlakelab.cavstudio.desktop

import com.bitlakelab.cavstudio.app.AppSettings
import com.bitlakelab.cavstudio.app.SettingsStore
import kotlinx.serialization.json.Json
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/** Settings as JSON in [file]; a missing or unreadable file gives the defaults. */
class DesktopSettingsStore(private val file: File) : SettingsStore {
    private val json = Json {
        ignoreUnknownKeys = true
        encodeDefaults = true
        prettyPrint = true
    }

    override fun load(): AppSettings = runCatching { json.decodeFromString(AppSettings.serializer(), file.readText()) }.getOrDefault(AppSettings())

    override fun save(settings: AppSettings) {
        file.parentFile?.mkdirs()
        val tmp = File(file.parentFile, file.name + ".tmp")
        tmp.writeText(json.encodeToString(AppSettings.serializer(), settings))
        // the settings hold a token: only the user reads them
        runCatching {
            tmp.setReadable(false, false); tmp.setReadable(true, true)
            tmp.setWritable(false, false); tmp.setWritable(true, true)
        }
        Files.move(tmp.toPath(), file.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
    }
}
