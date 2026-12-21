package com.bitlakelab.cavstudio.app

import androidx.compose.runtime.staticCompositionLocalOf

/** A text file the user picked. */
data class PickedFile(val name: String, val text: String)

/** What the UI needs from the operating system. */
interface Platform {
    fun copyText(text: String)
    fun pasteText(): String?

    /** Asks for a text file with one of [extensions] (without dots); null when cancelled. */
    suspend fun pickTextFile(title: String, extensions: List<String>): PickedFile?

    /** Asks where to save [bytes]; returns the path written, null when cancelled. */
    suspend fun saveFile(title: String, suggestedName: String, bytes: ByteArray): String?

    /** Milliseconds to add to UTC for local times of day. */
    fun utcOffsetMs(t: Long): Long

    fun nowMillis(): Long

    /** The local control's default data folder (the OS data folder + `CavStudio/control`). */
    fun defaultDataDir(): String
}

val LocalPlatform = staticCompositionLocalOf<Platform> { error("no Platform provided") }
