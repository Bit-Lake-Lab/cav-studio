package com.bitlakelab.cavstudio.desktop

import com.bitlakelab.cavstudio.app.Platform
import com.bitlakelab.cavstudio.app.PickedFile
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.swing.Swing
import kotlinx.coroutines.withContext
import java.awt.FileDialog
import java.awt.Frame
import java.awt.Toolkit
import java.awt.datatransfer.DataFlavor
import java.awt.datatransfer.StringSelection
import java.io.File
import java.util.TimeZone

/** The desktop's clipboard, file dialogs and clock. */
class DesktopPlatform(private val owner: () -> Frame? = { null }) : Platform {
    override fun copyText(text: String) {
        Toolkit.getDefaultToolkit().systemClipboard.setContents(StringSelection(text), null)
    }

    override fun pasteText(): String? = runCatching {
        Toolkit.getDefaultToolkit().systemClipboard.getData(DataFlavor.stringFlavor) as? String
    }.getOrNull()

    override suspend fun pickTextFile(title: String, extensions: List<String>): PickedFile? {
        val file = withContext(Dispatchers.Swing) {
            val dialog = FileDialog(owner(), title, FileDialog.LOAD)
            dialog.setFilenameFilter { _, name -> extensions.any { name.endsWith(".$it", ignoreCase = true) } }
            dialog.isVisible = true
            dialog.file?.let { File(dialog.directory, it) }
        } ?: return null
        return withContext(Dispatchers.IO) {
            require(file.length() <= MAX_TEXT) { "${file.name} is larger than ${MAX_TEXT / (1 shl 20)} MB" }
            PickedFile(file.name, file.readText())
        }
    }

    override suspend fun saveFile(title: String, suggestedName: String, bytes: ByteArray): String? {
        val file = withContext(Dispatchers.Swing) {
            val dialog = FileDialog(owner(), title, FileDialog.SAVE)
            dialog.file = suggestedName
            dialog.isVisible = true
            dialog.file?.let { File(dialog.directory, it) }
        } ?: return null
        withContext(Dispatchers.IO) { file.writeBytes(bytes) }
        return file.path
    }

    override fun utcOffsetMs(t: Long): Long = TimeZone.getDefault().getOffset(t).toLong()

    override fun nowMillis(): Long = System.currentTimeMillis()

    override fun defaultDataDir(): String = AppDirs.defaultControlDataDir().path

    private companion object {
        const val MAX_TEXT = 64L shl 20
    }
}
