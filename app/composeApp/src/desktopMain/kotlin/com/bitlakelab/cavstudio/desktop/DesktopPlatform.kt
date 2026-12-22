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
import javax.swing.JFileChooser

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

    override suspend fun pickTextFiles(title: String, extensions: List<String>): List<PickedFile> {
        val files = withContext(Dispatchers.Swing) {
            val dialog = FileDialog(owner(), title, FileDialog.LOAD)
            dialog.isMultipleMode = true
            dialog.setFilenameFilter { _, name -> extensions.any { name.endsWith(".$it", ignoreCase = true) } }
            dialog.isVisible = true
            dialog.files.orEmpty().toList()
        }
        if (files.isEmpty()) return emptyList()
        return withContext(Dispatchers.IO) {
            require(files.sumOf { it.length() } <= MAX_UPLOAD) { "the files add up to more than ${MAX_UPLOAD / (1 shl 20)} MB: use a folder on a local control" }
            files.map { PickedFile(it.name, it.readText()) }
        }
    }

    override suspend fun pickPath(title: String, folder: Boolean): String? = withContext(Dispatchers.Swing) {
        if (isMac) {
            // the native dialog picks folders only with this property set while it is open
            val key = "apple.awt.fileDialogForDirectories"
            System.setProperty(key, folder.toString())
            try {
                val dialog = FileDialog(owner(), title, FileDialog.LOAD)
                dialog.isVisible = true
                dialog.file?.let { File(dialog.directory, it).absolutePath }
            } finally {
                System.setProperty(key, "false")
            }
        } else {
            val chooser = JFileChooser().apply {
                dialogTitle = title
                fileSelectionMode = if (folder) JFileChooser.DIRECTORIES_ONLY else JFileChooser.FILES_ONLY
            }
            if (chooser.showOpenDialog(owner()) == JFileChooser.APPROVE_OPTION) chooser.selectedFile.absolutePath else null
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

        /** What an upload may add up to (the control takes bodies up to 1 GiB). */
        const val MAX_UPLOAD = 512L shl 20
        val isMac = System.getProperty("os.name").orEmpty().lowercase().contains("mac")
    }
}
