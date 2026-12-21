package com.bitlakelab.cavstudio.desktop

import com.bitlakelab.cavstudio.app.AppSettings
import com.bitlakelab.cavstudio.app.Connection
import com.bitlakelab.cavstudio.app.ControlConnector
import com.bitlakelab.cavstudio.app.ControlMode
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import java.io.File
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.time.Duration
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread

/**
 * Starts the local `cav-studio-control` (or reaches a remote one). The binary is, in order: the
 * environment `CAV_STUDIO_CONTROL_BIN`, the one in the app's resources, or the release build of
 * `rust/` in the repository the app runs from. It runs with `--data-dir <dir> --listen
 * 0.0.0.0:<port>`; the app waits for `GET /v1/status`, reads `<dir>/admin.token`, and stops the
 * process when it disconnects or exits.
 */
class ControlLauncher(
    private val defaultDataDir: () -> File = AppDirs::defaultControlDataDir,
    /** The command that runs the control, without the arguments the launcher adds. */
    private val command: () -> List<String>? = { locateControl()?.let { listOf(it.absolutePath) } },
    private val startTimeoutMs: Long = 30_000,
) : ControlConnector {
    @Volatile private var process: Process? = null
    private val http: HttpClient = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(2)).build()

    init {
        Runtime.getRuntime().addShutdownHook(Thread { stopProcess() })
    }

    override suspend fun connect(settings: AppSettings, log: (String) -> Unit): Connection = when (settings.mode) {
        ControlMode.Remote -> {
            val url = settings.remoteUrl.trim().trimEnd('/')
            require(url.startsWith("http://") || url.startsWith("https://")) { "remote control address must start with http:// or https://" }
            log("→ $url")
            Connection(url, settings.remoteToken.trim(), local = false)
        }
        ControlMode.Local -> withContext(Dispatchers.IO) { startLocal(settings, log) }
    }

    private suspend fun startLocal(settings: AppSettings, log: (String) -> Unit): Connection {
        stopProcess()
        val dir = (settings.dataDir?.takeIf { it.isNotBlank() }?.let(::File) ?: defaultDataDir()).absoluteFile
        dir.mkdirs()
        val url = "http://127.0.0.1:${settings.port}"
        val tokenFile = File(dir, "admin.token")

        if (answers(url)) {
            // something already serves the port: ours from a previous session (same data dir) or not
            val token = tokenFile.takeIf { it.isFile }?.readText()?.trim()
            if (token != null && authorized(url, token)) {
                log("reusing the control already running at $url")
                return Connection(url, token, local = true, dataDir = dir.path)
            }
            error("port ${settings.port} is in use by another program or another control (change the port in Settings)")
        }

        val cmd = command() ?: error(
            "cav-studio-control was not found: set CAV_STUDIO_CONTROL_BIN, or build it with `cargo build --release` in rust/",
        )
        File(cmd.first()).let { if (it.isFile && !it.canExecute()) it.setExecutable(true) }
        val args = cmd + listOf("--data-dir", dir.path, "--listen", "0.0.0.0:${settings.port}")
        log("$ ${args.joinToString(" ")}")
        val proc = ProcessBuilder(args).directory(dir).redirectErrorStream(true)
            .apply { environment()["NO_COLOR"] = "1" }
            .start()
        process = proc
        val tail = ArrayDeque<String>()
        val logFile = File(dir, "control.log")
        thread(isDaemon = true, name = "cav-studio-control-log") {
            runCatching {
                logFile.appendText("\n--- start ${java.time.Instant.now()} ---\n")
                proc.inputStream.bufferedReader().useLines { lines ->
                    lines.map { it.replace(ANSI, "") }.forEach { line ->
                        logFile.appendText(line + "\n")
                        synchronized(tail) { tail.addLast(line); if (tail.size > 40) tail.removeFirst() }
                        log(line)
                    }
                }
            }
        }

        val deadline = System.currentTimeMillis() + startTimeoutMs
        while (true) {
            if (!proc.isAlive) {
                val lines = synchronized(tail) { tail.toList() }
                process = null
                error("cav-studio-control exited with code ${proc.exitValue()}" + (lines.lastOrNull()?.let { ": $it" } ?: ""))
            }
            if (answers(url)) break
            if (System.currentTimeMillis() > deadline) {
                stopProcess()
                error("cav-studio-control did not answer at $url within ${startTimeoutMs / 1000} s")
            }
            delay(150)
        }
        var token: String? = null
        val tokenDeadline = System.currentTimeMillis() + 5_000
        while (token == null && System.currentTimeMillis() < tokenDeadline) {
            token = tokenFile.takeIf { it.isFile }?.readText()?.trim()?.takeIf { it.isNotEmpty() }
            if (token == null) delay(100)
        }
        log("control ready at $url")
        return Connection(url, token ?: error("no admin token at $tokenFile"), local = true, dataDir = dir.path, binary = cmd.first())
    }

    private fun answers(url: String): Boolean = runCatching {
        val request = HttpRequest.newBuilder(URI("$url/v1/status")).timeout(Duration.ofSeconds(1)).GET().build()
        http.send(request, HttpResponse.BodyHandlers.discarding()).statusCode() == 200
    }.getOrDefault(false)

    private fun authorized(url: String, token: String): Boolean = runCatching {
        val request = HttpRequest.newBuilder(URI("$url/v1/nodes")).timeout(Duration.ofSeconds(2)).header("Authorization", "Bearer $token").GET().build()
        http.send(request, HttpResponse.BodyHandlers.discarding()).statusCode() == 200
    }.getOrDefault(false)

    override fun disconnect() = stopProcess()

    /** Asks the control to stop, then forces it after 5 s. */
    fun stopProcess() {
        val p = process ?: return
        process = null
        p.destroy()
        if (!p.waitFor(5, TimeUnit.SECONDS)) {
            p.destroyForcibly()
            p.waitFor(2, TimeUnit.SECONDS)
        }
    }

    val running: Boolean get() = process?.isAlive == true

    companion object {
        /** Terminal color codes, in case the control writes them anyway. */
        private val ANSI = Regex("\u001B\\[[0-9;]*[A-Za-z]")
        val exeName: String get() = if (AppDirs.isWindows) "cav-studio-control.exe" else "cav-studio-control"

        /** The control binary: env, then the app's resources, then `rust/target/release` above [cwd]. */
        fun locateControl(
            env: Map<String, String> = System.getenv(),
            resourcesDir: String? = System.getProperty("compose.application.resources.dir"),
            cwd: File = File(System.getProperty("user.dir")),
        ): File? {
            env["CAV_STUDIO_CONTROL_BIN"]?.takeIf { it.isNotBlank() }?.let { return File(it) }
            resourcesDir?.let { File(it, exeName) }?.takeIf { it.isFile }?.let { return it }
            var dir: File? = cwd.absoluteFile
            repeat(5) {
                dir?.resolve("rust/target/release/$exeName")?.takeIf { it.isFile }?.let { return it }
                dir = dir?.parentFile
            }
            return null
        }
    }
}
