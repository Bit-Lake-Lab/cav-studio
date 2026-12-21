package com.bitlakelab.cavstudio.desktop

import com.bitlakelab.cavstudio.app.AppSettings
import com.bitlakelab.cavstudio.app.ControlMode
import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.runBlocking
import java.io.File
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.nio.file.Files
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.test.AfterTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

class ControlLauncherTest {
    private val tmp: File = Files.createTempDirectory("cavstudio-launcher").toFile()
    private val launchers = mutableListOf<ControlLauncher>()

    @AfterTest
    fun cleanup() {
        launchers.forEach { it.stopProcess() }
        tmp.deleteRecursively()
    }

    private fun freePort(): Int = ServerSocket(0).use { it.localPort }

    private fun fakeCommand(vararg extra: String): List<String> {
        val java = File(System.getProperty("java.home"), "bin/java").path
        return listOf(java, "-cp", System.getProperty("java.class.path"), FakeControlMain::class.java.name) + extra
    }

    private fun launcher(command: List<String>?, timeoutMs: Long = 20_000) =
        ControlLauncher({ File(tmp, "default") }, { command }, timeoutMs).also { launchers += it }

    private fun portOpen(port: Int) = runCatching { Socket("127.0.0.1", port).close() }.isSuccess

    @Test
    fun startsTheControlReadsTheTokenAndStopsIt() = runBlocking {
        val port = freePort()
        val dir = File(tmp, "control")
        val log = CopyOnWriteArrayList<String>()
        val launcher = launcher(fakeCommand("--slow"))
        val c = launcher.connect(AppSettings(dataDir = dir.path, port = port)) { log += it }
        assertEquals("http://127.0.0.1:$port", c.url)
        assertTrue(c.local)
        assertEquals(dir.absolutePath, c.dataDir)
        assertEquals(File(dir, "admin.token").readText().trim(), c.token)
        assertTrue(c.token.startsWith("tok-"))
        assertTrue(log.first().contains("--data-dir ${dir.absolutePath} --listen 0.0.0.0:$port"), log.first())
        assertTrue(launcher.running)
        assertTrue(portOpen(port))

        launcher.disconnect()
        assertFalse(launcher.running)
        assertFalse(portOpen(port), "the control is gone")
        assertTrue(File(dir, "control.log").readText().contains("listening on 0.0.0.0:$port"))
    }

    @Test
    fun usesTheDefaultDataDirWhenNoneIsSet() = runBlocking {
        val port = freePort()
        val c = launcher(fakeCommand()).connect(AppSettings(port = port)) {}
        assertEquals(File(tmp, "default").absolutePath, c.dataDir)
    }

    @Test
    fun reusesItsOwnControlStillRunning() = runBlocking {
        val port = freePort()
        val dir = File(tmp, "shared")
        val first = launcher(fakeCommand())
        val c1 = first.connect(AppSettings(dataDir = dir.path, port = port)) {}
        val log = CopyOnWriteArrayList<String>()
        val c2 = launcher(null).connect(AppSettings(dataDir = dir.path, port = port)) { log += it }
        assertEquals(c1.token, c2.token)
        assertTrue(log.any { "reusing" in it })
    }

    @Test
    fun refusesAPortUsedBySomethingElse() = runBlocking {
        val port = freePort()
        val other = HttpServer.create(InetSocketAddress("127.0.0.1", port), 0)
        other.createContext("/v1/status") { it.sendResponseHeaders(200, -1); it.close() }
        other.createContext("/v1/nodes") { it.sendResponseHeaders(401, -1); it.close() }
        other.start()
        try {
            val e = assertFailsWith<IllegalStateException> { launcher(fakeCommand()).connect(AppSettings(dataDir = File(tmp, "x").path, port = port)) {} }
            assertTrue("port $port is in use" in e.message.orEmpty(), e.message)
        } finally {
            other.stop(0)
        }
    }

    @Test
    fun reportsAControlThatExits() = runBlocking {
        val e = assertFailsWith<IllegalStateException> {
            launcher(fakeCommand("--fail")).connect(AppSettings(dataDir = File(tmp, "y").path, port = freePort())) {}
        }
        assertTrue("exited with code 3" in e.message.orEmpty(), e.message)
    }

    @Test
    fun reportsAMissingBinary() = runBlocking {
        val e = assertFailsWith<IllegalStateException> { launcher(null).connect(AppSettings(dataDir = File(tmp, "z").path, port = freePort())) {} }
        assertTrue("CAV_STUDIO_CONTROL_BIN" in e.message.orEmpty())
    }

    @Test
    fun remoteModeNeedsNoProcess() = runBlocking {
        val c = launcher(null).connect(AppSettings(mode = ControlMode.Remote, remoteUrl = " http://lab:7700/ ", remoteToken = " t ")) {}
        assertEquals("http://lab:7700", c.url)
        assertEquals("t", c.token)
        assertFalse(c.local)
        assertFailsWith<IllegalArgumentException> { launcher(null).connect(AppSettings(mode = ControlMode.Remote, remoteUrl = "lab:7700")) {} }
        Unit
    }

    @Test
    fun locatesTheBinaryInOrder() {
        val res = File(tmp, "res").apply { mkdirs() }
        val repo = File(tmp, "repo")
        val built = File(repo, "rust/target/release/${ControlLauncher.exeName}").apply { parentFile.mkdirs(); writeText("") }
        val cwd = File(repo, "app/composeApp").apply { mkdirs() }

        assertEquals(File("/opt/x"), ControlLauncher.locateControl(mapOf("CAV_STUDIO_CONTROL_BIN" to "/opt/x"), res.path, cwd))
        assertEquals(built.absoluteFile, ControlLauncher.locateControl(emptyMap(), res.path, cwd))
        val bundled = File(res, ControlLauncher.exeName).apply { writeText("") }
        assertEquals(bundled, ControlLauncher.locateControl(emptyMap(), res.path, cwd))
        assertNull(ControlLauncher.locateControl(emptyMap(), null, File(tmp, "elsewhere").apply { mkdirs() }))
    }
}

class DesktopStoreTest {
    private val tmp: File = Files.createTempDirectory("cavstudio-settings").toFile()

    @AfterTest
    fun cleanup() {
        tmp.deleteRecursively()
    }

    @Test
    fun settingsRoundTripAndSurviveGarbage() {
        val file = File(tmp, "config/settings.json")
        val store = DesktopSettingsStore(file)
        assertEquals(AppSettings(), store.load())
        val s = AppSettings(ControlMode.Remote, "/data", 7800, "http://lab:7700", "tok", expert = true, language = "en")
        store.save(s)
        assertEquals(s, DesktopSettingsStore(file).load())
        file.writeText("{not json")
        assertEquals(AppSettings(), store.load())
    }

    @Test
    fun testsNeverUseTheRealFolders() {
        val home = System.getProperty("cavstudio.home")
        assertTrue(!home.isNullOrBlank(), "the test task sets cavstudio.home")
        assertTrue(AppDirs.configDir().path.startsWith(home))
        assertTrue(AppDirs.defaultControlDataDir().path.startsWith(home))
        assertTrue(AppDirs.osDataDir().path.isNotEmpty())
    }
}
