package com.bitlakelab.cavstudio.app

import com.bitlakelab.cavstudio.testing.FakeStudioApi
import com.bitlakelab.cavstudio.testing.Samples
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertTrue

/** A connector that records what it was asked and answers with a fixed connection. */
class FakeConnector(var fail: String? = null) : ControlConnector {
    val connects = mutableListOf<AppSettings>()
    var disconnects = 0

    override suspend fun connect(settings: AppSettings, log: (String) -> Unit): Connection {
        connects += settings
        log("starting ${settings.mode}")
        fail?.let { error(it) }
        return Connection("http://127.0.0.1:${settings.port}", "tok", settings.mode == ControlMode.Local, settings.dataDir)
    }

    override fun disconnect() {
        disconnects++
    }
}

@OptIn(ExperimentalCoroutinesApi::class)
class AppControllerTest {
    @Test
    fun connectsAndBuildsTheStudio() = runTest {
        val connector = FakeConnector()
        val api = FakeStudioApi()
        val c = AppController(MemorySettingsStore(), connector, { api }, backgroundScope) { Samples.NOW }
        c.start()
        runCurrent()
        val ready = assertIs<ConnectionState.Ready>(c.state.value)
        assertEquals("http://127.0.0.1:7700", ready.connection.url)
        assertEquals(Samples.status, ready.studio.status.value)
        c.shutdown()
    }

    @Test
    fun failuresKeepTheLog() = runTest {
        val c = AppController(MemorySettingsStore(), FakeConnector(fail = "no binary"), { FakeStudioApi() }, backgroundScope) { 0 }
        c.start()
        runCurrent()
        val failed = assertIs<ConnectionState.Failed>(c.state.value)
        assertEquals("no binary", failed.message)
        assertEquals(listOf("starting Local"), failed.log)
    }

    @Test
    fun refusesAnotherApiMajor() = runTest {
        val api = FakeStudioApi(status = Samples.status.copy(apiVersion = "3.0"))
        val c = AppController(MemorySettingsStore(), FakeConnector(), { api }, backgroundScope) { 0 }
        c.start()
        runCurrent()
        assertTrue(assertIs<ConnectionState.Failed>(c.state.value).message.contains("API 3.0"))
    }

    @Test
    fun onlyControlSettingsReconnect() = runTest {
        val store = MemorySettingsStore()
        val connector = FakeConnector()
        val c = AppController(store, connector, { FakeStudioApi() }, backgroundScope) { 0 }
        c.start()
        runCurrent()
        c.updateSettings { it.copy(expert = true, language = "en") }
        runCurrent()
        assertEquals(1, connector.connects.size)
        assertEquals(AppSettings(expert = true, language = "en"), store.load(), "saved")

        c.updateSettings { it.copy(mode = ControlMode.Remote, remoteUrl = "http://lab:7700") }
        runCurrent()
        assertEquals(2, connector.connects.size)
        assertEquals(ControlMode.Remote, connector.connects.last().mode)
        assertTrue(connector.disconnects >= 1, "the old control was stopped")
        assertIs<ConnectionState.Ready>(c.state.value)
        c.shutdown()
    }
}
