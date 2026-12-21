package com.bitlakelab.cavstudio.app

import com.bitlakelab.cavstudio.model.DEFAULT_PORT
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

@Serializable
enum class ControlMode {
    /** The app starts its own control on this computer. */
    @SerialName("local") Local,

    /** The app talks to a control somewhere else (a lab server, a company one). */
    @SerialName("remote") Remote,
}

@Serializable
data class AppSettings(
    val mode: ControlMode = ControlMode.Local,
    /** The local control's data folder; null = the OS data folder + `CavStudio/control`. */
    val dataDir: String? = null,
    val port: Int = DEFAULT_PORT,
    val remoteUrl: String = "",
    val remoteToken: String = "",
    /** Expert shows every field; Guided hides the advanced ones. */
    val expert: Boolean = false,
    /** `es` or `en`. */
    val language: String = "es",
) {
    /** True when moving from [other] to this needs a new connection. */
    fun controlDiffers(other: AppSettings) =
        mode != other.mode || (mode == ControlMode.Local && (dataDir != other.dataDir || port != other.port)) ||
            (mode == ControlMode.Remote && (remoteUrl != other.remoteUrl || remoteToken != other.remoteToken))
}

interface SettingsStore {
    fun load(): AppSettings
    fun save(settings: AppSettings)
}

class MemorySettingsStore(private var settings: AppSettings = AppSettings()) : SettingsStore {
    override fun load() = settings
    override fun save(settings: AppSettings) {
        this.settings = settings
    }
}
