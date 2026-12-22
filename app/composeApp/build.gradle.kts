import org.jetbrains.compose.desktop.application.dsl.TargetFormat
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.kotlin.multiplatform)
    alias(libs.plugins.kotlin.serialization)
    alias(libs.plugins.compose.multiplatform)
    alias(libs.plugins.compose.compiler)
}

val appVersion = "0.1.0"

kotlin {
    // Desktop only for now; UI and logic live in commonMain so other targets can follow.
    jvm("desktop") {
        compilerOptions { jvmTarget.set(JvmTarget.JVM_21) }
    }

    compilerOptions {
        freeCompilerArgs.add("-Xexpect-actual-classes")
        optIn.add("kotlinx.serialization.ExperimentalSerializationApi")
        optIn.add("androidx.compose.material3.ExperimentalMaterial3Api")
    }

    sourceSets {
        val desktopMain by getting
        val desktopTest by getting
        commonMain.dependencies {
            implementation(libs.compose.runtime)
            implementation(libs.compose.foundation)
            implementation(libs.compose.ui)
            implementation(libs.compose.material3)
            implementation(libs.compose.material.icons.extended)
            implementation(libs.compose.components.resources)
            implementation(libs.androidx.lifecycle.runtimeCompose)
            implementation(libs.kotlinx.coroutines.core)
            implementation(libs.kotlinx.serialization.json)
            implementation(libs.ktor.client.core)
        }
        desktopMain.dependencies {
            implementation(compose.desktop.currentOs)
            implementation(libs.kotlinx.coroutines.swing)
            implementation(libs.ktor.client.okhttp)
        }
        commonTest.dependencies {
            implementation(libs.kotlin.test)
            implementation(libs.kotlinx.coroutines.test)
            implementation(libs.ktor.client.mock)
        }
        desktopTest.dependencies {
            implementation(compose.desktop.uiTestJUnit4)
            implementation(compose.desktop.currentOs)
        }
    }
}

compose.resources {
    packageOfResClass = "com.bitlakelab.cavstudio.resources"
    publicResClass = true
    generateResClass = always
}

// The control plane binary shipped inside the app (see ControlLauncher): the release build of
// ../rust when it exists, under the folder of this OS and architecture.
val controlResources = tasks.register<Sync>("prepareControlBinary") {
    val os = System.getProperty("os.name").lowercase()
    val arch = if (System.getProperty("os.arch").lowercase() in setOf("aarch64", "arm64")) "arm64" else "x64"
    val composeOs = when {
        os.startsWith("mac") -> "macos"
        os.startsWith("windows") -> "windows"
        else -> "linux"
    }
    from(rootDir.resolve("../rust/target/release")) {
        include("cav-studio-control", "cav-studio-control.exe")
        into("$composeOs-$arch")
    }
    into(layout.buildDirectory.dir("controlResources"))
}

// Tests and `run` never touch the user's real folders: everything goes under one home folder,
// a temporary one for tests and `-Pcavstudio.home=<dir>` (or the user's own) for `run`.
val cavstudioHome = providers.gradleProperty("cavstudio.home")

tasks.withType<Test>().configureEach {
    val home = layout.buildDirectory.dir("tmp/test-home")
    val screens = layout.buildDirectory.dir("screens")
    systemProperty("cavstudio.home", home.get().asFile.absolutePath)
    systemProperty("cavstudio.screens.dir", screens.get().asFile.absolutePath)
    providers.gradleProperty("cavstudio.screens.copy").orNull?.let { systemProperty("cavstudio.screens.copy", it) }
    // -Pcavstudio.live=<dir with cav-studio-control and cav-studio-agent> runs LiveControlTest against them
    providers.gradleProperty("cavstudio.live").orNull?.let { systemProperty("cavstudio.live", file(it).absolutePath) }
    // -Pcavstudio.live.docker=<agent image> adds an agent in a container to LiveBrowseTest
    providers.gradleProperty("cavstudio.live.docker").orNull?.let { systemProperty("cavstudio.live.docker", it) }
    // -Pcavstudio.live.rounds=<n>: the rounds of LiveLmTest's run
    providers.gradleProperty("cavstudio.live.rounds").orNull?.let { systemProperty("cavstudio.live.rounds", it) }
    doFirst { home.get().asFile.mkdirs() }
    maxHeapSize = "2g"
}

compose.desktop {
    application {
        mainClass = "com.bitlakelab.cavstudio.MainKt"
        cavstudioHome.orNull?.let { jvmArgs += "-Dcavstudio.home=$it" }
        nativeDistributions {
            targetFormats(TargetFormat.Dmg, TargetFormat.Msi, TargetFormat.Deb)
            modules("java.naming", "java.net.http", "jdk.unsupported", "jdk.crypto.ec")
            appResourcesRootDir.set(layout.dir(controlResources.map { it.destinationDir }))
            packageName = "CavStudio"
            packageVersion = appVersion
            vendor = "BitLake Lab"
            macOS {
                bundleID = "com.bitlakelab.cavstudio"
                // jpackage refuses a macOS version starting with 0: 0.x.y is packaged as 1.x.y.
                packageVersion = appVersion.split('.').let { v ->
                    if (v[0] == "0") (listOf("1") + v.drop(1)).joinToString(".") else appVersion
                }
            }
        }
    }
}

// The packaging copies resources without their mode: give the control binary its executable bit back.
afterEvaluate {
    tasks.matching { it.name.matches(Regex("create(Release)?Distributable(Impl)?|prepareAppResources")) }.configureEach {
        doLast {
            outputs.files.asFileTree.matching { include("**/cav-studio-control", "**/cav-studio-control.exe") }
                .forEach { it.setExecutable(true, false) }
        }
    }
}
