package com.bitlakelab.cavstudio.ui

import androidx.compose.material3.SnackbarHostState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.staticCompositionLocalOf
import com.bitlakelab.cavstudio.api.ApiException
import com.bitlakelab.cavstudio.model.ParentRef
import com.bitlakelab.cavstudio.model.RunId
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.launch

sealed interface Screen {
    data object Panel : Screen
    data object Instances : Screen
    data object Data : Screen
    data object Architectures : Screen
    data object Runs : Screen
    data class RunDetail(val id: RunId) : Screen
    data object Playground : Screen
    data object Settings : Screen
}

/** What the run wizard opens with: empty for a new run, a parent checkpoint for a branch. */
data class WizardSeed(val parent: ParentRef? = null)

/** Navigation and the hand-offs between screens. */
class UiState(initial: Screen = Screen.Panel) {
    var screen by mutableStateOf(initial)
        private set
    private val back = ArrayDeque<Screen>()

    /** The run wizard, when open. */
    var wizard by mutableStateOf<WizardSeed?>(null)

    /** The run (and round) the playground should open on. */
    var playgroundRun by mutableStateOf<Pair<RunId, Int?>?>(null)

    /** The "add an instance" dialog, when open. */
    var enrollDialog by mutableStateOf(false)

    val canGoBack get() = back.isNotEmpty()

    fun go(target: Screen) {
        if (target == screen) return
        back.addLast(screen)
        if (back.size > 30) back.removeFirst()
        screen = target
    }

    /** Switches section from the sidebar: no back history across sections. */
    fun section(target: Screen) {
        back.clear()
        screen = target
    }

    fun goBack() {
        back.removeLastOrNull()?.let { screen = it }
    }

    fun openWizard(seed: WizardSeed = WizardSeed()) {
        if (screen !is Screen.Runs) go(Screen.Runs)
        wizard = seed
    }

    fun openPlayground(run: RunId, round: Int?) {
        playgroundRun = run to round
        go(Screen.Playground)
    }
}

/** Shows what happened to an action: errors from the control, short confirmations. */
class Notifier(val snackbar: SnackbarHostState, private val scope: CoroutineScope) {
    fun info(message: String) {
        scope.launch {
            snackbar.currentSnackbarData?.dismiss()
            snackbar.showSnackbar(message)
        }
    }

    fun error(e: Throwable) = info(describe(e))

    /** Runs [block], reporting a failure instead of throwing. */
    fun launch(block: suspend CoroutineScope.() -> Unit) {
        scope.launch {
            try {
                block()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                error(e)
            }
        }
    }

    companion object {
        fun describe(e: Throwable): String = when (e) {
            is ApiException -> "${e.message} (${e.code})"
            else -> e.message ?: e::class.simpleName ?: "error"
        }
    }
}

val LocalNotifier = staticCompositionLocalOf<Notifier> { error("no Notifier") }

/** Guided (false) hides advanced fields; Expert (true) shows them all. */
val LocalExpert = compositionLocalOf { false }

/** Whether the control runs on this computer (it can then read local paths). */
val LocalControlIsLocal = compositionLocalOf { true }

/** The current time, ticking once a second in the app (fixed in tests). */
val LocalNow = compositionLocalOf { 0L }

@Composable
fun rememberScope(): CoroutineScope = rememberCoroutineScope()
