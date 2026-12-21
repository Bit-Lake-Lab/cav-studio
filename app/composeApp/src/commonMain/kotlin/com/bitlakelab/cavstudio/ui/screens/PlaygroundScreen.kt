package com.bitlakelab.cavstudio.ui.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Science
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.domain.Fmt
import com.bitlakelab.cavstudio.model.Checkpoint
import com.bitlakelab.cavstudio.model.InferOp
import com.bitlakelab.cavstudio.model.InferRequest
import com.bitlakelab.cavstudio.model.InferResponse
import com.bitlakelab.cavstudio.model.Run
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.resources.*
import com.bitlakelab.cavstudio.ui.LocalNotifier
import com.bitlakelab.cavstudio.ui.ScreenHeader
import com.bitlakelab.cavstudio.ui.UiState
import com.bitlakelab.cavstudio.ui.charts.ScatterChart
import com.bitlakelab.cavstudio.ui.charts.ScatterPoint
import com.bitlakelab.cavstudio.ui.charts.ScoreBars
import com.bitlakelab.cavstudio.ui.components.Caption
import com.bitlakelab.cavstudio.ui.components.EmptyState
import com.bitlakelab.cavstudio.ui.components.Field
import com.bitlakelab.cavstudio.ui.components.LabeledSwitch
import com.bitlakelab.cavstudio.ui.components.InfoNote
import com.bitlakelab.cavstudio.ui.components.Mono
import com.bitlakelab.cavstudio.ui.components.NumberField
import com.bitlakelab.cavstudio.ui.components.Panel
import com.bitlakelab.cavstudio.ui.components.PrimaryButton
import com.bitlakelab.cavstudio.ui.components.ProgressBar
import com.bitlakelab.cavstudio.ui.components.SecondaryButton
import com.bitlakelab.cavstudio.ui.components.SectionHeader
import com.bitlakelab.cavstudio.ui.components.Select
import com.bitlakelab.cavstudio.ui.components.parseInt
import com.bitlakelab.cavstudio.ui.label
import com.bitlakelab.cavstudio.ui.theme.Brand
import org.jetbrains.compose.resources.stringResource

/** The checkpoint picker's choice: null = the champion, else the latest (the control decides). */
private data class RoundChoice(val round: Int?)

@Composable
fun PlaygroundScreen(studio: Studio, ui: UiState) {
    val runs by studio.runs.runs.collectAsState()
    val notifier = LocalNotifier.current
    val trained = runs.filter { it.round > 0 || it.champion != null }
    val initial = ui.playgroundRun
    var runId by remember { mutableStateOf(initial?.first ?: trained.firstOrNull()?.id) }
    var round by remember { mutableStateOf(RoundChoice(initial?.second)) }
    var checkpoints by remember { mutableStateOf<List<Checkpoint>>(emptyList()) }
    val run = runs.firstOrNull { it.id == runId } ?: trained.firstOrNull()

    LaunchedEffect(run?.id) {
        val id = run?.id ?: return@LaunchedEffect
        checkpoints = runCatching { studio.api.checkpoints(id) }.getOrDefault(emptyList()).sortedByDescending { it.round }
    }
    LaunchedEffect(Unit) { ui.playgroundRun = null }

    suspend fun infer(op: InferOp): InferResponse? = run?.let { r ->
        try {
            studio.runs.infer(r.id, InferRequest(round.round, op))
        } catch (e: Exception) {
            notifier.error(e)
            null
        }
    }

    Column(Modifier.fillMaxSize()) {
        ScreenHeader(stringResource(Res.string.nav_playground), stringResource(Res.string.play_subtitle))
        if (run == null) {
            Panel(Modifier.padding(horizontal = 28.dp).fillMaxWidth()) {
                EmptyState(Icons.Outlined.Science, stringResource(Res.string.play_empty), stringResource(Res.string.play_empty_body), Modifier.fillMaxWidth())
            }
            return@Column
        }
        Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(start = 28.dp, end = 28.dp, bottom = 28.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
            Panel(Modifier.fillMaxWidth()) {
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
                    Select(stringResource(Res.string.play_run), trained.ifEmpty { listOf(run) }, run, { runId = it.id; round = RoundChoice(null) }, { it.name + " · " + it.architecture.task.label() }, Modifier.weight(1.4f), tag = "play-run")
                    val options = listOf(RoundChoice(null)) + checkpoints.map { RoundChoice(it.round) }
                    Select(stringResource(Res.string.play_checkpoint), options, round, { round = it }, { c ->
                        c.round?.let { r ->
                            Fmt.round(r) + (if (r == 0) " · " + stringResource(Res.string.checkpoint_initial) else "") +
                                (if (run.champion == r) " · " + stringResource(Res.string.metric_champion) else "") +
                                (checkpoints.firstOrNull { it.round == r }?.eval?.holdoutLoss?.let { " · " + Fmt.fixed(it, 4) } ?: "")
                        } ?: stringResource(Res.string.play_default_checkpoint)
                    }, Modifier.weight(1f), tag = "play-checkpoint")
                }
            }
            if (run.architecture.task == Task.Classifier) {
                ClassifyPanel(::infer)
            } else {
                Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
                    NeighborsPanel(run, Modifier.weight(1f), ::infer)
                    SimilarityPanel(Modifier.weight(1f), ::infer)
                }
                ProjectionPanel(run, round.round, ::infer)
            }
        }
    }
}

@Composable
private fun NeighborsPanel(run: Run, modifier: Modifier, infer: suspend (InferOp) -> InferResponse?) {
    val notifier = LocalNotifier.current
    var query by remember(run.id) { mutableStateOf("") }
    var k by remember { mutableStateOf(8) }
    var result by remember(run.id) { mutableStateOf<InferResponse.Neighbors?>(null) }
    Panel(modifier.testTag("neighbors")) {
        SectionHeader(stringResource(Res.string.play_neighbors), subtitle = stringResource(if (run.architecture.task == Task.EmbeddingSgns) Res.string.play_neighbors_words else Res.string.play_neighbors_texts))
        Spacer(Modifier.height(10.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            Field(query, { query = it }, stringResource(Res.string.play_query), Modifier.weight(1f).testTag("neighbors-query"), placeholder = "cat")
            NumberField(k, { k = it }, "k", parseInt(1, 100), Modifier.width(80.dp))
            PrimaryButton(stringResource(Res.string.play_search), { notifier.launch { result = infer(InferOp.Neighbors(query.trim(), k)) as? InferResponse.Neighbors } }, Modifier.testTag("neighbors-go"), enabled = query.isNotBlank())
        }
        Spacer(Modifier.height(12.dp))
        result?.let { r ->
            Caption(stringResource(Res.string.play_at_round, r.round.toString()))
            Spacer(Modifier.height(6.dp))
            ScoreBars(r.items.map { it.item to it.score }, tag = "neighbors-result", color = { Brand.Cyan })
        }
    }
}

@Composable
private fun SimilarityPanel(modifier: Modifier, infer: suspend (InferOp) -> InferResponse?) {
    val notifier = LocalNotifier.current
    var a by remember { mutableStateOf("") }
    var b by remember { mutableStateOf("") }
    var result by remember { mutableStateOf<InferResponse.Similarity?>(null) }
    Panel(modifier.testTag("similarity")) {
        SectionHeader(stringResource(Res.string.play_similarity), subtitle = stringResource(Res.string.play_similarity_note))
        Spacer(Modifier.height(10.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            Field(a, { a = it }, "A", Modifier.weight(1f).testTag("sim-a"), placeholder = "cat")
            Field(b, { b = it }, "B", Modifier.weight(1f).testTag("sim-b"), placeholder = "dog")
            PrimaryButton(stringResource(Res.string.play_compare), { notifier.launch { result = infer(InferOp.Similarity(a.trim(), b.trim())) as? InferResponse.Similarity } }, Modifier.testTag("sim-go"), enabled = a.isNotBlank() && b.isNotBlank())
        }
        Spacer(Modifier.height(14.dp))
        result?.let { r ->
            Row(verticalAlignment = Alignment.CenterVertically) {
                Mono(Fmt.fixed(r.score, 3), color = Brand.Text, size = 30f, modifier = Modifier.testTag("sim-score"))
                Spacer(Modifier.width(14.dp))
                Column(Modifier.weight(1f)) {
                    ProgressBar((r.score + 1) / 2, Modifier.fillMaxWidth(), height = 8.dp)
                    Spacer(Modifier.height(4.dp))
                    Text(
                        stringResource(
                            when {
                                r.score >= 0.6 -> Res.string.play_sim_high
                                r.score >= 0.3 -> Res.string.play_sim_mid
                                else -> Res.string.play_sim_low
                            },
                        ) + " · " + stringResource(Res.string.play_at_round, r.round.toString()),
                        style = MaterialTheme.typography.bodySmall, color = Brand.TextDim,
                    )
                }
            }
        }
    }
}

@Composable
private fun ProjectionPanel(run: Run, round: Int?, infer: suspend (InferOp) -> InferResponse?) {
    val notifier = LocalNotifier.current
    var limit by remember { mutableStateOf(150) }
    var onlyGrouped by remember { mutableStateOf(true) }
    var result by remember(run.id, round) { mutableStateOf<InferResponse.Project?>(null) }
    // Frequent words without a group (articles, verbs) dominate the PCA and squeeze the groups into
    // a dot; projecting only the grouped words spreads them out.
    suspend fun project(): InferResponse.Project? {
        val all = infer(InferOp.Project(null, limit)) as? InferResponse.Project ?: return null
        val grouped = all.points.filter { it.category != null }.map { it.item }
        if (!onlyGrouped || grouped.size < 3 || grouped.size == all.points.size) return all
        return infer(InferOp.Project(grouped, limit)) as? InferResponse.Project ?: all
    }
    LaunchedEffect(run.id, round, onlyGrouped) { result = project() }
    val groups = result?.points?.mapNotNull { it.category }?.distinct()?.sorted().orEmpty()
    Panel(Modifier.fillMaxWidth().testTag("projection")) {
        SectionHeader(stringResource(Res.string.play_projection), subtitle = stringResource(Res.string.play_projection_note)) {
            LabeledSwitch(stringResource(Res.string.play_only_grouped), onlyGrouped, { onlyGrouped = it }, Modifier.width(250.dp), tag = "project-grouped")
            Spacer(Modifier.width(12.dp))
            NumberField(limit, { limit = it }, stringResource(Res.string.play_limit), parseInt(2, 2000), Modifier.width(120.dp))
            SecondaryButton(stringResource(Res.string.play_project), { notifier.launch { result = project() } }, Modifier.testTag("project-go"))
        }
        Spacer(Modifier.height(10.dp))
        ScatterChart(
            result?.points.orEmpty().map { ScatterPoint(it.x, it.y, it.item, it.category) },
            colorOf = { g -> g?.let { Brand.seriesColor(groups.indexOf(it)) } ?: Brand.TextFaint },
            modifier = Modifier.fillMaxWidth().height(440.dp),
            emptyText = stringResource(Res.string.chart_waiting),
            tag = "projection-chart",
        )
        if (result != null && groups.isEmpty()) {
            Spacer(Modifier.height(8.dp))
            InfoNote(stringResource(Res.string.play_no_categories))
        }
    }
}

@Composable
private fun ClassifyPanel(infer: suspend (InferOp) -> InferResponse?) {
    val notifier = LocalNotifier.current
    var text by remember { mutableStateOf("") }
    var result by remember { mutableStateOf<InferResponse.Classify?>(null) }
    Panel(Modifier.fillMaxWidth().testTag("classify")) {
        SectionHeader(stringResource(Res.string.play_classify), subtitle = stringResource(Res.string.play_classify_note))
        Spacer(Modifier.height(10.dp))
        Field(text, { text = it }, stringResource(Res.string.play_text), Modifier.fillMaxWidth().height(110.dp).testTag("classify-text"), singleLine = false, minLines = 3)
        Spacer(Modifier.height(8.dp))
        PrimaryButton(stringResource(Res.string.play_classify_go), { notifier.launch { result = infer(InferOp.Classify(text.trim())) as? InferResponse.Classify } }, Modifier.testTag("classify-go"), enabled = text.isNotBlank())
        Spacer(Modifier.height(12.dp))
        result?.let { r ->
            Caption(stringResource(Res.string.play_at_round, r.round.toString()))
            Spacer(Modifier.height(6.dp))
            ScoreBars(r.labels.sortedByDescending { it.score }.map { it.item to it.score }, tag = "classify-result")
        }
    }
}
