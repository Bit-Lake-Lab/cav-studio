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
import com.bitlakelab.cavstudio.ui.components.FieldSlot
import com.bitlakelab.cavstudio.ui.components.FormRow
import com.bitlakelab.cavstudio.ui.components.ListFilter
import com.bitlakelab.cavstudio.ui.components.PickerDialog
import com.bitlakelab.cavstudio.ui.components.PickerField
import com.bitlakelab.cavstudio.ui.components.PickerRow
import com.bitlakelab.cavstudio.ui.components.StateChip
import com.bitlakelab.cavstudio.ui.components.parseDouble
import com.bitlakelab.cavstudio.ui.components.parseLong
import com.bitlakelab.cavstudio.ui.color
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.model.RunState
import androidx.compose.foundation.background
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.withStyle
import com.bitlakelab.cavstudio.ui.components.parseInt
import com.bitlakelab.cavstudio.ui.label
import com.bitlakelab.cavstudio.ui.theme.Brand
import org.jetbrains.compose.resources.stringResource

/** The checkpoint picker's choice: null = the champion, else the latest (the control decides). */
private data class RoundChoice(val round: Int?)

@Composable
fun PlaygroundScreen(studio: Studio, ui: UiState) {
    val known by studio.runs.known.rows.collectAsState()
    val notifier = LocalNotifier.current
    val initial = remember { ui.playgroundRun }
    var runId by remember { mutableStateOf(initial?.first) }
    var round by remember { mutableStateOf(RoundChoice(initial?.second)) }
    var looked by remember { mutableStateOf(initial != null) }
    var pickingRun by remember { mutableStateOf(false) }
    var pickingCheckpoint by remember { mutableStateOf(false) }
    // the checkpoint chosen, for its label (the list itself is read a page at a time in the picker)
    var chosen by remember { mutableStateOf<Checkpoint?>(null) }

    LaunchedEffect(Unit) {
        ui.playgroundRun = null
        if (runId == null) {
            // the most recently updated run that has learnt something
            val recent = runCatching { studio.api.runs(ListQuery(sort = "-updated", limit = 20)).items }.getOrDefault(emptyList())
            studio.runs.seen(recent)
            runId = (recent.firstOrNull { it.round > 0 || it.champion != null } ?: recent.firstOrNull())?.id
        }
        looked = true
    }
    LaunchedEffect(runId) { runId?.let { if (studio.runs.known[it] == null) studio.runs.known.reload(it) } }
    LaunchedEffect(runId, round.round) {
        val id = runId
        val r = round.round
        chosen = if (id == null || r == null) null else chosen?.takeIf { it.round == r } ?: runCatching {
            studio.api.checkpoints(id, ListQuery(sort = "-round", limit = 500)).items.firstOrNull { it.round == r }
        }.getOrNull()
    }
    val run = runId?.let { known[it] }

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
            if (looked && runId == null) {
                Panel(Modifier.padding(horizontal = 28.dp).fillMaxWidth()) {
                    EmptyState(Icons.Outlined.Science, stringResource(Res.string.play_empty), stringResource(Res.string.play_empty_body), Modifier.fillMaxWidth())
                }
            }
            return@Column
        }
        Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(start = 28.dp, end = 28.dp, bottom = 28.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
            Panel(Modifier.fillMaxWidth()) {
                FormRow {
                    PickerField(
                        stringResource(Res.string.play_run), run.name + " · " + run.architecture.task.label(), { pickingRun = true },
                        Modifier.weight(1.4f), tag = "play-run",
                    )
                    val default = stringResource(Res.string.play_default_checkpoint)
                    PickerField(
                        stringResource(Res.string.play_checkpoint),
                        round.round?.let { r -> checkpointLabel(run, r, chosen) } ?: default,
                        { pickingCheckpoint = true }, Modifier.weight(1f), tag = "play-checkpoint",
                    )
                }
            }
            when (run.architecture.task) {
                Task.Classifier -> ClassifyPanel(::infer)
                Task.CausalLm -> {
                    GeneratePanel(::infer)
                    PerplexityPanel(::infer)
                }
                Task.EmbeddingSgns, Task.EmbeddingContrastive -> {
                    Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
                        NeighborsPanel(run, Modifier.weight(1f), ::infer)
                        SimilarityPanel(Modifier.weight(1f), ::infer)
                    }
                    ProjectionPanel(run, round.round, ::infer)
                }
                else -> Panel(Modifier.fillMaxWidth()) { InfoNote(stringResource(Res.string.play_design_only)) }
            }
        }
    }

    if (pickingRun) {
        RunPickerDialog(studio, onDismiss = { pickingRun = false }) { picked ->
            runId = picked.id
            round = RoundChoice(null)
            chosen = null
        }
    }
    if (pickingCheckpoint) {
        CheckpointPickerDialog(studio, run ?: return, onDismiss = { pickingCheckpoint = false }, onDefault = { round = RoundChoice(null); chosen = null }) { c ->
            chosen = c
            round = RoundChoice(c.round)
        }
    }
}

@Composable
private fun checkpointLabel(run: Run, round: Int, c: Checkpoint?): String =
    Fmt.round(round) + (if (round == 0) " · " + stringResource(Res.string.checkpoint_initial) else "") +
        (if (run.champion == round) " · " + stringResource(Res.string.metric_champion) else "") +
        (c?.eval?.let { e -> e.perplexity?.let { " · ppl " + Fmt.num(it) } ?: (" · " + Fmt.fixed(e.holdoutLoss, 4)) } ?: "")

/** Every run, searched, filtered by task and state: the one to try. */
@Composable
fun RunPickerDialog(studio: Studio, onDismiss: () -> Unit, onPick: (Run) -> Unit) {
    PickerDialog<Run>(
        title = stringResource(Res.string.picker_run),
        key = { it.id },
        load = { q -> studio.api.runs(q).also { studio.runs.seen(it.items) } },
        onDismiss = onDismiss,
        onPick = { it.firstOrNull()?.let(onPick) },
        row = { r, _ ->
            PickerRow(
                r.name,
                r.architecture.task.label() + " · " + stringResource(Res.string.run_round_of, r.round.toString(), r.recipe.rounds.toString()) +
                    (r.best?.let { " · " + Fmt.bestEval(it, r.recipe.selection) } ?: ""),
                trailing = { StateChip(r.state.label(), r.state.color) },
            )
        },
        tag = "run-picker",
        filters = listOf(
            ListFilter("task", "", Task.trainableTasks.map { it.wire to it.label() }),
            ListFilter("state", "", RunState.entries.map { it.name.lowercase() to it.label() }),
        ),
        sorts = listOf("-updated" to stringResource(Res.string.sort_updated), "-created" to stringResource(Res.string.sort_newest), "name" to stringResource(Res.string.sort_name)),
        initial = ListQuery(sort = "-updated"),
        searchPlaceholder = stringResource(Res.string.runs_search),
    )
}

/** The checkpoints of [run], newest first or best first; "champion" stays a choice of its own. */
@Composable
fun CheckpointPickerDialog(studio: Studio, run: Run, onDismiss: () -> Unit, onDefault: () -> Unit, onPick: (Checkpoint) -> Unit) {
    val lm = run.architecture.task == Task.CausalLm
    val initialLabel = stringResource(Res.string.checkpoint_initial)
    PickerDialog<Checkpoint>(
        title = stringResource(Res.string.picker_checkpoint, run.name),
        key = { it.round.toString() },
        load = { q -> studio.api.checkpoints(run.id, q) },
        onDismiss = onDismiss,
        onPick = { it.firstOrNull()?.let(onPick) },
        row = { c, _ ->
            PickerRow(
                Fmt.round(c.round) + (if (run.champion == c.round) " · " + stringResource(Res.string.metric_champion) else ""),
                c.eval?.let { e ->
                    "held-out " + Fmt.fixed(e.holdoutLoss, 4) +
                        (if (lm) e.perplexity?.let { " · ppl " + Fmt.num(it) } else (e.accuracy ?: e.neighborAccuracy)?.let { " · " + Fmt.pct(it, 1) }).orEmpty()
                } ?: if (c.round == 0) initialLabel else Fmt.bytes(c.bytes),
            )
        },
        tag = "checkpoint-picker",
        sorts = listOf("-round" to stringResource(Res.string.sort_newest), "round" to stringResource(Res.string.sort_oldest), "-score" to stringResource(Res.string.sort_score)),
        initial = ListQuery(sort = "-round"),
        searchPlaceholder = stringResource(Res.string.picker_checkpoint_search),
        extra = {
            SecondaryButton(stringResource(Res.string.play_default_checkpoint), { onDefault(); onDismiss() }, Modifier.testTag("checkpoint-picker-default"))
        },
    )
}

/** Text from a prompt: temperature, top-k, how many tokens, and the speed it ran at. */
@Composable
private fun GeneratePanel(infer: suspend (InferOp) -> InferResponse?) {
    val notifier = LocalNotifier.current
    var prompt by remember { mutableStateOf("") }
    var temperature by remember { mutableStateOf(0.8) }
    var topK by remember { mutableStateOf(40) }
    var maxTokens by remember { mutableStateOf(64) }
    var seed by remember { mutableStateOf(0L) }
    var busy by remember { mutableStateOf(false) }
    var result by remember { mutableStateOf<Pair<String, InferResponse.Generate>?>(null) }
    Panel(Modifier.fillMaxWidth().testTag("generate")) {
        SectionHeader(stringResource(Res.string.play_generate), subtitle = stringResource(Res.string.play_generate_note))
        Spacer(Modifier.height(10.dp))
        Field(prompt, { prompt = it }, stringResource(Res.string.play_prompt), Modifier.fillMaxWidth().height(110.dp).testTag("generate-prompt"), singleLine = false, minLines = 3, placeholder = stringResource(Res.string.play_prompt_placeholder))
        Spacer(Modifier.height(10.dp))
        FormRow(Modifier.testTag("generate-row")) {
            NumberField(temperature, { temperature = it }, stringResource(Res.string.play_temperature), parseDouble(0.0, 5.0), Modifier.weight(1f).testTag("generate-temperature"))
            NumberField(topK, { topK = it }, stringResource(Res.string.play_top_k), parseInt(0, 1000), Modifier.weight(1f).testTag("generate-top-k"))
            NumberField(maxTokens, { maxTokens = it }, stringResource(Res.string.play_max_tokens), parseInt(1, 4096), Modifier.weight(1f).testTag("generate-max-tokens"))
            NumberField(seed, { seed = it }, stringResource(Res.string.play_seed), parseLong(0, Long.MAX_VALUE), Modifier.weight(1f).testTag("generate-seed"))
            FieldSlot(Modifier.weight(1f)) {
                PrimaryButton(
                    stringResource(Res.string.play_generate_go),
                    {
                        busy = true
                        notifier.launch {
                            try {
                                val text = prompt
                                (infer(InferOp.Generate(text, maxTokens, temperature, topK, seed)) as? InferResponse.Generate)?.let { result = text to it }
                            } finally {
                                busy = false
                            }
                        }
                    },
                    Modifier.fillMaxWidth().testTag("generate-go"), enabled = !busy,
                )
            }
        }
        result?.let { (asked, r) ->
            Spacer(Modifier.height(12.dp))
            Column(
                Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(Brand.BgBottom).padding(14.dp).testTag("generate-output"),
            ) {
                Text(
                    buildAnnotatedString {
                        withStyle(SpanStyle(color = Brand.TextDim)) { append(asked) }
                        withStyle(SpanStyle(color = Brand.Text)) { append(r.text) }
                    },
                    Modifier.testTag("generate-text"),
                    style = MaterialTheme.typography.bodyMedium,
                )
            }
            Spacer(Modifier.height(6.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                Caption(stringResource(Res.string.play_at_round, r.round.toString()))
                Mono(stringResource(Res.string.play_generate_stats, r.tokens.toString(), Fmt.num(r.tokensPerSec)), Modifier.testTag("generate-stats"), color = Brand.Cyan, size = 11.5f)
            }
        }
    }
}

/** How surprised the model is by a text: exp of the mean loss per token. */
@Composable
private fun PerplexityPanel(infer: suspend (InferOp) -> InferResponse?) {
    val notifier = LocalNotifier.current
    var text by remember { mutableStateOf("") }
    var result by remember { mutableStateOf<InferResponse.Perplexity?>(null) }
    Panel(Modifier.fillMaxWidth().testTag("perplexity")) {
        SectionHeader(stringResource(Res.string.play_perplexity), subtitle = stringResource(Res.string.play_perplexity_note))
        Spacer(Modifier.height(10.dp))
        Field(text, { text = it }, stringResource(Res.string.play_text), Modifier.fillMaxWidth().height(110.dp).testTag("perplexity-text"), singleLine = false, minLines = 3)
        Spacer(Modifier.height(10.dp))
        Row(verticalAlignment = Alignment.CenterVertically) {
            PrimaryButton(stringResource(Res.string.play_perplexity_go), { notifier.launch { result = infer(InferOp.Perplexity(text)) as? InferResponse.Perplexity } }, Modifier.testTag("perplexity-go"), enabled = text.isNotBlank())
            Spacer(Modifier.width(16.dp))
            result?.let { r ->
                Text("ppl " + Fmt.num(r.value), Modifier.testTag("perplexity-value"), style = MaterialTheme.typography.titleLarge, color = Brand.Good)
                Spacer(Modifier.width(10.dp))
                Caption(stringResource(Res.string.play_perplexity_tokens, r.tokens.toString()) + " · " + stringResource(Res.string.play_at_round, r.round.toString()))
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
