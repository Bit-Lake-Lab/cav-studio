package com.bitlakelab.cavstudio.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.automirrored.outlined.CallSplit
import androidx.compose.material.icons.outlined.ModelTraining
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CheckboxDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.bitlakelab.cavstudio.app.LocalPlatform
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.domain.Fmt
import com.bitlakelab.cavstudio.domain.Insights
import com.bitlakelab.cavstudio.model.ArchitectureRef
import com.bitlakelab.cavstudio.model.ArchitectureSpec
import com.bitlakelab.cavstudio.model.Balance
import com.bitlakelab.cavstudio.model.ContrastiveParams
import com.bitlakelab.cavstudio.model.CreateRun
import com.bitlakelab.cavstudio.model.Node
import com.bitlakelab.cavstudio.model.NodeSelection
import com.bitlakelab.cavstudio.model.NodeState
import com.bitlakelab.cavstudio.model.PrettyJson
import com.bitlakelab.cavstudio.model.Recipe
import com.bitlakelab.cavstudio.model.Recipes
import com.bitlakelab.cavstudio.model.Run
import com.bitlakelab.cavstudio.model.Schedule
import com.bitlakelab.cavstudio.model.SgnsParams
import com.bitlakelab.cavstudio.model.Task
import com.bitlakelab.cavstudio.model.VersionId
import com.bitlakelab.cavstudio.resources.*
import com.bitlakelab.cavstudio.ui.LocalExpert
import com.bitlakelab.cavstudio.ui.LocalNotifier
import com.bitlakelab.cavstudio.ui.LocalNow
import com.bitlakelab.cavstudio.ui.ScreenHeader
import com.bitlakelab.cavstudio.ui.Screen
import com.bitlakelab.cavstudio.ui.UiState
import com.bitlakelab.cavstudio.ui.WizardSeed
import com.bitlakelab.cavstudio.ui.color
import com.bitlakelab.cavstudio.ui.components.Caption
import com.bitlakelab.cavstudio.ui.components.EmptyState
import com.bitlakelab.cavstudio.ui.components.Field
import com.bitlakelab.cavstudio.ui.components.InfoNote
import com.bitlakelab.cavstudio.ui.components.LabeledSwitch
import com.bitlakelab.cavstudio.ui.components.Mono
import com.bitlakelab.cavstudio.ui.components.NumberField
import com.bitlakelab.cavstudio.ui.components.Panel
import com.bitlakelab.cavstudio.ui.components.PrimaryButton
import com.bitlakelab.cavstudio.ui.components.ProgressBar
import com.bitlakelab.cavstudio.ui.components.SecondaryButton
import com.bitlakelab.cavstudio.ui.components.Segmented
import com.bitlakelab.cavstudio.ui.components.Select
import com.bitlakelab.cavstudio.ui.components.StateChip
import com.bitlakelab.cavstudio.ui.components.StudioDialog
import com.bitlakelab.cavstudio.ui.components.Tag
import com.bitlakelab.cavstudio.ui.components.parseDouble
import com.bitlakelab.cavstudio.ui.components.parseInt
import com.bitlakelab.cavstudio.ui.components.parseLong
import com.bitlakelab.cavstudio.ui.label
import com.bitlakelab.cavstudio.ui.theme.Brand
import kotlinx.coroutines.launch
import org.jetbrains.compose.resources.getString
import org.jetbrains.compose.resources.stringResource

@Composable
fun RunsScreen(studio: Studio, ui: UiState) {
    val runs by studio.runs.runs.collectAsState()
    val rounds by studio.runs.rounds.collectAsState()
    val liveStep by studio.runs.liveStep.collectAsState()
    val now = LocalNow.current
    Column(Modifier.fillMaxSize()) {
        ScreenHeader(stringResource(Res.string.nav_runs), stringResource(Res.string.runs_subtitle)) {
            PrimaryButton(stringResource(Res.string.runs_new), { ui.openWizard() }, Modifier.testTag("new-run"), icon = Icons.Outlined.Add)
        }
        if (runs.isEmpty()) {
            Panel(Modifier.padding(horizontal = 28.dp).fillMaxWidth()) {
                EmptyState(Icons.Outlined.ModelTraining, stringResource(Res.string.runs_empty), stringResource(Res.string.runs_empty_body), Modifier.fillMaxWidth()) {
                    PrimaryButton(stringResource(Res.string.runs_new), { ui.openWizard() })
                }
            }
        } else {
            Row(Modifier.fillMaxWidth().padding(horizontal = 44.dp, vertical = 4.dp)) {
                HeaderCell(stringResource(Res.string.runs_col_name), Modifier.weight(2.2f))
                HeaderCell(stringResource(Res.string.runs_col_state), Modifier.width(120.dp))
                HeaderCell(stringResource(Res.string.runs_col_progress), Modifier.weight(1.6f))
                HeaderCell(stringResource(Res.string.runs_col_model), Modifier.weight(1.4f))
                HeaderCell(stringResource(Res.string.runs_col_members), Modifier.width(80.dp))
                HeaderCell(stringResource(Res.string.runs_col_best), Modifier.width(120.dp))
            }
            LazyColumn(Modifier.fillMaxSize(), contentPadding = PaddingValues(start = 28.dp, end = 28.dp, bottom = 28.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                items(runs, key = { it.id }) { run ->
                    val p = Insights.progress(run, rounds[run.id].orEmpty(), liveStep[run.id], now)
                    Row(
                        Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).background(Brand.Surface).border(1.dp, Brand.Border, RoundedCornerShape(10.dp))
                            .clickable { ui.go(Screen.RunDetail(run.id)) }.testTag("run-row-${run.id}").padding(horizontal = 16.dp, vertical = 12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(Modifier.weight(2.2f)) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                if (run.parent != null) {
                                    androidx.compose.material3.Icon(Icons.AutoMirrored.Outlined.CallSplit, null, Modifier.size(14.dp), tint = Brand.Accent)
                                    Spacer(Modifier.width(5.dp))
                                }
                                Text(run.name, style = MaterialTheme.typography.titleSmall, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
                            }
                            run.hypothesis?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, maxLines = 1, overflow = TextOverflow.Ellipsis) }
                        }
                        Box(Modifier.width(120.dp)) { StateChip(run.state.label(), run.state.color) }
                        Column(Modifier.weight(1.6f).padding(end = 16.dp)) {
                            Text(
                                stringResource(Res.string.run_round_of, p.done.toString(), p.total.toString()) + (p.etaMs?.let { " · " + stringResource(Res.string.run_eta, Fmt.duration(it)) } ?: ""),
                                style = MaterialTheme.typography.labelMedium, color = Brand.TextDim,
                            )
                            Spacer(Modifier.height(4.dp))
                            ProgressBar(p.fraction, Modifier.fillMaxWidth(), height = 4.dp, color = if (run.state.active) null else run.state.color.copy(alpha = 0.6f))
                        }
                        Column(Modifier.weight(1.4f)) {
                            Text(run.architecture.name, style = MaterialTheme.typography.bodySmall, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
                            Mono(Fmt.shortId(run.datasetVersion) + (run.params?.let { " · " + Fmt.compact(it.toDouble()) } ?: ""), color = Brand.TextFaint, size = 11f)
                        }
                        Text(run.members.count { it.leftRound == null && it.pending != com.bitlakelab.cavstudio.model.Pending.Join }.toString(), Modifier.width(80.dp), style = MaterialTheme.typography.bodyMedium, color = Brand.Text)
                        Mono(run.best?.holdoutLoss?.let { Fmt.fixed(it, 4) } ?: "—", Modifier.width(120.dp), color = Brand.Text, size = 12.5f)
                    }
                }
            }
        }
    }
    ui.wizard?.let { seed -> RunWizard(studio, seed, onDismiss = { ui.wizard = null }) { run -> ui.wizard = null; ui.go(Screen.RunDetail(run.id)) } }
}

@Composable
private fun HeaderCell(text: String, modifier: Modifier) = Caption(text, modifier)

/** What a run trains: a template, a saved architecture, or (a branch) the parent's own spec. */
sealed interface ArchChoice {
    val spec: ArchitectureSpec
    data class FromTemplate(val template: com.bitlakelab.cavstudio.model.Template) : ArchChoice { override val spec get() = template.spec }
    data class FromSaved(val architecture: com.bitlakelab.cavstudio.model.Architecture) : ArchChoice { override val spec get() = architecture.spec }
    data class FromParent(override val spec: ArchitectureSpec) : ArchChoice

    fun ref(): ArchitectureRef = when (this) {
        is FromTemplate -> ArchitectureRef.Template(template.id)
        is FromSaved -> ArchitectureRef.Saved(architecture.id)
        is FromParent -> ArchitectureRef.Inline(spec)
    }

    fun presets(): Map<String, Recipe> = when (this) {
        is FromTemplate -> template.presets.ifEmpty { Recipes.presets(spec.task) }
        else -> Recipes.presets(spec.task)
    }
}

private enum class WizardTab { Guided, Expert }
private enum class Step { Goal, Data, Recipe, Instances, Review }

/**
 * "New run": Guided (goal → data → preset → instances → review) or Expert (every recipe field).
 * With a parent checkpoint it makes a branch: the parent's architecture, its recipe to start from.
 */
@Composable
fun RunWizard(studio: Studio, seed: WizardSeed, onDismiss: () -> Unit, onCreated: (Run) -> Unit) {
    val templates by studio.catalog.templates.collectAsState()
    val saved by studio.catalog.architectures.collectAsState()
    val datasets by studio.catalog.datasets.collectAsState()
    val nodes by studio.fleet.nodes.collectAsState()
    val notifier = LocalNotifier.current
    val parentRun = seed.parent?.let { studio.runs.run(it.runId) }
    val expertMode = LocalExpert.current

    var tab by remember { mutableStateOf(if (expertMode) WizardTab.Expert else WizardTab.Guided) }
    var step by remember { mutableStateOf(if (parentRun != null) Step.Data else Step.Goal) }
    var choice by remember {
        mutableStateOf<ArchChoice?>(parentRun?.let { ArchChoice.FromParent(it.architecture) } ?: templates.firstOrNull()?.let { ArchChoice.FromTemplate(it) })
    }
    var preset by remember { mutableStateOf(Recipes.BALANCED) }
    var recipe by remember { mutableStateOf(parentRun?.recipe ?: choice?.presets()?.get(Recipes.BALANCED) ?: Recipes.default(Task.EmbeddingSgns)) }
    var picked by remember { mutableStateOf<VersionId?>(parentRun?.datasetVersion) }
    var auto by remember { mutableStateOf(true) }
    var chosen by remember { mutableStateOf(setOf<String>()) }
    var maxNodes by remember { mutableStateOf<Int?>(null) }
    var name by remember { mutableStateOf(parentRun?.let { "${it.name} · ${Fmt.round(seed.parent.round)}" } ?: "") }
    var hypothesis by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }

    val task = choice?.spec?.task ?: Task.EmbeddingSgns
    val kind = Recipes.datasetKind(task)
    val versions = datasets.filter { it.kind == kind }.flatMap { d -> d.versions.map { d to it } }
    // the version picked if it fits the task, else the parent's, else the newest of the right kind
    val version: VersionId? = picked?.takeIf { p -> versions.any { it.second.id == p } }
        ?: versions.firstOrNull { it.second.id == parentRun?.datasetVersion }?.second?.id
        ?: versions.lastOrNull()?.second?.id
    val usable = nodes.filter { it.state == NodeState.Online || it.state == NodeState.Busy }
    val defaultName = choice?.let { c -> (if (c is ArchChoice.FromTemplate) c.template.title else c.spec.name) + " · " + preset } ?: "run"

    fun pickChoice(c: ArchChoice) {
        choice = c
        recipe = Recipes.fitTask(c.presets()[preset] ?: Recipes.default(c.spec.task), c.spec.task)
    }

    androidx.compose.runtime.LaunchedEffect(templates) {
        if (choice == null) templates.firstOrNull()?.let { pickChoice(ArchChoice.FromTemplate(it)) }
    }

    fun create() {
        val v = version ?: return
        val c = choice ?: return
        busy = true
        notifier.launch {
            try {
                val run = studio.runs.create(
                    CreateRun(
                        name = name.ifBlank { defaultName },
                        datasetVersion = v,
                        architecture = c.ref(),
                        recipe = Recipes.fitTask(recipe, c.spec.task),
                        nodes = NodeSelection(ids = if (auto) emptyList() else chosen.toList(), auto = auto, max = maxNodes),
                        parent = seed.parent,
                        hypothesis = hypothesis.ifBlank { null },
                    ),
                )
                onCreated(run)
            } finally {
                busy = false
            }
        }
    }

    val ready = choice != null && version != null && (auto || chosen.isNotEmpty())
    StudioDialog(
        stringResource(if (seed.parent != null) Res.string.wizard_fork_title else Res.string.runs_new),
        onDismiss, width = 900.dp,
        subtitle = seed.parent?.let { p -> stringResource(Res.string.wizard_fork_from, parentRun?.name ?: p.runId, (p.round + 1).toString()) } ?: stringResource(Res.string.wizard_intro),
        tag = "run-wizard",
        actions = {
            Segmented(WizardTab.entries, tab, { tab = it }, { stringResource(if (it == WizardTab.Guided) Res.string.wizard_guided else Res.string.wizard_expert) }, tagPrefix = "wizard-tab")
            Spacer(Modifier.weight(1f))
            if (tab == WizardTab.Guided && step != Step.Goal && !(parentRun != null && step == Step.Data)) {
                SecondaryButton(stringResource(Res.string.action_back), { step = Step.entries[step.ordinal - 1] }, Modifier.testTag("wizard-back"))
            }
            if (tab == WizardTab.Guided && step != Step.Review) {
                PrimaryButton(stringResource(Res.string.action_next), { step = Step.entries[step.ordinal + 1] }, Modifier.testTag("wizard-next"),
                    enabled = when (step) { Step.Goal -> choice != null; Step.Data -> version != null; Step.Instances -> auto || chosen.isNotEmpty(); else -> true })
            } else {
                PrimaryButton(stringResource(Res.string.wizard_start), ::create, Modifier.testTag("wizard-create"), enabled = ready && !busy, icon = Icons.Outlined.ModelTraining)
            }
        },
    ) {
        if (tab == WizardTab.Guided) {
            Stepper(step, parentRun != null)
            when (step) {
                Step.Goal -> GoalStep(templates, saved, choice, ::pickChoice)
                Step.Data -> DataStep(versions, version, { picked = it }, kind)
                Step.Recipe -> PresetStep(choice, preset, recipe, { key, r -> preset = key; recipe = r }, { recipe = it })
                Step.Instances -> NodesStep(usable, auto, { auto = it }, chosen, { chosen = it }, maxNodes, { maxNodes = it }, recipe)
                Step.Review -> ReviewStep(name, { name = it }, defaultName, hypothesis, { hypothesis = it }, choice, versions.firstOrNull { it.second.id == version }, recipe, auto, chosen, nodes)
            }
        } else {
            if (parentRun == null) {
                val options: List<ArchChoice> = templates.map { ArchChoice.FromTemplate(it) } + saved.map { ArchChoice.FromSaved(it) }
                Select(stringResource(Res.string.wizard_architecture), options, choice, ::pickChoice, { c ->
                    when (c) {
                        is ArchChoice.FromTemplate -> c.template.title + " · " + stringResource(Res.string.wizard_template)
                        is ArchChoice.FromSaved -> c.architecture.name
                        is ArchChoice.FromParent -> c.spec.name
                    }
                }, Modifier.fillMaxWidth())
            } else {
                InfoNote(stringResource(Res.string.wizard_fork_note))
            }
            Select(stringResource(Res.string.wizard_dataset_version), versions, versions.firstOrNull { it.second.id == version }, { picked = it.second.id }, { (d, v) -> "${d.name} · ${v.label} · ${v.id}" }, Modifier.fillMaxWidth())
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                Field(name, { name = it }, stringResource(Res.string.field_name), Modifier.weight(1f), placeholder = defaultName)
                Field(hypothesis, { hypothesis = it }, stringResource(Res.string.wizard_hypothesis), Modifier.weight(1.4f))
            }
            RecipeForm(recipe, task, { recipe = it }, full = true)
            NodesStep(usable, auto, { auto = it }, chosen, { chosen = it }, maxNodes, { maxNodes = it }, recipe)
        }
    }
}

@Composable
private fun Stepper(step: Step, fork: Boolean) {
    val labels = listOf(Res.string.wizard_step_goal, Res.string.wizard_step_data, Res.string.wizard_step_recipe, Res.string.wizard_step_instances, Res.string.wizard_step_review)
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        labels.forEachIndexed { i, l ->
            val done = i < step.ordinal
            val on = i == step.ordinal
            val disabled = fork && i == 0
            Box(
                Modifier.size(22.dp).clip(CircleShape).background(if (on) Brand.Accent else if (done) Brand.Accent.copy(alpha = 0.35f) else Brand.SurfaceHigher),
                contentAlignment = Alignment.Center,
            ) { Text("${i + 1}", style = MaterialTheme.typography.labelSmall, color = if (on || done) Color.White else Brand.TextFaint) }
            Spacer(Modifier.width(6.dp))
            Text(stringResource(l), style = MaterialTheme.typography.labelLarge, color = if (disabled) Brand.TextFaint else if (on) Brand.Text else Brand.TextDim)
            if (i < labels.lastIndex) Box(Modifier.weight(1f).padding(horizontal = 8.dp).height(1.dp).background(Brand.Border))
        }
    }
}

@Composable
private fun GoalStep(
    templates: List<com.bitlakelab.cavstudio.model.Template>,
    saved: List<com.bitlakelab.cavstudio.model.Architecture>,
    choice: ArchChoice?,
    onPick: (ArchChoice) -> Unit,
) {
    Text(stringResource(Res.string.wizard_goal_question), style = MaterialTheme.typography.titleMedium, color = Brand.Text)
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        templates.forEach { t ->
            val on = (choice as? ArchChoice.FromTemplate)?.template?.id == t.id
            Panel(Modifier.weight(1f).height(170.dp).testTag("goal-${t.id}"), highlighted = on, onClick = { onPick(ArchChoice.FromTemplate(t)) }) {
                Tag(t.spec.task.label(), color = Brand.Accent)
                Spacer(Modifier.height(8.dp))
                Text(t.title, style = MaterialTheme.typography.titleSmall, color = Brand.Text)
                Spacer(Modifier.height(4.dp))
                Text(t.description, style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, maxLines = 4, overflow = TextOverflow.Ellipsis)
                Spacer(Modifier.weight(1f))
                Text(stringResource(Res.string.wizard_needs, t.datasetKind.label()), style = MaterialTheme.typography.labelMedium, color = Brand.TextFaint)
            }
        }
    }
    if (saved.isNotEmpty()) {
        Caption(stringResource(Res.string.wizard_or_saved))
        Select(stringResource(Res.string.arch_saved_title), saved, (choice as? ArchChoice.FromSaved)?.architecture, { onPick(ArchChoice.FromSaved(it)) }, { it.name + " · " + it.spec.task.label() }, Modifier.fillMaxWidth())
    }
}

@Composable
private fun DataStep(
    versions: List<Pair<com.bitlakelab.cavstudio.model.Dataset, com.bitlakelab.cavstudio.model.DatasetVersion>>,
    version: VersionId?,
    onPick: (VersionId) -> Unit,
    kind: com.bitlakelab.cavstudio.model.DatasetKind,
) {
    Text(stringResource(Res.string.wizard_data_question, kind.label()), style = MaterialTheme.typography.titleMedium, color = Brand.Text)
    if (versions.isEmpty()) InfoNote(stringResource(Res.string.wizard_no_data, kind.label()), color = Brand.Warn)
    versions.forEach { (d, v) ->
        val on = v.id == version
        Row(
            Modifier.fillMaxWidth().clip(RoundedCornerShape(9.dp)).background(if (on) Brand.SurfaceHigher else Brand.Panel)
                .border(1.dp, if (on) Brand.Accent else Brand.Border, RoundedCornerShape(9.dp)).clickable { onPick(v.id) }.testTag("pick-version-${v.id}")
                .padding(horizontal = 14.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f)) {
                Text("${d.name} · ${v.label}", style = MaterialTheme.typography.titleSmall, color = Brand.Text)
                Mono("${v.id} · ${Fmt.int(v.stats.records)} rec · ${Fmt.int(v.stats.distinctWords)} " + stringResource(Res.string.data_words), color = Brand.TextDim, size = 11.5f)
            }
            if (v.hasCategories) Tag(stringResource(Res.string.data_categories), color = Brand.Cyan)
        }
    }
}

@Composable
private fun PresetStep(choice: ArchChoice?, preset: String, recipe: Recipe, onPreset: (String, Recipe) -> Unit, onRecipe: (Recipe) -> Unit) {
    val presets = choice?.presets().orEmpty()
    val task = choice?.spec?.task ?: Task.EmbeddingSgns
    Text(stringResource(Res.string.wizard_recipe_question), style = MaterialTheme.typography.titleMedium, color = Brand.Text)
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        Recipes.presetOrder.forEach { key ->
            val r = presets[key] ?: return@forEach
            Panel(Modifier.weight(1f).testTag("preset-$key"), highlighted = key == preset, onClick = { onPreset(key, Recipes.fitTask(r, task)) }) {
                Text(stringResource(presetTitle(key)), style = MaterialTheme.typography.titleSmall, color = Brand.Text)
                Text(stringResource(presetNote(key)), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
                Spacer(Modifier.height(8.dp))
                Mono("${r.rounds} × ${r.innerSteps} · batch ${r.globalBatch}", color = Brand.Cyan, size = 12f)
                Mono(stringResource(Res.string.wizard_examples_total, Fmt.compact(r.rounds.toDouble() * r.innerSteps * r.globalBatch)), color = Brand.TextFaint, size = 11f)
            }
        }
    }
    RecipeForm(recipe, task, onRecipe, full = false)
    InfoNote(stringResource(Res.string.wizard_diloco_note))
}

fun presetTitle(key: String) = when (key) {
    Recipes.QUICK -> Res.string.preset_quick
    Recipes.QUALITY -> Res.string.preset_quality
    else -> Res.string.preset_balanced
}

fun presetNote(key: String) = when (key) {
    Recipes.QUICK -> Res.string.preset_quick_note
    Recipes.QUALITY -> Res.string.preset_quality_note
    else -> Res.string.preset_balanced_note
}

@Composable
private fun NodesStep(
    usable: List<Node>,
    auto: Boolean,
    onAuto: (Boolean) -> Unit,
    chosen: Set<String>,
    onChosen: (Set<String>) -> Unit,
    maxNodes: Int?,
    onMax: (Int?) -> Unit,
    recipe: Recipe,
) {
    Text(stringResource(Res.string.wizard_nodes_question), style = MaterialTheme.typography.titleMedium, color = Brand.Text)
    LabeledSwitch(stringResource(Res.string.wizard_auto), auto, onAuto, Modifier.fillMaxWidth(), note = stringResource(Res.string.wizard_auto_note), tag = "wizard-auto")
    if (auto) {
        NumberField(maxNodes ?: 0, { onMax(it.takeIf { n -> n > 0 }) }, stringResource(Res.string.wizard_max_nodes), parseInt(0, 10_000), Modifier.width(220.dp), supporting = stringResource(Res.string.wizard_max_nodes_note))
    }
    if (usable.isEmpty()) InfoNote(stringResource(Res.string.wizard_no_nodes), color = Brand.Warn)
    usable.forEach { n ->
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Checkbox(
                auto || n.id in chosen, { on -> onChosen(if (on) chosen + n.id else chosen - n.id) }, enabled = !auto,
                modifier = Modifier.testTag("pick-node-${n.id}"),
                colors = CheckboxDefaults.colors(checkedColor = Brand.Accent),
            )
            Text(n.name, Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium, color = Brand.Text)
            Mono((n.calibration?.cpuGflops?.let { Fmt.num(it) + " GFLOPS" } ?: "—") + " · ${n.hardware.cpus} CPU", color = Brand.TextDim, size = 11.5f)
            Spacer(Modifier.width(12.dp))
            StateChip(n.state.label(), n.state.color)
        }
    }
    val count = if (auto) (maxNodes?.coerceAtMost(usable.size) ?: usable.size) else chosen.size
    if (count > 0) {
        Text(
            stringResource(Res.string.wizard_batch_split, recipe.globalBatch.toString(), count.toString(), (recipe.globalBatch / count).coerceAtLeast(1).toString()),
            style = MaterialTheme.typography.bodySmall, color = Brand.TextDim,
        )
    }
}

@Composable
private fun ReviewStep(
    name: String,
    onName: (String) -> Unit,
    defaultName: String,
    hypothesis: String,
    onHypothesis: (String) -> Unit,
    choice: ArchChoice?,
    version: Pair<com.bitlakelab.cavstudio.model.Dataset, com.bitlakelab.cavstudio.model.DatasetVersion>?,
    recipe: Recipe,
    auto: Boolean,
    chosen: Set<String>,
    nodes: List<Node>,
) {
    Field(name, onName, stringResource(Res.string.field_name), Modifier.fillMaxWidth().testTag("run-name"), placeholder = defaultName)
    Field(hypothesis, onHypothesis, stringResource(Res.string.wizard_hypothesis), Modifier.fillMaxWidth().testTag("run-hypothesis"), placeholder = stringResource(Res.string.wizard_hypothesis_hint))
    Panel(Modifier.fillMaxWidth()) {
        com.bitlakelab.cavstudio.ui.components.KeyValue(stringResource(Res.string.wizard_architecture), choice?.spec?.let { "${it.name} · ${it.layers.size} blocks" } ?: "—")
        com.bitlakelab.cavstudio.ui.components.KeyValue(stringResource(Res.string.wizard_dataset_version), version?.let { "${it.first.name} · ${it.second.label} · ${it.second.id}" } ?: "—")
        com.bitlakelab.cavstudio.ui.components.KeyValue(stringResource(Res.string.recipe_rounds), "${recipe.rounds} × ${recipe.innerSteps} · batch ${recipe.globalBatch}")
        com.bitlakelab.cavstudio.ui.components.KeyValue(stringResource(Res.string.recipe_inner_lr), Fmt.num(recipe.innerLr) + " · " + scheduleName(recipe.schedule))
        com.bitlakelab.cavstudio.ui.components.KeyValue(stringResource(Res.string.recipe_outer), "lr ${Fmt.num(recipe.outer.lr)} · μ ${Fmt.num(recipe.outer.momentum)}" + if (recipe.outer.nesterov) " · Nesterov" else "")
        com.bitlakelab.cavstudio.ui.components.KeyValue(
            stringResource(Res.string.nav_instances),
            if (auto) stringResource(Res.string.wizard_auto) else chosen.mapNotNull { id -> nodes.firstOrNull { it.id == id }?.name }.joinToString(", "),
        )
    }
}

private fun scheduleName(s: Schedule) = when (s) {
    Schedule.Constant -> "constant"
    Schedule.Cosine -> "cosine"
    is Schedule.Wsd -> "wsd ${Fmt.num(s.decayFraction)}"
}

/** Every field of a [Recipe]; [full] = false shows only the everyday ones (Guided). */
@Composable
fun RecipeForm(recipe: Recipe, task: Task, onChange: (Recipe) -> Unit, full: Boolean) {
    val platform = LocalPlatform.current
    val notifier = LocalNotifier.current
    val scope = rememberCoroutineScope()
    val showAll = full || LocalExpert.current
    Panel(Modifier.fillMaxWidth().testTag("recipe-form")) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Caption(stringResource(Res.string.recipe_title), Modifier.weight(1f))
            if (showAll) {
                SecondaryButton(stringResource(Res.string.arch_copy_json), { platform.copyText(PrettyJson.encodeToString(Recipe.serializer(), recipe)) })
                Spacer(Modifier.width(6.dp))
                SecondaryButton(stringResource(Res.string.arch_paste), {
                    runCatching { PrettyJson.decodeFromString(Recipe.serializer(), platform.pasteText().orEmpty()) }
                        .onSuccess(onChange)
                        .onFailure { e -> scope.launch { notifier.info(getString(Res.string.arch_bad_json) + ": " + (e.message ?: "")) } }
                })
            }
        }
        Spacer(Modifier.height(8.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            NumberField(recipe.rounds, { onChange(recipe.copy(rounds = it)) }, stringResource(Res.string.recipe_rounds), parseInt(1, 100_000), Modifier.weight(1f).testTag("recipe-rounds"))
            NumberField(recipe.innerSteps, { onChange(recipe.copy(innerSteps = it)) }, stringResource(Res.string.recipe_inner_steps), parseInt(1, 1_000_000), Modifier.weight(1f))
            NumberField(recipe.globalBatch, { onChange(recipe.copy(globalBatch = it)) }, stringResource(Res.string.recipe_global_batch), parseInt(1, 1_000_000), Modifier.weight(1f))
            NumberField(recipe.innerLr, { onChange(recipe.copy(innerLr = it)) }, stringResource(Res.string.recipe_inner_lr), parseDouble(1e-9, 10.0), Modifier.weight(1f), format = { Fmt.num(it, 4) })
        }
        if (!showAll) return@Panel
        Spacer(Modifier.height(8.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
            NumberField(recipe.seed, { onChange(recipe.copy(seed = it)) }, stringResource(Res.string.field_seed), parseLong(0), Modifier.weight(1f))
            NumberField(recipe.weightDecay, { onChange(recipe.copy(weightDecay = it)) }, stringResource(Res.string.recipe_weight_decay), parseDouble(0.0, 10.0), Modifier.weight(1f), format = { Fmt.num(it, 4) })
            NumberField(recipe.warmupRounds, { onChange(recipe.copy(warmupRounds = it)) }, stringResource(Res.string.recipe_warmup), parseInt(0, 100_000), Modifier.weight(1f))
            NumberField(recipe.evalEveryRounds, { onChange(recipe.copy(evalEveryRounds = it)) }, stringResource(Res.string.recipe_eval_every), parseInt(1, 100_000), Modifier.weight(1f))
        }
        Spacer(Modifier.height(8.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
            Select(stringResource(Res.string.recipe_schedule), listOf("constant", "cosine", "wsd"), scheduleKind(recipe.schedule), { k ->
                onChange(recipe.copy(schedule = when (k) { "constant" -> Schedule.Constant; "cosine" -> Schedule.Cosine; else -> Schedule.Wsd(0.2) }))
            }, { it }, Modifier.weight(1f))
            val wsd = recipe.schedule as? Schedule.Wsd
            if (wsd != null) NumberField(wsd.decayFraction, { onChange(recipe.copy(schedule = Schedule.Wsd(it))) }, stringResource(Res.string.recipe_decay_fraction), parseDouble(0.0, 1.0), Modifier.weight(1f))
            else Spacer(Modifier.weight(1f))
            Select(stringResource(Res.string.recipe_balance), Balance.entries, recipe.balance, { onChange(recipe.copy(balance = it)) }, {
                stringResource(if (it == Balance.Equal) Res.string.recipe_balance_equal else Res.string.recipe_balance_speed)
            }, Modifier.weight(1f))
            NumberField(recipe.minNodes, { onChange(recipe.copy(minNodes = it)) }, stringResource(Res.string.recipe_min_nodes), parseInt(1, 10_000), Modifier.weight(1f))
        }
        Spacer(Modifier.height(8.dp))
        Caption(stringResource(Res.string.recipe_outer))
        Spacer(Modifier.height(4.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
            NumberField(recipe.outer.lr, { onChange(recipe.copy(outer = recipe.outer.copy(lr = it))) }, stringResource(Res.string.recipe_outer_lr), parseDouble(0.0, 10.0), Modifier.weight(1f))
            NumberField(recipe.outer.momentum, { onChange(recipe.copy(outer = recipe.outer.copy(momentum = it))) }, stringResource(Res.string.recipe_momentum), parseDouble(0.0, 0.999), Modifier.weight(1f))
            LabeledSwitch("Nesterov", recipe.outer.nesterov, { onChange(recipe.copy(outer = recipe.outer.copy(nesterov = it))) }, Modifier.weight(1f))
            NumberField(recipe.roundTimeoutSecs, { onChange(recipe.copy(roundTimeoutSecs = it)) }, stringResource(Res.string.recipe_timeout), parseInt(1, 86_400), Modifier.weight(1f))
        }
        Spacer(Modifier.height(8.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            NumberField(recipe.vocab.minCount, { onChange(recipe.copy(vocab = recipe.vocab.copy(minCount = it))) }, stringResource(Res.string.recipe_min_count), parseInt(1, 1_000_000), Modifier.weight(1f))
            NumberField(recipe.vocab.maxSize, { onChange(recipe.copy(vocab = recipe.vocab.copy(maxSize = it))) }, stringResource(Res.string.recipe_max_vocab), parseInt(2, 10_000_000), Modifier.weight(1f))
            when (task) {
                Task.EmbeddingSgns -> {
                    val s = recipe.sgns ?: SgnsParams(5, 5, 1e-4)
                    NumberField(s.window, { onChange(recipe.copy(sgns = s.copy(window = it))) }, stringResource(Res.string.recipe_window), parseInt(1, 100), Modifier.weight(1f))
                    NumberField(s.negatives, { onChange(recipe.copy(sgns = s.copy(negatives = it))) }, stringResource(Res.string.recipe_negatives), parseInt(1, 100), Modifier.weight(1f))
                    NumberField(s.subsampleT, { onChange(recipe.copy(sgns = s.copy(subsampleT = it))) }, stringResource(Res.string.recipe_subsample), parseDouble(0.0, 1.0), Modifier.weight(1f), format = { Fmt.num(it) })
                }
                Task.EmbeddingContrastive -> {
                    val c = recipe.contrastive ?: ContrastiveParams(0.05)
                    NumberField(c.temperature, { onChange(recipe.copy(contrastive = c.copy(temperature = it))) }, stringResource(Res.string.recipe_temperature), parseDouble(1e-4, 10.0), Modifier.weight(1f))
                    Spacer(Modifier.weight(2f))
                }
                Task.Classifier -> Spacer(Modifier.weight(3f))
            }
        }
    }
}

private fun scheduleKind(s: Schedule) = when (s) {
    Schedule.Constant -> "constant"
    Schedule.Cosine -> "cosine"
    is Schedule.Wsd -> "wsd"
}
