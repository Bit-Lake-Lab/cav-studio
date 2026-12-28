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
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.material.icons.outlined.AutoAwesome
import androidx.compose.runtime.LaunchedEffect
import com.bitlakelab.cavstudio.api.ListQuery
import com.bitlakelab.cavstudio.data.Studio
import com.bitlakelab.cavstudio.model.BestBy
import com.bitlakelab.cavstudio.model.Selection
import com.bitlakelab.cavstudio.model.Architecture
import com.bitlakelab.cavstudio.model.Dataset
import com.bitlakelab.cavstudio.model.DatasetKind
import com.bitlakelab.cavstudio.model.DatasetVersion
import com.bitlakelab.cavstudio.model.EngineChoice
import com.bitlakelab.cavstudio.model.Event
import com.bitlakelab.cavstudio.model.LmParams
import com.bitlakelab.cavstudio.model.Precision
import com.bitlakelab.cavstudio.model.PretrainedBase
import com.bitlakelab.cavstudio.model.RunState
import com.bitlakelab.cavstudio.model.Template
import com.bitlakelab.cavstudio.model.TokenizerKind
import com.bitlakelab.cavstudio.ui.versionCount
import com.bitlakelab.cavstudio.ui.components.FieldSlot
import com.bitlakelab.cavstudio.ui.components.FilterChips
import com.bitlakelab.cavstudio.ui.components.FormRow
import com.bitlakelab.cavstudio.ui.components.ListFilter
import com.bitlakelab.cavstudio.ui.components.ListFooter
import com.bitlakelab.cavstudio.ui.components.ListStatus
import com.bitlakelab.cavstudio.ui.components.LoadMoreTrigger
import com.bitlakelab.cavstudio.ui.components.NewItemsBanner
import com.bitlakelab.cavstudio.ui.components.OnEvents
import com.bitlakelab.cavstudio.ui.components.PickerDialog
import com.bitlakelab.cavstudio.ui.components.PickerField
import com.bitlakelab.cavstudio.ui.components.PickerRow
import com.bitlakelab.cavstudio.ui.components.SearchBar
import com.bitlakelab.cavstudio.ui.components.SortMenu
import com.bitlakelab.cavstudio.ui.components.collect
import com.bitlakelab.cavstudio.ui.components.rememberPagedList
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
import com.bitlakelab.cavstudio.resources.arch_group_blocks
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
    val rounds by studio.runs.rounds.collectAsState()
    val liveStep by studio.runs.liveStep.collectAsState()
    val now = LocalNow.current
    val runs = rememberPagedList<Run>(
        studio = studio, initial = ListQuery(sort = "-created"), key = { it.id },
    ) { q -> studio.api.runs(q).also { studio.runs.seen(it.items) } }
    val page by runs.collect()
    OnEvents(studio, runs) { e -> if (e is Event.RunUpdated) runs.offer(e.run) }
    Column(Modifier.fillMaxSize()) {
        ScreenHeader(stringResource(Res.string.nav_runs), stringResource(Res.string.runs_subtitle)) {
            PrimaryButton(stringResource(Res.string.runs_new), { ui.openWizard() }, Modifier.testTag("new-run"), icon = Icons.Outlined.Add)
        }
        if (page.loaded && page.items.isEmpty() && page.query.unfiltered) {
            Panel(Modifier.padding(horizontal = 28.dp).fillMaxWidth()) {
                EmptyState(Icons.Outlined.ModelTraining, stringResource(Res.string.runs_empty), stringResource(Res.string.runs_empty_body), Modifier.fillMaxWidth()) {
                    PrimaryButton(stringResource(Res.string.runs_new), { ui.openWizard() })
                }
            }
        } else {
            Column(Modifier.fillMaxWidth().padding(start = 28.dp, end = 28.dp, bottom = 8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    var q by remember { mutableStateOf(page.query.q) }
                    SearchBar(q, { q = it; runs.search(it) }, stringResource(Res.string.runs_search), Modifier.weight(1f), tag = "runs-search")
                    SortMenu(
                        listOf(
                            "-created" to stringResource(Res.string.sort_newest), "-updated" to stringResource(Res.string.sort_updated),
                            "name" to stringResource(Res.string.sort_name),
                        ),
                        page.query.sort, { runs.setSort(it) }, tag = "runs-sort",
                    )
                }
                FilterChips(
                    listOf(
                        ListFilter("state", stringResource(Res.string.filter_state), RunState.entries.map { it.name.lowercase() to it.label() }),
                        ListFilter("task", stringResource(Res.string.filter_task), Task.trainableTasks.map { it.wire to it.label() }),
                    ),
                    page.query, { k, v -> runs.setFilter(k, v) }, tagPrefix = "runs-filter",
                )
                NewItemsBanner(page.newCount, { runs.refresh() }, tag = "runs-new")
            }
            Row(Modifier.fillMaxWidth().padding(horizontal = 44.dp, vertical = 4.dp)) {
                HeaderCell(stringResource(Res.string.runs_col_name), Modifier.weight(2.2f))
                HeaderCell(stringResource(Res.string.runs_col_state), Modifier.width(120.dp))
                HeaderCell(stringResource(Res.string.runs_col_progress), Modifier.weight(1.6f))
                HeaderCell(stringResource(Res.string.runs_col_model), Modifier.weight(1.4f))
                HeaderCell(stringResource(Res.string.runs_col_members), Modifier.width(80.dp))
                HeaderCell(stringResource(Res.string.runs_col_best), Modifier.width(140.dp))
            }
            LazyColumn(Modifier.fillMaxSize().testTag("runs"), contentPadding = PaddingValues(start = 28.dp, end = 28.dp, bottom = 28.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                if (page.items.isEmpty()) item { ListStatus(page, { runs.refresh() }) }
                items(page.items, key = { it.id }) { run ->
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
                            Mono(run.architecture.task.label() + " · " + Fmt.shortId(run.datasetVersion) + (run.params?.let { " · " + Fmt.compact(it.toDouble()) } ?: ""), color = Brand.TextFaint, size = 11f, maxLines = 1)
                        }
                        Text(run.members.count { it.leftRound == null && it.pending != com.bitlakelab.cavstudio.model.Pending.Join }.toString(), Modifier.width(80.dp), style = MaterialTheme.typography.bodyMedium, color = Brand.Text)
                        Mono(run.best?.let { Fmt.bestEval(it, run.recipe.selection) } ?: "—", Modifier.width(140.dp), color = Brand.Text, size = 12.5f, maxLines = 1)
                    }
                }
                item {
                    if (page.hasMore) LoadMoreTrigger(runs)
                    ListFooter(page, { runs.loadMore() }, tag = "runs-more")
                }
            }
        }
    }
    ui.wizard?.let { seed -> RunWizard(studio, seed, onDismiss = { ui.wizard = null }) { run -> ui.wizard = null; runs.refresh(); ui.go(Screen.RunDetail(run.id)) } }
}

/** The wire name of a task (its filter value). */
val Task.wire: String
    get() = when (this) {
        Task.EmbeddingSgns -> "embedding_sgns"
        Task.EmbeddingContrastive -> "embedding_contrastive"
        Task.Classifier -> "classifier"
        Task.CausalLm -> "causal_lm"
        Task.ImageClassifier -> "image_classifier"
        Task.ImageDiffusion -> "image_diffusion"
        Task.SpeechToText -> "speech_to_text"
    }

@Composable
private fun HeaderCell(text: String, modifier: Modifier) = Caption(text, modifier)

/** What a run trains: a template, a saved architecture, or (a branch) the parent's own spec. */
sealed interface ArchChoice {
    val spec: ArchitectureSpec
    data class FromTemplate(val template: com.bitlakelab.cavstudio.model.Template) : ArchChoice { override val spec get() = template.spec }
    data class FromSaved(val architecture: com.bitlakelab.cavstudio.model.Architecture) : ArchChoice { override val spec get() = architecture.spec }

    /** The parent's architecture, or its body with the head of another [task]. */
    data class FromParent(val parent: ArchitectureSpec, val task: Task = parent.task) : ArchChoice { override val spec get() = parent.copy(task = task) }

    /** A pretrained base with the head of [task], reading up to [maxLen] tokens of a text. */
    data class FromBase(val base: PretrainedBase, val task: Task, val maxLen: Int) : ArchChoice {
        override val spec get() = base.specs.first { it.task == task }
    }

    fun ref(): ArchitectureRef = when (this) {
        is FromTemplate -> ArchitectureRef.Template(template.id)
        is FromSaved -> ArchitectureRef.Saved(architecture.id)
        is FromParent -> if (task == parent.task) ArchitectureRef.Inline(parent) else ArchitectureRef.Parent(task)
        is FromBase -> ArchitectureRef.Pretrained(base.id, task, maxLen)
    }

    fun presets(): Map<String, Recipe> = when (this) {
        is FromTemplate -> template.presets.ifEmpty { Recipes.presets(spec.task) }
        is FromBase -> Recipes.pretrainedPresets(task, maxLen)
        else -> Recipes.presets(spec.task)
    }
}

private enum class WizardTab { Guided, Expert }
private enum class Step { Goal, Data, Recipe, Instances, Review }

/** The data a run trains on: the version and, when known, its dataset. */
data class VersionChoice(val id: VersionId, val dataset: Dataset? = null, val version: DatasetVersion? = null) {
    fun text(): String = listOfNotNull(dataset?.name, version?.label, id).joinToString(" · ")
}

/**
 * "New run": Guided (goal → data → preset → instances → review) or Expert (every recipe field).
 * With a parent checkpoint it makes a branch: the parent's architecture, its recipe to start from.
 * Templates, architectures, datasets, versions and nodes are chosen in pickers (lists of any size).
 */
@Composable
fun RunWizard(studio: Studio, seed: WizardSeed, onDismiss: () -> Unit, onCreated: (Run) -> Unit) {
    val notifier = LocalNotifier.current
    val parentRun = seed.parent?.let { studio.runs.run(it.runId) }
    val expertMode = LocalExpert.current

    var tab by remember { mutableStateOf(if (expertMode) WizardTab.Expert else WizardTab.Guided) }
    var step by remember { mutableStateOf(if (parentRun != null) Step.Data else Step.Goal) }
    var choice by remember { mutableStateOf<ArchChoice?>(parentRun?.let { ArchChoice.FromParent(it.architecture) }) }
    var resetHead by remember { mutableStateOf(false) }
    var preset by remember { mutableStateOf(Recipes.BALANCED) }
    var recipe by remember { mutableStateOf(parentRun?.recipe ?: Recipes.default(Task.EmbeddingSgns)) }
    var version by remember { mutableStateOf(parentRun?.let { VersionChoice(it.datasetVersion, null, studio.catalog.versions[it.datasetVersion]) }) }
    var auto by remember { mutableStateOf(true) }
    var chosen by remember { mutableStateOf(listOf<Node>()) }
    var maxNodes by remember { mutableStateOf<Int?>(null) }
    var name by remember { mutableStateOf(parentRun?.let { "${it.name} · ${Fmt.round(seed.parent.round)}" } ?: "") }
    var hypothesis by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    var picker by remember { mutableStateOf<WizardPicker?>(null) }

    // the first trainable templates, as cards
    var featured by remember { mutableStateOf<List<Template>>(emptyList()) }
    LaunchedEffect(Unit) {
        runCatching { studio.api.templates(ListQuery(filters = mapOf("trainable" to listOf("true")), limit = FEATURED)) }.onSuccess { p ->
            featured = p.items
            studio.catalog.templates.putAll(p.items)
            if (choice == null) p.items.firstOrNull()?.let { t ->
                choice = ArchChoice.FromTemplate(t)
                recipe = Recipes.fitTask(t.presets[preset] ?: Recipes.default(t.spec.task), t.spec.task)
            }
        }
    }

    val task = choice?.spec?.task ?: Task.EmbeddingSgns
    val kind = Recipes.datasetKind(task)
    // a version picked for another kind of data does not fit
    val fits = version?.let { v -> v.dataset == null || v.dataset.kind == kind } ?: false
    val defaultName = choice?.let { c -> (if (c is ArchChoice.FromTemplate) c.template.title else c.spec.name) + " · " + preset } ?: "run"

    // nothing chosen yet: the newest dataset of the kind the task needs, at its latest version
    LaunchedEffect(kind, version == null) {
        if (version != null || kind == null) return@LaunchedEffect
        runCatching { studio.api.datasets(ListQuery(filters = mapOf("kind" to listOf(kind.name.lowercase())), sort = "-created", limit = 1)) }
            .onSuccess { p ->
                studio.catalog.seenDatasets(p.items)
                val d = p.items.firstOrNull() ?: return@onSuccess
                val v = d.latest ?: return@onSuccess
                if (version == null) version = VersionChoice(v.id, d, v)
            }
    }

    fun pickChoice(c: ArchChoice) {
        choice = c
        recipe = Recipes.fitTask(c.presets()[preset] ?: Recipes.default(c.spec.task), c.spec.task)
        if (version?.dataset?.kind != Recipes.datasetKind(c.spec.task)) version = null
    }

    // a branch: the same task as it was, or the body of the parent with a new output for another one
    fun continueAs(task: Task) {
        val c = choice as? ArchChoice.FromParent ?: return
        choice = c.copy(task = task)
        recipe = Recipes.fitTask(recipe, task)
        resetHead = task != c.parent.task
        if (version?.dataset?.kind != Recipes.datasetKind(task)) version = null
    }

    fun create() {
        val v = version?.takeIf { fits } ?: return
        val c = choice ?: return
        busy = true
        notifier.launch {
            try {
                val run = studio.runs.create(
                    CreateRun(
                        name = name.ifBlank { defaultName },
                        datasetVersion = v.id,
                        architecture = c.ref(),
                        recipe = Recipes.fitTask(recipe, c.spec.task),
                        nodes = NodeSelection(ids = if (auto) emptyList() else chosen.map { it.id }, auto = auto, max = maxNodes),
                        parent = seed.parent?.copy(resetHead = resetHead),
                        hypothesis = hypothesis.ifBlank { null },
                    ),
                )
                onCreated(run)
            } finally {
                busy = false
            }
        }
    }

    val trainable = choice?.spec?.task?.trainable != false
    val ready = choice != null && trainable && version != null && fits && (auto || chosen.isNotEmpty())
    StudioDialog(
        stringResource(if (seed.parent != null) Res.string.wizard_fork_title else Res.string.runs_new),
        onDismiss, width = 920.dp,
        subtitle = seed.parent?.let { p -> stringResource(Res.string.wizard_fork_from, parentRun?.name ?: p.runId, p.round.toString()) } ?: stringResource(Res.string.wizard_intro),
        tag = "run-wizard",
        actions = {
            Segmented(WizardTab.entries, tab, { tab = it }, { stringResource(if (it == WizardTab.Guided) Res.string.wizard_guided else Res.string.wizard_expert) }, tagPrefix = "wizard-tab")
            Spacer(Modifier.weight(1f))
            if (tab == WizardTab.Guided && step != Step.Goal && !(parentRun != null && step == Step.Data)) {
                SecondaryButton(stringResource(Res.string.action_back), { step = Step.entries[step.ordinal - 1] }, Modifier.testTag("wizard-back"))
            }
            if (tab == WizardTab.Guided && step != Step.Review) {
                PrimaryButton(stringResource(Res.string.action_next), { step = Step.entries[step.ordinal + 1] }, Modifier.testTag("wizard-next"),
                    enabled = when (step) { Step.Goal -> choice != null && trainable; Step.Data -> version != null && fits; Step.Instances -> auto || chosen.isNotEmpty(); else -> true })
            } else {
                PrimaryButton(stringResource(Res.string.wizard_start), ::create, Modifier.testTag("wizard-create"), enabled = ready && !busy, icon = Icons.Outlined.ModelTraining)
            }
        },
    ) {
        if (tab == WizardTab.Guided) {
            Stepper(step, parentRun != null)
            when (step) {
                Step.Goal -> GoalStep(featured, choice, ::pickChoice, onCatalog = { picker = WizardPicker.Catalog }, onSaved = { picker = WizardPicker.Saved }, onBases = { picker = WizardPicker.Bases })
                Step.Data -> {
                    ParentHead(choice, resetHead, ::continueAs) { resetHead = it }
                    DataStep(version, fits, kind, { picker = WizardPicker.Dataset }, { picker = WizardPicker.Version })
                }
                Step.Recipe -> PresetStep(choice, preset, recipe, { key, r -> preset = key; recipe = r }, { recipe = it })
                Step.Instances -> NodesStep(auto, { auto = it }, chosen, { chosen = it }, { picker = WizardPicker.Nodes }, maxNodes, { maxNodes = it }, recipe)
                Step.Review -> ReviewStep(name, { name = it }, defaultName, hypothesis, { hypothesis = it }, choice, version, recipe, auto, chosen)
            }
        } else {
            if (parentRun == null) {
                FormRow {
                    PickerField(
                        stringResource(Res.string.wizard_architecture),
                        choice?.let { c ->
                            when (c) {
                                is ArchChoice.FromTemplate -> c.template.title + " · " + stringResource(Res.string.wizard_template)
                                is ArchChoice.FromSaved -> c.architecture.name
                                is ArchChoice.FromParent -> c.spec.name
                                is ArchChoice.FromBase -> c.base.name + " · " + stringResource(Res.string.wizard_pretrained)
                            }
                        },
                        { picker = WizardPicker.Catalog }, Modifier.weight(1f), tag = "wizard-arch",
                    )
                    FieldSlot { SecondaryButton(stringResource(Res.string.wizard_saved_arch), { picker = WizardPicker.Saved }, Modifier.testTag("wizard-saved")) }
                    FieldSlot { SecondaryButton(stringResource(Res.string.wizard_bases), { picker = WizardPicker.Bases }, Modifier.testTag("wizard-bases")) }
                }
                (choice as? ArchChoice.FromBase)?.let { BaseFields(it, ::pickChoice) }
            } else {
                InfoNote(stringResource(Res.string.wizard_fork_note))
                ParentHead(choice, resetHead, ::continueAs) { resetHead = it }
            }
            DataPickers(version, fits, kind, { picker = WizardPicker.Dataset }, { picker = WizardPicker.Version })
            FormRow {
                Field(name, { name = it }, stringResource(Res.string.field_name), Modifier.weight(1f), placeholder = defaultName)
                Field(hypothesis, { hypothesis = it }, stringResource(Res.string.wizard_hypothesis), Modifier.weight(1.4f))
            }
            RecipeForm(recipe, task, { recipe = it }, full = true)
            NodesStep(auto, { auto = it }, chosen, { chosen = it }, { picker = WizardPicker.Nodes }, maxNodes, { maxNodes = it }, recipe)
        }
    }

    when (picker) {
        WizardPicker.Catalog -> TemplateCatalogDialog(studio, onDismiss = { picker = null }, trainableOnly = true) { t, _ -> pickChoice(ArchChoice.FromTemplate(t)) }
        WizardPicker.Saved -> PickerDialog<Architecture>(
            title = stringResource(Res.string.arch_saved_title),
            key = { it.id },
            load = { q -> studio.api.architectures(q) },
            onDismiss = { picker = null },
            onPick = { it.firstOrNull()?.let { a -> pickChoice(ArchChoice.FromSaved(a)) } },
            row = { a, _ -> PickerRow(a.name, a.spec.task.label() + " · " + a.source, trailing = { a.params?.let { Mono(Fmt.compact(it.toDouble()), color = Brand.TextDim, size = 12f) } }) },
            tag = "arch-picker",
            filters = listOf(ListFilter("task", "", Task.trainableTasks.map { it.wire to it.label() })),
            sorts = listOf("-created" to stringResource(Res.string.sort_newest), "name" to stringResource(Res.string.sort_name)),
            initial = ListQuery(sort = "-created"),
        )
        WizardPicker.Bases -> BasePickerDialog(studio, onDismiss = { picker = null }) { b ->
            pickChoice(ArchChoice.FromBase(b, b.specs.first().task, minOf(DEFAULT_MAX_LEN, b.maxLen)))
        }
        WizardPicker.Dataset -> DatasetPickerDialog(studio, kind, onDismiss = { picker = null }) { d ->
            version = d.latest?.let { VersionChoice(it.id, d, it) } ?: d.first?.let { VersionChoice(it.id, d, it) }
            if (version == null) picker = WizardPicker.Version
        }
        WizardPicker.Version -> {
            val d = version?.dataset
            if (d != null) {
                VersionPickerDialog(studio, d, version?.id, onDismiss = { picker = null }) { v -> version = VersionChoice(v.id, d, v) }
            } else {
                DatasetPickerDialog(studio, kind, onDismiss = { picker = null }) { ds -> version = ds.latest?.let { VersionChoice(it.id, ds, it) } }
            }
        }
        WizardPicker.Nodes -> NodePickerDialog(studio, chosen, onDismiss = { picker = null }) { chosen = it }
        null -> Unit
    }
}

private const val FEATURED = 6

private enum class WizardPicker { Catalog, Saved, Bases, Dataset, Version, Nodes }

/** Datasets of [kind] (or all), searched and paged by the control. */
@Composable
fun DatasetPickerDialog(studio: Studio, kind: DatasetKind?, onDismiss: () -> Unit, onPick: (Dataset) -> Unit) {
    PickerDialog<Dataset>(
        title = stringResource(Res.string.picker_dataset),
        key = { it.id },
        load = { q -> studio.api.datasets(q).also { studio.catalog.seenDatasets(it.items) } },
        onDismiss = onDismiss,
        onPick = { it.firstOrNull()?.let(onPick) },
        row = { d, _ ->
            PickerRow(
                d.name,
                d.kind.label() + " · " + versionCount(d.versionCount) +
                    (d.latest?.let { " · " + Fmt.int(it.stats.records) + " " + stringResource(Res.string.data_records) } ?: ""),
                trailing = { Mono(d.id, color = Brand.TextFaint, size = 11f) },
            )
        },
        tag = "dataset-picker",
        filters = listOf(ListFilter("kind", "", DatasetKind.entries.map { it.name.lowercase() to it.label() })),
        sorts = listOf("-created" to stringResource(Res.string.sort_newest), "name" to stringResource(Res.string.sort_name)),
        initial = ListQuery(sort = "-created", filters = kind?.let { mapOf("kind" to listOf(it.name.lowercase())) } ?: emptyMap()),
        searchPlaceholder = stringResource(Res.string.data_search),
    )
}

/** The versions of [dataset], newest first, searched by label. */
@Composable
fun VersionPickerDialog(studio: Studio, dataset: Dataset, current: VersionId?, onDismiss: () -> Unit, onPick: (DatasetVersion) -> Unit) {
    PickerDialog<DatasetVersion>(
        title = stringResource(Res.string.picker_version, dataset.name),
        key = { it.id },
        load = { q -> studio.api.versions(dataset.id, q).also { studio.catalog.seenVersions(it.items) } },
        onDismiss = onDismiss,
        onPick = { it.firstOrNull()?.let(onPick) },
        row = { v, _ ->
            PickerRow(
                v.label + (if (v.id == current) " ✓" else ""),
                "${Fmt.int(v.stats.records)} rec · ${Fmt.int(v.stats.tokens)} tok" + (v.parent?.let { " · " + stringResource(Res.string.data_from_version, it) } ?: ""),
                trailing = { Mono(v.id, color = Brand.TextFaint, size = 11f) },
            )
        },
        tag = "version-picker",
        initial = ListQuery(sort = "-created"),
        searchPlaceholder = stringResource(Res.string.data_versions_search),
    )
}

/** Several nodes: search, state/engine/accelerator filters, pages, ticks kept across pages. */
@Composable
fun NodePickerDialog(studio: Studio, selected: List<Node>, onDismiss: () -> Unit, exclude: Set<String> = emptySet(), onPick: (List<Node>) -> Unit) {
    PickerDialog<Node>(
        title = stringResource(Res.string.picker_nodes),
        key = { it.id },
        load = { q -> studio.api.nodes(q).also { studio.fleet.seen(it.items) }.let { p -> if (exclude.isEmpty()) p else p.copy(items = p.items.filter { it.id !in exclude }) } },
        onDismiss = onDismiss,
        onPick = onPick,
        row = { n, _ -> NodePickerRow(n) },
        tag = "node-picker",
        multi = true,
        selected = selected,
        filters = listOf(
            ListFilter("state", "", listOf(NodeState.Online, NodeState.Busy, NodeState.Draining, NodeState.Offline).map { it.wire to it.label() }),
            ListFilter("engine", "", listOf("native" to stringResource(Res.string.engine_native), "pytorch" to "PyTorch")),
            ListFilter("accelerator", "", listOf("true" to stringResource(Res.string.filter_accelerator)), multi = false),
        ),
        sorts = listOf("name" to stringResource(Res.string.sort_name), "-gflops" to stringResource(Res.string.sort_gflops), "-last_seen" to stringResource(Res.string.sort_last_seen)),
        initial = ListQuery(sort = "name", filters = mapOf("state" to listOf("online", "busy"))),
        searchPlaceholder = stringResource(Res.string.nodes_search),
    )
}

@Composable
private fun NodePickerRow(n: Node) {
    val accel = n.engines.flatMap { it.devices }.firstOrNull { it.kind != com.bitlakelab.cavstudio.model.DeviceKind.Cpu }
    PickerRow(
        n.name,
        listOfNotNull(
            n.hardware.hostname,
            (n.calibration?.cpuGflops?.let { Fmt.num(it) + " GFLOPS" } ?: "—") + " · ${n.hardware.cpus} CPU",
            accel?.let { it.name + (it.tflops?.let { t -> " · " + Fmt.num(t) + " TFLOPS" } ?: "") },
            n.labels.takeIf { it.isNotEmpty() }?.joinToString(", "),
        ).joinToString(" · "),
        trailing = { StateChip(n.state.label(), n.state.color) },
    )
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
    featured: List<Template>,
    choice: ArchChoice?,
    onPick: (ArchChoice) -> Unit,
    onCatalog: () -> Unit,
    onSaved: () -> Unit,
    onBases: () -> Unit,
) {
    Text(stringResource(Res.string.wizard_goal_question), style = MaterialTheme.typography.titleMedium, color = Brand.Text)
    val picked = (choice as? ArchChoice.FromTemplate)?.template
    val cards = if (picked != null && featured.none { it.id == picked.id }) listOf(picked) + featured.take(FEATURED - 1) else featured
    cards.chunked(3).forEach { row ->
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            row.forEach { t ->
                val on = picked?.id == t.id
                Panel(Modifier.weight(1f).height(170.dp).testTag("goal-${t.id}"), highlighted = on, onClick = { onPick(ArchChoice.FromTemplate(t)) }) {
                    Row(horizontalArrangement = Arrangement.spacedBy(5.dp)) {
                        Tag(t.spec.task.label(), color = Brand.Accent)
                        Tag(Fmt.compact(t.params.toDouble()))
                    }
                    Spacer(Modifier.height(8.dp))
                    Text(t.title, style = MaterialTheme.typography.titleSmall, color = Brand.Text, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    Spacer(Modifier.height(4.dp))
                    Text(t.description, style = MaterialTheme.typography.bodySmall, color = Brand.TextDim, maxLines = 3, overflow = TextOverflow.Ellipsis)
                    Spacer(Modifier.weight(1f))
                    t.datasetKind?.let { Text(stringResource(Res.string.wizard_needs, it.label()), style = MaterialTheme.typography.labelMedium, color = Brand.TextFaint) }
                }
            }
            repeat(3 - row.size) { Spacer(Modifier.weight(1f)) }
        }
    }
    Row(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalAlignment = Alignment.CenterVertically) {
        SecondaryButton(stringResource(Res.string.wizard_all_templates), onCatalog, Modifier.testTag("wizard-catalog"), icon = Icons.Outlined.AutoAwesome)
        SecondaryButton(stringResource(Res.string.wizard_saved_arch), onSaved, Modifier.testTag("wizard-saved"))
        SecondaryButton(stringResource(Res.string.wizard_bases), onBases, Modifier.testTag("wizard-bases"))
        (choice as? ArchChoice.FromBase)?.let { c ->
            Text(stringResource(Res.string.wizard_chosen, c.base.name), style = MaterialTheme.typography.bodyMedium, color = Brand.Accent, modifier = Modifier.testTag("wizard-chosen-base"))
        }
        (choice as? ArchChoice.FromSaved)?.let { c ->
            Text(stringResource(Res.string.wizard_chosen, c.architecture.name), style = MaterialTheme.typography.bodyMedium, color = Brand.Accent, modifier = Modifier.testTag("wizard-chosen-saved"))
        }
    }
    (choice as? ArchChoice.FromBase)?.let { BaseFields(it, onPick) }
    if (choice != null && !choice.spec.task.trainable) InfoNote(stringResource(Res.string.wizard_design_only), color = Brand.Warn)
}

/** What a pretrained base will learn, and how much of each text it reads. */
@Composable
private fun BaseFields(choice: ArchChoice.FromBase, onChange: (ArchChoice) -> Unit) {
    FormRow {
        Select(
            stringResource(Res.string.wizard_task), choice.base.specs.map { it.task }, choice.task,
            { onChange(choice.copy(task = it)) }, { it.label() }, Modifier.weight(1f), tag = "base-task",
        )
        NumberField(
            choice.maxLen, { onChange(choice.copy(maxLen = it)) }, stringResource(Res.string.base_max_len), parseInt(1, choice.base.maxLen),
            Modifier.weight(1f).testTag("base-max-len"), supporting = stringResource(Res.string.base_max_len_note, choice.base.maxLen.toString()),
        )
    }
    if (choice.task == Task.Classifier && choice.base.labels.isNotEmpty()) InfoNote(stringResource(Res.string.base_labels, choice.base.labels.joinToString(", ")))
}

/** What a branch goes on as: its parent's task or another one, with its output layers or new ones. */
@Composable
private fun ParentHead(choice: ArchChoice?, reset: Boolean, onTask: (Task) -> Unit, onReset: (Boolean) -> Unit) {
    val c = choice as? ArchChoice.FromParent ?: return
    if (c.parent.task == Task.EmbeddingSgns) return
    FormRow {
        Select(
            stringResource(Res.string.wizard_task), (listOf(c.parent.task) + HEAD_TASKS).distinct(), c.task,
            onTask, { it.label() }, Modifier.weight(1f), tag = "parent-task",
        )
        if (c.task in HEAD_TASKS) {
            // another task has no output layers to keep
            FieldSlot(Modifier.weight(1f)) {
                LabeledSwitch(stringResource(Res.string.wizard_reset_head), reset, { if (c.task == c.parent.task) onReset(it) }, Modifier.fillMaxWidth(), tag = "parent-reset-head")
            }
        }
    }
    if (c.task in HEAD_TASKS) Text(stringResource(Res.string.wizard_reset_head_note), style = MaterialTheme.typography.bodySmall, color = Brand.TextDim)
}

/** The tasks a new head can be put on a trained body for. */
private val HEAD_TASKS = listOf(Task.Classifier, Task.EmbeddingContrastive)

/** The control's default: longer texts are cut. */
private const val DEFAULT_MAX_LEN = 512

/** The tokenizers a recipe can choose: a pretrained model brings its own. */
private fun tokenizerChoices(kind: TokenizerKind, own: List<TokenizerKind>) =
    if (kind == TokenizerKind.Pretrained) listOf(kind) else own - TokenizerKind.Pretrained

/** The dataset and version fields of the wizard (pickers). */
@Composable
private fun DataPickers(version: VersionChoice?, fits: Boolean, kind: DatasetKind?, onDataset: () -> Unit, onVersion: () -> Unit) {
    FormRow {
        PickerField(
            stringResource(Res.string.picker_dataset), version?.dataset?.name ?: version?.let { "—" }, onDataset, Modifier.weight(1f), tag = "wizard-dataset",
            supporting = kind?.let { stringResource(Res.string.wizard_kind_needed, it.label()) },
        )
        PickerField(
            stringResource(Res.string.wizard_dataset_version), version?.let { v -> listOfNotNull(v.version?.label, v.id).joinToString(" · ") }, onVersion, Modifier.weight(1f),
            tag = "wizard-version", enabled = version?.dataset != null,
            supporting = version?.version?.let { v -> "${Fmt.int(v.stats.records)} rec · ${Fmt.int(v.stats.tokens)} tok" },
        )
    }
    if (version != null && !fits) InfoNote(stringResource(Res.string.wizard_wrong_kind), color = Brand.Warn)
}

@Composable
private fun DataStep(version: VersionChoice?, fits: Boolean, kind: DatasetKind?, onDataset: () -> Unit, onVersion: () -> Unit) {
    Text(stringResource(Res.string.wizard_data_question, kind?.label() ?: "—"), style = MaterialTheme.typography.titleMedium, color = Brand.Text)
    DataPickers(version, fits, kind, onDataset, onVersion)
    val v = version?.version
    if (v != null) {
        Panel(Modifier.fillMaxWidth().testTag("wizard-version-summary")) {
            Text("${version.dataset?.name ?: ""} · ${v.label}", style = MaterialTheme.typography.titleSmall, color = Brand.Text)
            Mono("${v.id} · ${Fmt.int(v.stats.records)} rec · ${Fmt.int(v.stats.tokens)} tok · ${Fmt.int(v.stats.distinctWords)} " + stringResource(Res.string.data_words), color = Brand.TextDim, size = 11.5f)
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

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun NodesStep(
    auto: Boolean,
    onAuto: (Boolean) -> Unit,
    chosen: List<Node>,
    onChosen: (List<Node>) -> Unit,
    onPick: () -> Unit,
    maxNodes: Int?,
    onMax: (Int?) -> Unit,
    recipe: Recipe,
) {
    Text(stringResource(Res.string.wizard_nodes_question), style = MaterialTheme.typography.titleMedium, color = Brand.Text)
    LabeledSwitch(stringResource(Res.string.wizard_auto), auto, onAuto, Modifier.fillMaxWidth(), note = stringResource(Res.string.wizard_auto_note), tag = "wizard-auto")
    if (auto) {
        NumberField(maxNodes ?: 0, { onMax(it.takeIf { n -> n > 0 }) }, stringResource(Res.string.wizard_max_nodes), parseInt(0, 10_000), Modifier.width(220.dp), supporting = stringResource(Res.string.wizard_max_nodes_note))
    } else {
        PickerField(
            stringResource(Res.string.picker_nodes),
            if (chosen.isEmpty()) null else stringResource(Res.string.wizard_nodes_chosen, chosen.size.toString()),
            onPick, Modifier.fillMaxWidth(), tag = "wizard-nodes",
        )
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            chosen.forEach { n -> Tag(n.name + "  ×", Modifier.testTag("chosen-${n.id}"), color = Brand.Accent, onClick = { onChosen(chosen - n) }) }
        }
    }
    val count = if (auto) maxNodes ?: 0 else chosen.size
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
    version: VersionChoice?,
    recipe: Recipe,
    auto: Boolean,
    chosen: List<Node>,
) {
    Field(name, onName, stringResource(Res.string.field_name), Modifier.fillMaxWidth().testTag("run-name"), placeholder = defaultName)
    Field(hypothesis, onHypothesis, stringResource(Res.string.wizard_hypothesis), Modifier.fillMaxWidth().testTag("run-hypothesis"), placeholder = stringResource(Res.string.wizard_hypothesis_hint))
    Panel(Modifier.fillMaxWidth()) {
        com.bitlakelab.cavstudio.ui.components.KeyValue(stringResource(Res.string.wizard_architecture), choice?.spec?.let { "${it.name} · ${it.task.label()} · " + stringResource(Res.string.arch_group_blocks, ArchitectureEditor.allLayers(it.layers).size.toString()) } ?: "—")
        com.bitlakelab.cavstudio.ui.components.KeyValue(stringResource(Res.string.wizard_dataset_version), version?.text() ?: "—")
        com.bitlakelab.cavstudio.ui.components.KeyValue(stringResource(Res.string.recipe_rounds), "${recipe.rounds} × ${recipe.innerSteps} · batch ${recipe.globalBatch}")
        com.bitlakelab.cavstudio.ui.components.KeyValue(stringResource(Res.string.recipe_inner_lr), Fmt.num(recipe.innerLr) + " · " + scheduleName(recipe.schedule))
        com.bitlakelab.cavstudio.ui.components.KeyValue(stringResource(Res.string.recipe_outer), "lr ${Fmt.num(recipe.outer.lr)} · μ ${Fmt.num(recipe.outer.momentum)}" + if (recipe.outer.nesterov) " · Nesterov" else "")
        recipe.lm?.let { lm ->
            com.bitlakelab.cavstudio.ui.components.KeyValue(
                stringResource(Res.string.recipe_lm),
                "seq ${lm.seqLen} · ${recipe.tokenizer.kind.label()} ${recipe.tokenizer.vocabSize} · ${recipe.engine.label()} · ${recipe.precision.label()}",
            )
        }
        // a branch keeps its parent's aggregation: the review says so when it is not the default
        AggregationLine(recipe.aggregation)
        val s = recipe.selection
        if (s != Selection()) {
            com.bitlakelab.cavstudio.ui.components.KeyValue(
                stringResource(Res.string.recipe_best_by),
                listOfNotNull(s.bestBy.label(), s.positive, "top ${s.topK}".takeIf { s.positive != null }).joinToString(" · "),
            )
        }
        com.bitlakelab.cavstudio.ui.components.KeyValue(
            stringResource(Res.string.nav_instances),
            if (auto) stringResource(Res.string.wizard_auto) else chosen.joinToString(", ") { it.name },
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
        FormRow(spacing = 10) {
            NumberField(recipe.rounds, { onChange(recipe.copy(rounds = it)) }, stringResource(Res.string.recipe_rounds), parseInt(1, 100_000), Modifier.weight(1f).testTag("recipe-rounds"))
            NumberField(recipe.innerSteps, { onChange(recipe.copy(innerSteps = it)) }, stringResource(Res.string.recipe_inner_steps), parseInt(1, 1_000_000), Modifier.weight(1f))
            NumberField(recipe.globalBatch, { onChange(recipe.copy(globalBatch = it)) }, stringResource(Res.string.recipe_global_batch), parseInt(1, 1_000_000), Modifier.weight(1f))
            NumberField(recipe.innerLr, { onChange(recipe.copy(innerLr = it)) }, stringResource(Res.string.recipe_inner_lr), parseDouble(1e-9, 10.0), Modifier.weight(1f), format = { Fmt.num(it, 4) })
        }
        if (task == Task.CausalLm) {
            Spacer(Modifier.height(8.dp))
            LmFields(recipe, onChange, showAll)
        } else if (showAll) {
            Spacer(Modifier.height(8.dp))
            EngineFields(recipe, onChange)
        }
        if (task == Task.Classifier || showAll) {
            Spacer(Modifier.height(8.dp))
            SelectionFields(recipe.selection, task) { onChange(recipe.copy(selection = it)) }
        }
        if (!showAll) return@Panel
        Spacer(Modifier.height(8.dp))
        FormRow(spacing = 10) {
            NumberField(recipe.seed, { onChange(recipe.copy(seed = it)) }, stringResource(Res.string.field_seed), parseLong(0), Modifier.weight(1f))
            NumberField(recipe.weightDecay, { onChange(recipe.copy(weightDecay = it)) }, stringResource(Res.string.recipe_weight_decay), parseDouble(0.0, 10.0), Modifier.weight(1f), format = { Fmt.num(it, 4) })
            NumberField(recipe.warmupRounds, { onChange(recipe.copy(warmupRounds = it)) }, stringResource(Res.string.recipe_warmup), parseInt(0, 100_000), Modifier.weight(1f))
            NumberField(recipe.evalEveryRounds, { onChange(recipe.copy(evalEveryRounds = it)) }, stringResource(Res.string.recipe_eval_every), parseInt(1, 100_000), Modifier.weight(1f))
        }
        Spacer(Modifier.height(8.dp))
        FormRow(spacing = 10, modifier = Modifier.testTag("recipe-schedule-row")) {
            Select(stringResource(Res.string.recipe_schedule), listOf("constant", "cosine", "wsd"), scheduleKind(recipe.schedule), { k ->
                onChange(recipe.copy(schedule = when (k) { "constant" -> Schedule.Constant; "cosine" -> Schedule.Cosine; else -> Schedule.Wsd(0.2) }))
            }, { it }, Modifier.weight(1f), tag = "recipe-schedule")
            val wsd = recipe.schedule as? Schedule.Wsd
            if (wsd != null) NumberField(wsd.decayFraction, { onChange(recipe.copy(schedule = Schedule.Wsd(it))) }, stringResource(Res.string.recipe_decay_fraction), parseDouble(0.0, 1.0), Modifier.weight(1f).testTag("recipe-decay"))
            else Spacer(Modifier.weight(1f))
            Select(stringResource(Res.string.recipe_balance), Balance.entries, recipe.balance, { onChange(recipe.copy(balance = it)) }, {
                stringResource(if (it == Balance.Equal) Res.string.recipe_balance_equal else Res.string.recipe_balance_speed)
            }, Modifier.weight(1f))
            NumberField(recipe.minNodes, { onChange(recipe.copy(minNodes = it)) }, stringResource(Res.string.recipe_min_nodes), parseInt(1, 10_000), Modifier.weight(1f))
        }
        Spacer(Modifier.height(8.dp))
        Caption(stringResource(Res.string.recipe_outer))
        Spacer(Modifier.height(4.dp))
        FormRow(spacing = 10) {
            NumberField(recipe.outer.lr, { onChange(recipe.copy(outer = recipe.outer.copy(lr = it))) }, stringResource(Res.string.recipe_outer_lr), parseDouble(0.0, 10.0), Modifier.weight(1f))
            NumberField(recipe.outer.momentum, { onChange(recipe.copy(outer = recipe.outer.copy(momentum = it))) }, stringResource(Res.string.recipe_momentum), parseDouble(0.0, 0.999), Modifier.weight(1f))
            FieldSlot(Modifier.weight(1f)) { LabeledSwitch("Nesterov", recipe.outer.nesterov, { onChange(recipe.copy(outer = recipe.outer.copy(nesterov = it))) }, Modifier.fillMaxWidth()) }
            NumberField(recipe.roundTimeoutSecs, { onChange(recipe.copy(roundTimeoutSecs = it)) }, stringResource(Res.string.recipe_timeout), parseInt(1, 86_400), Modifier.weight(1f))
        }
        if (task == Task.CausalLm) return@Panel
        Spacer(Modifier.height(8.dp))
        FormRow(spacing = 10) {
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
                else -> Spacer(Modifier.weight(3f))
            }
        }
    }
}

/** What the best round is chosen by; a classifier also says which label it is looked at for. */
@Composable
private fun SelectionFields(selection: Selection, task: Task, onChange: (Selection) -> Unit) {
    val classifier = task == Task.Classifier
    FormRow(spacing = 10, modifier = Modifier.testTag("recipe-selection-row")) {
        Select(
            stringResource(Res.string.recipe_best_by), if (classifier) BestBy.entries else listOf(BestBy.Auto, BestBy.Loss), selection.bestBy,
            { onChange(selection.copy(bestBy = it)) }, { it.label() }, Modifier.weight(1f), tag = "recipe-best-by",
        )
        if (classifier) {
            Field(
                selection.positive.orEmpty(), { onChange(selection.copy(positive = it.ifEmpty { null })) }, stringResource(Res.string.recipe_positive),
                Modifier.weight(1f).testTag("recipe-positive"), isError = selection.bestBy == BestBy.TopK && selection.positive == null,
                supporting = stringResource(Res.string.recipe_positive_note),
            )
            NumberField(
                selection.topK, { onChange(selection.copy(topK = it)) }, stringResource(Res.string.recipe_top_k), parseInt(1, 100_000), Modifier.weight(1f).testTag("recipe-top-k"),
                supporting = stringResource(Res.string.recipe_top_k_note),
            )
        } else {
            Spacer(Modifier.weight(2f))
        }
    }
}

/** Language-model fields: sequence length, tokenizer and engine; precision and clipping in Expert. */
@Composable
private fun LmFields(recipe: Recipe, onChange: (Recipe) -> Unit, showAll: Boolean) {
    val lm = recipe.lm ?: LmParams(256)
    FormRow(spacing = 10, modifier = Modifier.testTag("recipe-lm-row")) {
        NumberField(lm.seqLen, { onChange(recipe.copy(lm = lm.copy(seqLen = it))) }, stringResource(Res.string.recipe_seq_len), parseInt(8, 1_048_576), Modifier.weight(1f).testTag("recipe-seq-len"))
        Select(
            stringResource(Res.string.recipe_tokenizer), tokenizerChoices(recipe.tokenizer.kind, TokenizerKind.entries), recipe.tokenizer.kind,
            { onChange(recipe.copy(tokenizer = recipe.tokenizer.copy(kind = it))) }, { it.label() }, Modifier.weight(1f), tag = "recipe-tokenizer",
        )
        NumberField(
            recipe.tokenizer.vocabSize, { onChange(recipe.copy(tokenizer = recipe.tokenizer.copy(vocabSize = it))) }, stringResource(Res.string.recipe_vocab_size),
            parseInt(16, 1_048_576), Modifier.weight(1f).testTag("recipe-vocab-size"), enabled = recipe.tokenizer.kind == TokenizerKind.ByteBpe,
        )
        Select(stringResource(Res.string.recipe_engine), EngineChoice.entries, recipe.engine, { onChange(recipe.copy(engine = it)) }, { it.label() }, Modifier.weight(1f), tag = "recipe-engine")
    }
    if (showAll) {
        Spacer(Modifier.height(8.dp))
        FormRow(spacing = 10) {
            Select(stringResource(Res.string.recipe_precision), Precision.entries, recipe.precision, { onChange(recipe.copy(precision = it)) }, { it.label() }, Modifier.weight(1f), tag = "recipe-precision")
            NumberField(recipe.gradClip, { onChange(recipe.copy(gradClip = it)) }, stringResource(Res.string.recipe_grad_clip), parseDouble(0.0, 1000.0), Modifier.weight(1f).testTag("recipe-grad-clip"))
            Spacer(Modifier.weight(2f))
        }
        if (recipe.precision != Precision.Fp32 && recipe.engine == EngineChoice.Native) {
            InfoNote(stringResource(Res.string.recipe_precision_native), color = Brand.Warn)
        }
    }
}

/** Engine, precision and clipping of the other tasks (Expert). */
@Composable
private fun EngineFields(recipe: Recipe, onChange: (Recipe) -> Unit) {
    FormRow(spacing = 10) {
        Select(stringResource(Res.string.recipe_engine), EngineChoice.entries, recipe.engine, { onChange(recipe.copy(engine = it)) }, { it.label() }, Modifier.weight(1f), tag = "recipe-engine")
        Select(stringResource(Res.string.recipe_precision), Precision.entries, recipe.precision, { onChange(recipe.copy(precision = it)) }, { it.label() }, Modifier.weight(1f))
        NumberField(recipe.gradClip, { onChange(recipe.copy(gradClip = it)) }, stringResource(Res.string.recipe_grad_clip), parseDouble(0.0, 1000.0), Modifier.weight(1f))
        Select(
            stringResource(Res.string.recipe_tokenizer), tokenizerChoices(recipe.tokenizer.kind, listOf(TokenizerKind.Word, TokenizerKind.Char)), recipe.tokenizer.kind,
            { onChange(recipe.copy(tokenizer = recipe.tokenizer.copy(kind = it))) }, { it.label() }, Modifier.weight(1f),
        )
    }
}

private fun scheduleKind(s: Schedule) = when (s) {
    Schedule.Constant -> "constant"
    Schedule.Cosine -> "cosine"
    is Schedule.Wsd -> "wsd"
}
