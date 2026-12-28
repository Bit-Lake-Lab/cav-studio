//! Runs (create, fork, promote, delete), their records, inference, export,
//! and the architecture catalog.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cav_studio_proto::{
    AnalyzeRequest, Architecture, ArchitectureRef, ArchitectureSpec, BaseRef, BestBy,
    CreateArchitecture, CreateRun, DatasetKind, Event, InferRequest, InferResponse, InputSpec,
    Layer, Member, MetricsPage, ParentRef, Promote, Recipe, Run, RunState, Task, TokenizerKind,
    TokenizerSpec, defaults,
};
use serde_json::json;

use crate::bases;
use crate::engine::{Lang, VocabRef, WarmSource};
use crate::error::{ApiErr, ApiResult};
use crate::state::{App, Counts, Phase, RunRt};
use crate::store::RunExtra;
use crate::util::{new_id, now_ms, write_atomic};

/// Raw metric points per page at most.
pub const METRICS_PAGE: u32 = 10_000;

/// The data a task trains on (a language model: text, or pairs to fine-tune).
pub fn dataset_kinds_for(task: Task) -> &'static [DatasetKind] {
    match task {
        Task::EmbeddingSgns => &[DatasetKind::Text],
        Task::EmbeddingContrastive => &[DatasetKind::Pairs],
        Task::Classifier => &[DatasetKind::Labeled],
        Task::CausalLm => &[DatasetKind::Text, DatasetKind::Pairs],
        _ => &[DatasetKind::Text],
    }
}

/// The smallest `max_len` of the spec's positional embeddings, if any.
fn positional_max_len(layers: &[Layer]) -> Option<u32> {
    layers
        .iter()
        .filter_map(|l| match l {
            Layer::PositionalEmbedding { max_len } => Some(*max_len),
            Layer::Residual { layers } | Layer::Repeat { layers, .. } => positional_max_len(layers),
            _ => None,
        })
        .min()
}

/// Largest vocabulary of a `byte_bpe` tokenizer.
pub const MAX_BPE_VOCAB: u32 = 1 << 20;

/// Checks a recipe and fills the task parameters it lacks with defaults.
pub fn validate_recipe(spec: &ArchitectureSpec, mut r: Recipe) -> Result<Recipe, String> {
    let task = spec.task;
    let d = defaults::recipe(task);
    if r.rounds == 0 || r.rounds > 1_000_000 {
        return Err("rounds must be between 1 and 1000000".into());
    }
    if r.inner_steps == 0 {
        return Err("inner_steps must be at least 1".into());
    }
    if r.global_batch == 0 {
        return Err("global_batch must be at least 1".into());
    }
    if !(r.inner_lr.is_finite() && r.inner_lr > 0.0) {
        return Err("inner_lr must be a positive number".into());
    }
    if !(r.outer.lr.is_finite() && r.outer.lr > 0.0) {
        return Err("outer.lr must be a positive number".into());
    }
    if !(0.0..1.0).contains(&r.outer.momentum) {
        return Err("outer.momentum must be in [0, 1)".into());
    }
    if !(r.weight_decay.is_finite() && r.weight_decay >= 0.0) {
        return Err("weight_decay must be zero or positive".into());
    }
    if let cav_studio_proto::Schedule::Wsd { decay_fraction } = r.schedule
        && !(0.0..=1.0).contains(&decay_fraction)
    {
        return Err("schedule.decay_fraction must be in [0, 1]".into());
    }
    if r.vocab.max_size < 2 {
        return Err("vocab.max_size must be at least 2".into());
    }
    if r.eval_every_rounds == 0 {
        r.eval_every_rounds = 1;
    }
    if r.round_timeout_secs == 0 {
        r.round_timeout_secs = d.round_timeout_secs;
    }
    if r.min_nodes == 0 {
        r.min_nodes = 1;
    }
    if task == Task::EmbeddingSgns && r.sgns.is_none() {
        r.sgns = d.sgns;
    }
    if task == Task::EmbeddingContrastive && r.contrastive.is_none() {
        r.contrastive = d.contrastive;
    }
    if !(r.grad_clip.is_finite() && r.grad_clip >= 0.0) {
        return Err("grad_clip must be zero or positive".into());
    }
    let a = &mut r.aggregation;
    if a.quorum == 0 {
        a.quorum = 1;
    }
    if let Some(w) = a.max_weight
        && !(w > 0.0 && w <= 1.0)
    {
        return Err("aggregation.max_weight must be in (0, 1]".into());
    }
    if !(a.max_distance_ratio.is_finite() && a.max_distance_ratio >= 0.0) {
        return Err("aggregation.max_distance_ratio must be zero or positive".into());
    }
    if let cav_studio_proto::CombineRule::TrimmedMean { trim } = a.rule
        && trim == 0
    {
        return Err("aggregation.rule.trim must be at least 1 (use mean otherwise)".into());
    }
    let s = &r.selection;
    let of_classifiers = matches!(s.best_by, BestBy::Accuracy | BestBy::F1 | BestBy::TopK);
    if of_classifiers && task != Task::Classifier {
        return Err("selection.best_by: accuracy, f1 and top_k are for classifiers".into());
    }
    if s.top_k == 0 {
        return Err("selection.top_k must be at least 1".into());
    }
    if s.best_by == BestBy::TopK && s.positive.is_none() {
        return Err(
            "selection.best_by top_k needs selection.positive, the label to look for".into(),
        );
    }
    if r.tokenizer.kind == TokenizerKind::ByteBpe
        && !(258..=MAX_BPE_VOCAB).contains(&r.tokenizer.vocab_size)
    {
        return Err(format!(
            "tokenizer.vocab_size must be between 258 and {MAX_BPE_VOCAB} for byte_bpe"
        ));
    }
    if task == Task::CausalLm {
        if r.lm.is_none() {
            r.lm = defaults::lm_recipe().lm;
        }
        let seq_len = r.lm.as_ref().map(|l| l.seq_len).unwrap_or(0);
        if seq_len < 2 {
            return Err("lm.seq_len must be at least 2".into());
        }
        if let Some(InputSpec::Tokens { max_len }) = spec.input
            && seq_len > max_len
        {
            return Err(format!(
                "lm.seq_len ({seq_len}) is longer than the input's max_len ({max_len})"
            ));
        }
        if let Some(max_len) = positional_max_len(&spec.layers)
            && seq_len > max_len
        {
            return Err(format!(
                "lm.seq_len ({seq_len}) is longer than the positional embedding ({max_len})"
            ));
        }
    }
    Ok(r)
}

/// The spec a run trains and the saved architecture it came from. A
/// template's spec is named with its title in `lang`, the language of the
/// request, as the catalog shows it.
pub fn resolve_architecture(
    app: &App,
    r: &ArchitectureRef,
    parent: Option<&ParentRef>,
    lang: Lang,
) -> ApiResult<(ArchitectureSpec, Option<String>)> {
    match r {
        ArchitectureRef::Saved { id } => {
            let a = app
                .lock()
                .store
                .get_architecture(id)?
                .ok_or_else(|| ApiErr::invalid(format!("unknown architecture {id}")))?;
            Ok((a.spec, Some(a.id)))
        }
        ArchitectureRef::Template { id } => app
            .engine
            .templates(lang)
            .into_iter()
            .find(|t| &t.id == id)
            .map(|t| (t.spec, None))
            .ok_or_else(|| ApiErr::invalid(format!("unknown template {id}"))),
        ArchitectureRef::Inline { spec } => Ok((spec.clone(), None)),
        ArchitectureRef::Pretrained { id, task, max_len } => {
            let base = bases::get(app, id)
                .map_err(|_| ApiErr::invalid(format!("unknown pretrained base {id}")))?;
            let spec = app
                .engine
                .base_spec(&base.specs, *task, *max_len)
                .map_err(|e| ApiErr::invalid(e.0))?;
            Ok((spec, None))
        }
        ArchitectureRef::Parent { task } => {
            let p = parent.ok_or_else(|| {
                ApiErr::invalid("the architecture of the parent needs a parent run")
            })?;
            let run = get(app, &p.run_id)
                .map_err(|_| ApiErr::invalid(format!("unknown parent run {}", p.run_id)))?;
            match task {
                Some(t) if *t != run.architecture.task => {
                    let spec = app
                        .engine
                        .spec_with_head(&run.architecture, *t)
                        .map_err(|e| ApiErr::invalid(e.0))?;
                    Ok((spec, None))
                }
                _ => Ok((run.architecture, run.architecture_id)),
            }
        }
    }
}

pub fn get(app: &App, id: &str) -> ApiResult<Run> {
    app.lock()
        .run_snapshot(id)?
        .map(|(r, _)| r)
        .ok_or_else(|| ApiErr::not_found(format!("run {id}")))
}

/// Where the first weights and the vocabulary of a run come from.
enum Start {
    Fresh,
    /// The checkpoint of a run of the same task, as it is.
    Fork {
        vocab: PathBuf,
        weights: PathBuf,
    },
    /// A model trained for something else.
    Warm {
        vocab: PathBuf,
        weights: PathBuf,
        spec: ArchitectureSpec,
        labels: Vec<String>,
        reuse_head: bool,
    },
}

/// Whether a version's held-out split (the whole of it, when nothing is held
/// out) has a record with this label and a list to rank it in.
fn has_lists(jsonl: &[u8], label: &str) -> bool {
    let mut any_held = false;
    let mut in_training = false;
    for line in jsonl.split(|b| *b == b'\n') {
        let Ok(v) = serde_json::from_slice::<serde_json::Value>(line) else {
            continue;
        };
        let held = v["h"].as_bool().unwrap_or(false);
        any_held |= held;
        let r = &v["r"];
        if r["label"] == label && (r["query"].is_string() || r["group"].is_string()) {
            if held {
                return true;
            }
            in_training = true;
        }
    }
    in_training && !any_held
}

pub async fn create(app: &Arc<App>, req: CreateRun, lang: Lang) -> ApiResult<Run> {
    let name = req.name.trim().to_string();
    if name.is_empty() {
        return Err(ApiErr::invalid("the run needs a name"));
    }
    let (version, dataset_id, kind) = app
        .lock()
        .store
        .find_version(&req.dataset_version)?
        .ok_or_else(|| {
            ApiErr::invalid(format!("unknown dataset version {}", req.dataset_version))
        })?;
    let (spec, architecture_id) =
        resolve_architecture(app, &req.architecture, req.parent.as_ref(), lang)?;
    let kinds = dataset_kinds_for(spec.task);
    if !kinds.contains(&kind) {
        return Err(ApiErr::invalid(
            format!(
                "a {:?} model trains on {:?} data, but this dataset is {:?}",
                spec.task, kinds, kind
            )
            .to_lowercase(),
        ));
    }
    let mut recipe = validate_recipe(&spec, req.recipe.clone()).map_err(ApiErr::invalid)?;
    {
        let g = app.lock();
        for n in &req.nodes.ids {
            match g.nodes.get(n) {
                None => return Err(ApiErr::invalid(format!("unknown node {n}"))),
                Some(rt) if rt.revoked => {
                    return Err(ApiErr::invalid(format!("node {n} is revoked")));
                }
                _ => {}
            }
        }
    }
    let id = new_id("run");
    let data = crate::data::load(app, &version.id)?;

    // Vocabulary and initial weights: built, or taken from a pretrained base
    // or from the parent checkpoint.
    let base = match &req.architecture {
        ArchitectureRef::Pretrained { .. } if req.parent.is_some() => {
            return Err(ApiErr::invalid(
                "a run starts from a pretrained base or from a parent run, not both",
            ));
        }
        ArchitectureRef::Pretrained { id, .. } => Some(bases::get(app, id)?),
        _ => None,
    };
    let start = match &req.parent {
        Some(p) => {
            let parent = get(app, &p.run_id)
                .map_err(|_| ApiErr::invalid(format!("unknown parent run {}", p.run_id)))?;
            let has = app.lock().store.has_checkpoint(&p.run_id, p.round)?;
            let ckpt_path = app.paths.checkpoint(&p.run_id, p.round);
            if !has || !ckpt_path.exists() {
                return Err(ApiErr::invalid(format!(
                    "run {} has no checkpoint of round {}",
                    p.run_id, p.round
                )));
            }
            let (vocab, weights) = (app.paths.vocab(&p.run_id), ckpt_path);
            if p.reset_head {
                if !matches!(spec.task, Task::Classifier | Task::EmbeddingContrastive) {
                    return Err(ApiErr::invalid(
                        "parent.reset_head is for classifiers and sentence encoders",
                    ));
                }
                Start::Warm {
                    vocab,
                    weights,
                    spec: parent.architecture,
                    labels: Vec::new(),
                    reuse_head: false,
                }
            } else if parent.architecture.task != spec.task {
                return Err(ApiErr::invalid(
                    "a fork keeps the task of its parent (parent.reset_head starts a new head for another one)",
                ));
            } else {
                Start::Fork { vocab, weights }
            }
        }
        None => match &base {
            Some(b) => Start::Warm {
                vocab: app.paths.base_vocab(&b.id),
                weights: app.paths.base_weights(&b.id),
                spec: b.specs[0].clone(),
                labels: b.labels.clone(),
                reuse_head: true,
            },
            None => Start::Fresh,
        },
    };
    let engine = app.engine.clone();
    let spec2 = spec.clone();
    let recipe2 = recipe.clone();
    let prepared = tokio::task::spawn_blocking(move || -> Result<_, String> {
        let read = |p: &Path| std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()));
        let vocab = match &start {
            Start::Fork { vocab, .. } => engine.vocab_parse(&read(vocab)?).map_err(|e| e.0)?,
            Start::Warm { vocab, .. } => engine
                .vocab_retarget(&read(vocab)?, &data.view(), spec2.task)
                .map_err(|e| e.0)?,
            Start::Fresh => engine
                .vocab_build(spec2.task, &data.view(), &recipe2.tokenizer, &recipe2.vocab)
                .map_err(|e| e.0)?,
        };
        let num_labels = (spec2.task == Task::Classifier).then_some(vocab.labels.len() as u32);
        if num_labels.is_some_and(|n| n < 2) {
            return Err("a classifier needs at least 2 labels in the training split".into());
        }
        if let (Task::Classifier, Some(p)) = (spec2.task, &recipe2.selection.positive) {
            if !vocab.labels.contains(p) {
                return Err(format!(
                    "selection.positive: the training split has no label {p:?}"
                ));
            }
            if recipe2.selection.best_by == BestBy::TopK && !has_lists(data.view().jsonl, p) {
                return Err(format!(
                    "selection.best_by top_k: no held-out record labeled {p:?} has a \"query\" or a \"group\" to be ranked in"
                ));
            }
        }
        let analysis = engine.analyze(
            &AnalyzeRequest {
                spec: spec2.clone(),
                vocab_size: vocab.size,
                num_labels,
                recipe: Some(recipe2.clone()),
            },
            Lang::En,
        );
        if !analysis.valid {
            return Err(format!(
                "invalid architecture: {}",
                analysis.errors.join("; ")
            ));
        }
        crate::engines::check_choice(recipe2.engine, &analysis.trainable_with)?;
        let vref = VocabRef {
            id: &vocab.id,
            json: &vocab.json,
        };
        let fresh = match &start {
            Start::Warm {
                weights,
                spec,
                labels,
                reuse_head,
                ..
            } => {
                let source = WarmSource {
                    spec,
                    weights: &read(weights)?,
                    labels,
                    reuse_head: *reuse_head,
                };
                engine.warm_start(&source, &spec2, &vref, num_labels, recipe2.seed)
            }
            _ => engine.init_weights(&spec2, &vref, num_labels, recipe2.seed),
        }
        .map_err(|e| e.0)?;
        let signature = engine.weights_signature(&fresh).map_err(|e| e.0)?;
        let initial = match &start {
            Start::Fork { weights, .. } => {
                let ckpt = read(weights)?;
                let parent_sig = engine.weights_signature(&ckpt).map_err(|e| e.0)?;
                if parent_sig != signature {
                    return Err("the architecture does not have the parent's shapes".into());
                }
                ckpt
            }
            _ => fresh,
        };
        Ok((
            vocab,
            num_labels,
            analysis.params,
            signature,
            initial,
            analysis.trainable_with,
        ))
    })
    .await?
    .map_err(ApiErr::invalid)?;
    let (vocab, num_labels, params, signature, initial, trainable_with) = prepared;

    if vocab.kind == TokenizerKind::Pretrained {
        // What the run uses, whatever the request said.
        recipe.tokenizer = TokenizerSpec {
            kind: vocab.kind,
            vocab_size: vocab.size,
        };
    }
    write_atomic(&app.paths.vocab(&id), &vocab.json)?;
    write_atomic(&app.paths.checkpoint(&id, 0), &initial)?;
    let now = now_ms();
    let queued_members: Vec<Member> = {
        let mut ids = req.nodes.ids.clone();
        ids.dedup();
        ids.into_iter()
            .map(|node_id| Member {
                node_id,
                joined_round: 1,
                left_round: None,
                pending: None,
            })
            .collect()
    };
    let run = Run {
        id: id.clone(),
        name,
        state: RunState::Queued,
        created_at: now,
        started_at: None,
        finished_at: None,
        dataset_version: version.id.clone(),
        architecture: spec,
        architecture_id,
        recipe,
        members: queued_members,
        round: 0,
        parent: req.parent.clone(),
        base: base.map(|b| BaseRef {
            id: b.id,
            name: b.name,
        }),
        hypothesis: req.hypothesis.clone(),
        champion: None,
        best: None,
        last_eval: None,
        vocab_size: Some(vocab.size),
        params: Some(params),
        error: None,
    };
    let extra = RunExtra {
        kind,
        vocab_id: vocab.id,
        num_labels,
        signature,
        failed_attempts: 0,
        auto: req.nodes.ids.is_empty() && req.nodes.auto,
        max_nodes: req.nodes.max,
        dataset_id: Some(dataset_id),
        trainable_with: Some(trainable_with),
    };
    {
        let mut g = app.lock();
        let ckpt = cav_studio_proto::Checkpoint {
            round: 0,
            created_at: now,
            bytes: initial.len() as u64,
            eval: None,
        };
        g.store.transaction(|s| {
            s.save_run(&run, &extra, now)?;
            s.insert_checkpoint(&id, &ckpt, crate::store::NO_SCORE)
        })?;
        g.runs.insert(id.clone(), RunRt::new(run.clone(), extra));
        g.emit_run(&app.events, &id);
        g.activity(
            &app.events,
            "run_created",
            Some((&id, &run.name)),
            None,
            json!({"task": run.architecture.task, "dataset_version": run.dataset_version,
                   "parent": run.parent, "params": run.params}),
        );
    }
    Counts::add(&app.counts.runs);
    tracing::info!(run = %id, "run created");
    app.wake.notify_one();
    Ok(run)
}

pub fn delete(app: &App, id: &str) -> ApiResult<()> {
    let mut g = app.lock();
    match g.runs.get(id) {
        Some(rt) => {
            if rt.run.state == RunState::Running || matches!(rt.phase, Phase::Closing(_)) {
                return Err(ApiErr::conflict("the run is running; stop it first"));
            }
        }
        None => {
            if g.store.load_run(id)?.is_none() {
                return Err(ApiErr::not_found(format!("run {id}")));
            }
        }
    }
    g.store.transaction(|s| s.delete_run(id))?;
    g.runs.remove(id);
    drop(g);
    Counts::sub(&app.counts.runs);
    let _ = std::fs::remove_dir_all(app.paths.run_dir(id));
    Ok(())
}

pub fn metrics(
    app: &App,
    id: &str,
    since: u64,
    names: &[String],
    node: Option<&str>,
    limit: u32,
) -> ApiResult<MetricsPage> {
    let known = app.lock().runs.contains_key(id);
    let conn = app.read();
    if !known && !crate::store::run_exists(&conn, id)? {
        return Err(ApiErr::not_found(format!("run {id}")));
    }
    let points =
        crate::store::query_metrics(&conn, id, since, names, node, limit.clamp(1, METRICS_PAGE))?;
    let next_seq = points.last().map(|p| p.seq).unwrap_or(since);
    Ok(MetricsPage { points, next_seq })
}

pub fn promote(app: &App, id: &str, req: Promote) -> ApiResult<Run> {
    let mut g = app.lock();
    let (run, extra) = g
        .run_snapshot(id)?
        .ok_or_else(|| ApiErr::not_found(format!("run {id}")))?;
    let round = req
        .round
        .or(run.best.as_ref().map(|b| b.round))
        .ok_or_else(|| ApiErr::invalid("no evaluated round to promote yet"))?;
    if !g.store.has_checkpoint(id, round)? {
        return Err(ApiErr::invalid(format!("round {round} has no checkpoint")));
    }
    let run = if let Some(rt) = g.runs.get_mut(id) {
        rt.run.champion = Some(round);
        g.save_run(&app.events, id);
        g.emit_run(&app.events, id);
        g.runs[id].run.clone()
    } else {
        let mut run = run;
        run.champion = Some(round);
        g.store.save_run(&run, &extra, now_ms())?;
        app.events.send(Event::RunUpdated { run: run.clone() });
        run
    };
    g.activity(
        &app.events,
        "promoted",
        Some((id, &run.name)),
        None,
        json!({"round": round}),
    );
    Ok(run)
}

/// The round served by inference and export: the asked one, else the
/// champion, else the latest checkpoint.
fn pick_round(app: &App, id: &str, asked: Option<u32>) -> ApiResult<(Run, RunExtra, u32)> {
    let g = app.lock();
    let (run, extra) = g
        .run_snapshot(id)?
        .ok_or_else(|| ApiErr::not_found(format!("run {id}")))?;
    let round = match asked.or(run.champion) {
        Some(r) => r,
        None => g
            .store
            .latest_checkpoint(id)?
            .ok_or_else(|| ApiErr::not_found("the run has no checkpoint"))?,
    };
    if !g.store.has_checkpoint(id, round)? {
        return Err(ApiErr::not_found(format!(
            "round {round} has no checkpoint"
        )));
    }
    Ok((run, extra, round))
}

pub async fn infer(app: &Arc<App>, id: &str, req: InferRequest) -> ApiResult<InferResponse> {
    let (run, extra, round) = pick_round(app, id, req.round)?;
    let app2 = app.clone();
    tokio::task::spawn_blocking(move || {
        let data = crate::data::load(&app2, &run.dataset_version)?;
        let vocab = std::fs::read(app2.paths.vocab(&run.id))?;
        let weights = std::fs::read(app2.paths.checkpoint(&run.id, round))?;
        let vref = VocabRef {
            id: &extra.vocab_id,
            json: &vocab,
        };
        app2.engine
            .infer(
                &run.architecture,
                &run.recipe,
                &vref,
                &data.view(),
                &weights,
                &req.op,
                round,
            )
            .map_err(|e| ApiErr::invalid(e.0))
    })
    .await?
}

/// Zip of a checkpoint: weights, vocabulary, architecture, recipe and, for
/// word embeddings, `embeddings.tsv` + `metadata.tsv` (TensorBoard projector).
pub async fn export(app: &Arc<App>, id: &str, asked: Option<u32>) -> ApiResult<(u32, Vec<u8>)> {
    let (run, extra, round) = pick_round(app, id, asked)?;
    let app2 = app.clone();
    tokio::task::spawn_blocking(move || -> ApiResult<(u32, Vec<u8>)> {
        let vocab = std::fs::read(app2.paths.vocab(&run.id))?;
        let weights = std::fs::read(app2.paths.checkpoint(&run.id, round))?;
        let vref = VocabRef {
            id: &extra.vocab_id,
            json: &vocab,
        };
        let categories = crate::data::load(&app2, &run.dataset_version)
            .map(|d| d.categories.clone())
            .unwrap_or_default();
        let tsv = app2
            .engine
            .embeddings_tsv(&run.architecture, &vref, &categories, &weights)
            .map_err(|e| ApiErr::internal(e.0))?;
        let tokenizer = app2
            .engine
            .tokenizer_json(&vref)
            .map_err(|e| ApiErr::internal(e.0))?;
        let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        let mut files: Vec<(&str, Vec<u8>)> = vec![
            ("model.safetensors", weights),
            ("vocab.json", vocab),
            (
                "architecture.json",
                serde_json::to_vec_pretty(&run.architecture)?,
            ),
            ("recipe.json", serde_json::to_vec_pretty(&run.recipe)?),
        ];
        if let Some(t) = tokenizer {
            files.push(("tokenizer.json", t));
        }
        if let Some((emb, meta)) = tsv {
            files.push(("embeddings.tsv", emb.into_bytes()));
            files.push(("metadata.tsv", meta.into_bytes()));
        }
        for (name, bytes) in files {
            zip.start_file(name, opts)
                .map_err(|e| ApiErr::internal(e.to_string()))?;
            zip.write_all(&bytes)?;
        }
        let cursor = zip.finish().map_err(|e| ApiErr::internal(e.to_string()))?;
        Ok((round, cursor.into_inner()))
    })
    .await?
}

// ───────────────────────────── architectures ─────────────────────────────

/// Vocabulary size of the analyses that check saved architectures.
pub const NOMINAL_VOCAB: u32 = 1000;

/// Validates a spec with a nominal vocabulary (and 2 labels for
/// classifiers); answers its parameter count.
pub fn check_spec(app: &App, spec: &ArchitectureSpec, vocab_size: u32) -> ApiResult<u64> {
    if !matches!(spec.schema, 1 | 2) {
        return Err(ApiErr::invalid("schema must be 1 or 2"));
    }
    let analysis = app.engine.analyze(
        &AnalyzeRequest {
            spec: spec.clone(),
            vocab_size,
            num_labels: (spec.task == Task::Classifier).then_some(2),
            recipe: None,
        },
        Lang::En,
    );
    if !analysis.valid {
        return Err(ApiErr::invalid(format!(
            "invalid architecture: {}",
            analysis.errors.join("; ")
        )));
    }
    Ok(analysis.params)
}

/// The vocabulary an architecture's parameters are counted at: its
/// template's reference vocabulary, else [`NOMINAL_VOCAB`].
pub fn params_vocab(app: &App, source: &str) -> u32 {
    source
        .strip_prefix("template:")
        .and_then(|id| {
            app.engine
                .templates(Lang::En)
                .into_iter()
                .find(|t| t.id == id)
        })
        .map(|t| t.reference_vocab)
        .filter(|v| *v > 0)
        .unwrap_or(NOMINAL_VOCAB)
}

pub fn create_architecture(app: &App, req: CreateArchitecture) -> ApiResult<Architecture> {
    let name = req.name.trim().to_string();
    if name.is_empty() {
        return Err(ApiErr::invalid("the architecture needs a name"));
    }
    let source = req
        .source
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "user".into());
    let params = check_spec(app, &req.spec, params_vocab(app, &source))?;
    let a = Architecture {
        id: new_id("ar"),
        name,
        spec: req.spec,
        created_at: now_ms(),
        source,
        params: Some(params),
    };
    app.lock().store.insert_architecture(&a)?;
    Counts::add(&app.counts.architectures);
    Ok(a)
}

pub fn delete_architecture(app: &App, id: &str) -> ApiResult<()> {
    if !app.lock().store.delete_architecture(id)? {
        return Err(ApiErr::not_found(format!("architecture {id}")));
    }
    Counts::sub(&app.counts.architectures);
    Ok(())
}

/// Counts the parameters of architectures saved by the v1 control, which
/// did not (at most 10 000 per start).
pub fn backfill_params(app: &App) {
    let missing = match app.lock().store.architectures_without_params() {
        Ok(m) => m,
        Err(e) => {
            tracing::error!("reading architectures: {e}");
            return;
        }
    };
    for mut a in missing {
        let vocab = params_vocab(app, &a.source);
        let Ok(params) = check_spec(app, &a.spec, vocab) else {
            continue;
        };
        if params == 0 {
            continue;
        }
        a.params = Some(params);
        if let Err(e) = app.lock().store.set_architecture_params(&a) {
            tracing::error!(architecture = %a.id, "saving params: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Config;
    use crate::engine_real::RealEngine;

    /// A run made from a template names its architecture with the
    /// template's title in the request's language, as the catalog does;
    /// saved and inline architectures keep their own names.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_template_run_is_named_in_the_language_of_the_request() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = Config::new(dir.path().join("control"), "127.0.0.1:0".parse().unwrap());
        let control = crate::start(cfg, Arc::new(RealEngine::default()))
            .await
            .unwrap();
        let app = &control.app;
        let template = ArchitectureRef::Template {
            id: "llama-tiny".into(),
        };
        let (es, saved_id) = resolve_architecture(app, &template, None, Lang::Es).unwrap();
        assert_eq!(es.name, "Llama mini");
        assert_eq!(saved_id, None);
        let (en, _) = resolve_architecture(app, &template, None, Lang::En).unwrap();
        assert_eq!(en.name, "Llama tiny");
        assert_eq!(es.layers, en.layers, "only the name changes");

        let mut spec = en.clone();
        spec.name = "my llama".into();
        let saved = create_architecture(
            app,
            CreateArchitecture {
                name: "mine".into(),
                spec: spec.clone(),
                source: None,
            },
        )
        .unwrap();
        let (from_saved, id) = resolve_architecture(
            app,
            &ArchitectureRef::Saved {
                id: saved.id.clone(),
            },
            None,
            Lang::Es,
        )
        .unwrap();
        assert_eq!(from_saved.name, "my llama");
        assert_eq!(id, Some(saved.id));
        let (inline, id) =
            resolve_architecture(app, &ArchitectureRef::Inline { spec }, None, Lang::Es).unwrap();
        assert_eq!(inline.name, "my llama");
        assert_eq!(id, None);
    }
}
