//! [`Engine`] on `cav-studio-engine`: the adapter the control uses.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Arc, Mutex};

use cav_studio_engine as eng;
use cav_studio_engine::Tokenizer;
use cav_studio_engine::data::DatasetContent;
use cav_studio_engine::model::Weights;
use cav_studio_engine::outer::OuterState;
use cav_studio_proto::{
    Aggregation, Analysis, AnalyzeRequest, ArchitectureSpec, DatasetKind, DatasetOp, DatasetSource,
    EvalReport, InferOp, InferResponse, OuterOptimizer, Recipe, Task, Template, TokenizerSpec,
    VocabParams,
};

use crate::engine::{
    DatasetRef, Engine, EngineError, EngineResult, ImportedBase, JoinedStep, Lang, Materialized,
    MemberResult, MemberVerdict, OuterStep, VocabInfo, VocabRef, WarmSource,
};

/// Parsed datasets and vocabularies kept between calls (evaluation every
/// round, inference), by content id.
#[derive(Default)]
pub struct RealEngine {
    datasets: Mutex<HashMap<String, Arc<DatasetContent>>>,
    vocabs: Mutex<HashMap<String, Arc<Tokenizer>>>,
}

const CACHE_ENTRIES: usize = 8;

fn e(err: eng::Error) -> EngineError {
    EngineError(err.to_string())
}

fn lang(l: Lang) -> eng::Lang {
    match l {
        Lang::En => eng::Lang::En,
        Lang::Es => eng::Lang::Es,
    }
}

fn materialize(c: &DatasetContent) -> Materialized {
    Materialized {
        version_id: eng::data::version_id(c),
        jsonl: eng::data::to_jsonl(c),
        categories: c.categories.clone(),
        stats: eng::data::stats(c),
    }
}

fn weights(bytes: &[u8]) -> EngineResult<Weights> {
    Weights::from_safetensors(bytes).map_err(e)
}

fn cached<T>(
    map: &Mutex<HashMap<String, Arc<T>>>,
    id: &str,
    make: impl FnOnce() -> EngineResult<T>,
) -> EngineResult<Arc<T>> {
    if let Some(v) = map.lock().unwrap_or_else(|p| p.into_inner()).get(id) {
        return Ok(v.clone());
    }
    let v = Arc::new(make()?);
    let mut m = map.lock().unwrap_or_else(|p| p.into_inner());
    if m.len() >= CACHE_ENTRIES {
        m.clear();
    }
    m.insert(id.to_string(), v.clone());
    Ok(v)
}

impl RealEngine {
    fn content(&self, d: &DatasetRef) -> EngineResult<Arc<DatasetContent>> {
        cached(&self.datasets, d.id, || {
            let mut c = eng::data::from_jsonl(d.kind, d.jsonl).map_err(e)?;
            c.categories = d.categories.clone();
            Ok(c)
        })
    }

    fn vocab(&self, v: &VocabRef) -> EngineResult<Arc<Tokenizer>> {
        cached(&self.vocabs, v.id, || {
            Tokenizer::from_json(v.json).map_err(e)
        })
    }
}

fn info(v: &Tokenizer) -> VocabInfo {
    VocabInfo {
        json: v.to_json(),
        id: v.id(),
        size: v.len() as u32,
        kind: v.kind(),
        labels: v.labels().to_vec(),
    }
}

impl Engine for RealEngine {
    fn templates(&self, l: Lang) -> Vec<Template> {
        eng::templates::all(lang(l))
    }

    fn analyze(&self, req: &AnalyzeRequest, l: Lang) -> Analysis {
        eng::analyze::analyze(req, lang(l))
    }

    fn dataset_from_source(
        &self,
        kind: DatasetKind,
        source: &DatasetSource,
        holdout_fraction: f64,
        seed: u64,
    ) -> EngineResult<Materialized> {
        let c = eng::data::from_source(kind, source, holdout_fraction, seed).map_err(e)?;
        if c.records.is_empty() {
            return Err(EngineError("the dataset has no records".into()));
        }
        Ok(materialize(&c))
    }

    fn dataset_apply(&self, base: &DatasetRef, ops: &[DatasetOp]) -> EngineResult<Materialized> {
        let c = self.content(base)?;
        let out = eng::data::apply(&c, ops).map_err(e)?;
        if out.records.is_empty() {
            return Err(EngineError("no records left".into()));
        }
        Ok(materialize(&out))
    }

    fn vocab_build(
        &self,
        task: Task,
        data: &DatasetRef,
        tokenizer: &TokenizerSpec,
        params: &VocabParams,
    ) -> EngineResult<VocabInfo> {
        let c = self.content(data)?;
        Ok(info(
            &Tokenizer::build(&c, tokenizer, params, task).map_err(e)?,
        ))
    }

    fn vocab_parse(&self, json: &[u8]) -> EngineResult<VocabInfo> {
        Ok(info(&Tokenizer::from_json(json).map_err(e)?))
    }

    fn import_base(&self, dir: &Path, name: &str) -> EngineResult<ImportedBase> {
        let m = eng::pretrained::import(dir, name).map_err(e)?;
        Ok(ImportedBase {
            model_type: m.model_type,
            specs: m.specs,
            vocab: m.tokenizer.to_json(),
            vocab_size: m.tokenizer.len() as u32,
            params: m.weights.param_count(),
            weights: m.weights.to_safetensors(),
            max_len: m.max_len,
            labels: m.labels,
        })
    }

    fn base_spec(
        &self,
        specs: &[ArchitectureSpec],
        task: Option<Task>,
        max_len: Option<u32>,
    ) -> EngineResult<ArchitectureSpec> {
        eng::pretrained::spec_for(specs, task, max_len).map_err(e)
    }

    fn spec_with_head(
        &self,
        parent: &ArchitectureSpec,
        task: Task,
    ) -> EngineResult<ArchitectureSpec> {
        eng::pretrained::spec_with_head(parent, task).map_err(e)
    }

    fn vocab_retarget(
        &self,
        json: &[u8],
        data: &DatasetRef,
        task: Task,
    ) -> EngineResult<VocabInfo> {
        let tok = Tokenizer::from_json(json).map_err(e)?;
        Ok(info(&tok.retarget(&*self.content(data)?, task)))
    }

    fn warm_start(
        &self,
        source: &WarmSource,
        spec: &ArchitectureSpec,
        vocab: &VocabRef,
        num_labels: Option<u32>,
        seed: u64,
    ) -> EngineResult<Vec<u8>> {
        let w = weights(source.weights)?;
        let from = eng::pretrained::Source {
            spec: source.spec,
            weights: &w,
            labels: source.labels,
            reuse_head: source.reuse_head,
        };
        let v = self.vocab(vocab)?;
        Ok(
            eng::pretrained::warm_start(&from, spec, &v, num_labels, seed)
                .map_err(e)?
                .to_safetensors(),
        )
    }

    fn tokenizer_json(&self, vocab: &VocabRef) -> EngineResult<Option<Vec<u8>>> {
        Ok(match &*self.vocab(vocab)? {
            Tokenizer::Pretrained(p) => Some(p.tokenizer_json().as_bytes().to_vec()),
            _ => None,
        })
    }

    fn init_weights(
        &self,
        spec: &ArchitectureSpec,
        vocab: &VocabRef,
        num_labels: Option<u32>,
        seed: u64,
    ) -> EngineResult<Vec<u8>> {
        let v = self.vocab(vocab)?;
        Ok(eng::model::init(spec, &v, num_labels, seed)
            .map_err(e)?
            .to_safetensors())
    }

    fn weights_signature(&self, bytes: &[u8]) -> EngineResult<String> {
        let w = weights(bytes)?;
        if !w.all_finite() {
            return Err(EngineError(
                "the weights hold a value that is not finite".into(),
            ));
        }
        let mut parts: Vec<String> = w
            .iter()
            .map(|(n, shape, _)| format!("{n}{shape:?}"))
            .collect();
        parts.sort();
        Ok(parts.join(";"))
    }

    fn work_seed(&self, recipe_seed: u64, round: u32, shard: u32) -> u64 {
        eng::train::work_seed(recipe_seed, round, shard)
    }

    fn inner_lr(&self, recipe: &Recipe, round: u32) -> f64 {
        eng::schedule::inner_lr(recipe, round)
    }

    fn outer_step(
        &self,
        global: &[u8],
        results: &[(&[u8], f64)],
        opt: &OuterOptimizer,
        state: Option<&[u8]>,
    ) -> EngineResult<OuterStep> {
        let g = weights(global)?;
        let rs: Vec<(Weights, f64)> = results
            .iter()
            .map(|(b, w)| Ok((weights(b)?, *w)))
            .collect::<EngineResult<_>>()?;
        let mut st = match state {
            Some(b) => OuterState::from_bytes(b).map_err(e)?,
            None => OuterState::new(),
        };
        let (next, norm) = eng::outer::step(&g, &rs, opt, &mut st).map_err(e)?;
        Ok(OuterStep {
            weights: next.to_safetensors(),
            state: st.to_bytes(),
            update_norm: norm,
        })
    }

    fn join_step(
        &self,
        global: &[u8],
        results: &[MemberResult],
        agg: &Aggregation,
        opt: &OuterOptimizer,
        state: Option<&[u8]>,
    ) -> EngineResult<JoinedStep> {
        let g = weights(global)?;
        // A result that does not parse is left out like one of another
        // shape: an empty set of tensors is never the model's.
        let members = results
            .iter()
            .map(|r| eng::aggregate::Member {
                id: r.node_id.to_string(),
                weights: weights(r.weights).unwrap_or_default(),
                examples: r.examples,
            })
            .collect();
        let joined = eng::aggregate::join(&g, members, agg).map_err(e)?;
        let verdicts = joined
            .verdicts
            .iter()
            .map(|v| MemberVerdict {
                node_id: v.id.clone(),
                weight: v.weight,
                drift: v.drift,
                rejected: v.rejected,
            })
            .collect();
        if !joined.published() {
            return Ok(JoinedStep {
                step: None,
                verdicts,
            });
        }
        let mut st = match state {
            Some(b) => OuterState::from_bytes(b).map_err(e)?,
            None => OuterState::new(),
        };
        let (next, norm) = eng::outer::step(&g, &joined.results, opt, &mut st).map_err(e)?;
        Ok(JoinedStep {
            step: Some(OuterStep {
                weights: next.to_safetensors(),
                state: st.to_bytes(),
                update_norm: norm,
            }),
            verdicts,
        })
    }

    fn evaluate(
        &self,
        spec: &ArchitectureSpec,
        recipe: &Recipe,
        vocab: &VocabRef,
        data: &DatasetRef,
        w: &[u8],
        round: u32,
    ) -> EngineResult<EvalReport> {
        let (v, c) = (self.vocab(vocab)?, self.content(data)?);
        eng::eval::evaluate(spec, recipe, &v, &c, &weights(w)?, round).map_err(e)
    }

    fn infer(
        &self,
        spec: &ArchitectureSpec,
        recipe: &Recipe,
        vocab: &VocabRef,
        data: &DatasetRef,
        w: &[u8],
        op: &InferOp,
        round: u32,
    ) -> EngineResult<InferResponse> {
        let (v, c) = (self.vocab(vocab)?, self.content(data)?);
        // A language model reads no further back than the windows it was
        // trained on.
        let context = recipe.lm.as_ref().map(|lm| lm.seq_len as usize);
        eng::infer::infer_with(spec, &v, &c, &weights(w)?, op, round, context).map_err(e)
    }

    fn embeddings_tsv(
        &self,
        spec: &ArchitectureSpec,
        vocab: &VocabRef,
        categories: &BTreeMap<String, String>,
        w: &[u8],
    ) -> EngineResult<Option<(String, String)>> {
        if spec.task != Task::EmbeddingSgns {
            return Ok(None);
        }
        let v = self.vocab(vocab)?;
        eng::model::export_tsv(&v, &weights(w)?, categories)
            .map(Some)
            .map_err(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_studio_proto::defaults;

    #[test]
    fn a_dataset_round_trips_through_the_adapter() {
        let e = RealEngine::default();
        let src = DatasetSource::Synthetic {
            generator: "semantic_toy".into(),
            records: 300,
            seed: 3,
        };
        let m = e
            .dataset_from_source(DatasetKind::Text, &src, 0.1, 3)
            .unwrap();
        assert!(m.version_id.starts_with("v_"));
        assert!(!m.categories.is_empty());
        assert!(m.stats.holdout_records > 0);
        let d = DatasetRef {
            id: &m.version_id,
            kind: DatasetKind::Text,
            jsonl: &m.jsonl,
            categories: &m.categories,
        };
        let shuffled = e
            .dataset_apply(&d, &[DatasetOp::Shuffle { seed: 1 }])
            .unwrap();
        assert_ne!(shuffled.version_id, m.version_id);
        let recipe = defaults::recipe(Task::EmbeddingSgns);
        let vocab = e
            .vocab_build(Task::EmbeddingSgns, &d, &recipe.tokenizer, &recipe.vocab)
            .unwrap();
        assert!(vocab.size > 10);
        let spec = eng::templates::all(eng::Lang::En)
            .into_iter()
            .find(|t| t.id == "word2vec")
            .unwrap()
            .spec;
        let vref = VocabRef {
            id: &vocab.id,
            json: &vocab.json,
        };
        let w = e.init_weights(&spec, &vref, None, 1).unwrap();
        let sig = e.weights_signature(&w).unwrap();
        assert!(sig.contains("embedding.weight"));
        // One member, lr 1, no momentum: the outer step lands on its weights.
        let opt = OuterOptimizer {
            lr: 1.0,
            momentum: 0.0,
            nesterov: false,
        };
        let step = e.outer_step(&w, &[(&w, 1.0)], &opt, None).unwrap();
        assert_eq!(step.update_norm, 0.0);
        let report = e
            .evaluate(&spec, &recipe, &vref, &d, &step.weights, 1)
            .unwrap();
        assert!(report.neighbor_accuracy.is_some());
        let (emb, meta) = e
            .embeddings_tsv(&spec, &vref, &m.categories, &w)
            .unwrap()
            .unwrap();
        assert_eq!(
            emb.lines().count() + 1,
            vocab.size as usize,
            "<unk> is left out"
        );
        assert!(meta.starts_with("word\tgroup\n"));
    }
}
