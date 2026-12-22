//! The only door from the control to the training engine.
//!
//! Every engine call of the control goes through [`Engine`], so the
//! coordinator can be tested with a toy model ([`crate::toy::ToyEngine`]) and
//! the real engine ([`crate::engine_real`]) is wired in one place. Blobs cross
//! this boundary as bytes in their wire formats: datasets as the agent JSONL
//! (`{"r": record, "h": holdout}` per line), vocabularies as engine JSON,
//! weights and the outer optimizer state as safetensors.

use std::collections::BTreeMap;
use std::sync::Arc;

use cav_studio_proto::{
    Aggregation, Analysis, AnalyzeRequest, ArchitectureSpec, DatasetKind, DatasetOp, DatasetSource,
    DatasetStats, EvalReport, InferOp, InferResponse, OuterOptimizer, Recipe, Rejection, Task,
    Template, TokenizerSpec, VersionId, VocabParams,
};

/// Language of the texts the engine writes for people: template titles and
/// descriptions, analysis errors and warnings (`Accept-Language`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Lang {
    #[default]
    En,
    Es,
}

impl Lang {
    /// The preferred of `es` and `en` in an `Accept-Language` header
    /// (`es-ES,es;q=0.9,en;q=0.8`); `en` when neither is there.
    pub fn from_accept_language(header: Option<&str>) -> Lang {
        let Some(h) = header else {
            return Lang::En;
        };
        let mut best: Option<(f32, Lang)> = None;
        for part in h.split(',') {
            let mut it = part.split(';');
            let tag = it.next().unwrap_or("").trim().to_ascii_lowercase();
            let q = it
                .find_map(|p| p.trim().strip_prefix("q="))
                .and_then(|q| q.trim().parse::<f32>().ok())
                .unwrap_or(1.0);
            let primary = tag.split('-').next().unwrap_or("");
            let lang = match primary {
                "es" => Lang::Es,
                "en" => Lang::En,
                _ => continue,
            };
            if q > 0.0 && best.is_none_or(|(bq, _)| q > bq) {
                best = Some((q, lang));
            }
        }
        best.map(|(_, l)| l).unwrap_or(Lang::En)
    }
}

/// An engine failure, worded for the person who asked.
#[derive(Debug, Clone)]
pub struct EngineError(pub String);

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EngineError {}

pub type EngineResult<T> = Result<T, EngineError>;

pub fn err<T>(msg: impl Into<String>) -> EngineResult<T> {
    Err(EngineError(msg.into()))
}

/// A dataset version produced by the engine.
#[derive(Debug, Clone)]
pub struct Materialized {
    pub version_id: VersionId,
    /// Agent wire format.
    pub jsonl: Vec<u8>,
    /// Word → group, for synthetic data (kept beside the JSONL).
    pub categories: BTreeMap<String, String>,
    pub stats: DatasetStats,
}

/// A dataset version as the control holds it.
#[derive(Debug, Clone, Copy)]
pub struct DatasetRef<'a> {
    /// Version id: a cache key for the engine.
    pub id: &'a str,
    pub kind: DatasetKind,
    pub jsonl: &'a [u8],
    pub categories: &'a BTreeMap<String, String>,
}

/// A run's vocabulary.
#[derive(Debug, Clone, Copy)]
pub struct VocabRef<'a> {
    pub id: &'a str,
    pub json: &'a [u8],
}

#[derive(Debug, Clone)]
pub struct VocabInfo {
    pub json: Vec<u8>,
    /// BLAKE3 hex of `json`.
    pub id: String,
    pub size: u32,
    /// Classifier labels (empty otherwise).
    pub labels: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct OuterStep {
    pub weights: Vec<u8>,
    pub state: Vec<u8>,
    /// L2 norm of the averaged pseudo-gradient.
    pub update_norm: f64,
}

/// One member's result of a round, as it was uploaded.
pub struct MemberResult<'a> {
    pub node_id: &'a str,
    pub weights: &'a [u8],
    pub examples: u64,
}

/// What the engine decided about one member's result.
#[derive(Debug, Clone, PartialEq)]
pub struct MemberVerdict {
    pub node_id: String,
    /// Its share of the average; 0 when it was left out.
    pub weight: f64,
    pub drift: Option<f64>,
    pub rejected: Option<Rejection>,
}

pub struct JoinedStep {
    /// `None` when fewer results than the quorum could be used: the round
    /// changes nothing.
    pub step: Option<OuterStep>,
    /// One per result.
    pub verdicts: Vec<MemberVerdict>,
}

pub trait Engine: Send + Sync + 'static {
    /// The template catalog, in catalog order.
    fn templates(&self, lang: Lang) -> Vec<Template>;
    fn analyze(&self, req: &AnalyzeRequest, lang: Lang) -> Analysis;

    fn dataset_from_source(
        &self,
        kind: DatasetKind,
        source: &DatasetSource,
        holdout_fraction: f64,
        seed: u64,
    ) -> EngineResult<Materialized>;
    fn dataset_apply(&self, base: &DatasetRef, ops: &[DatasetOp]) -> EngineResult<Materialized>;

    /// The run's vocabulary: words (`Recipe.vocab`) or, for the tokenizers
    /// of `Recipe.tokenizer` (`char`, `byte_bpe`), a tokenizer trained on the
    /// training split.
    fn vocab_build(
        &self,
        task: Task,
        data: &DatasetRef,
        tokenizer: &TokenizerSpec,
        params: &VocabParams,
    ) -> EngineResult<VocabInfo>;
    fn vocab_parse(&self, json: &[u8]) -> EngineResult<VocabInfo>;

    fn init_weights(
        &self,
        spec: &ArchitectureSpec,
        vocab: &VocabRef,
        num_labels: Option<u32>,
        seed: u64,
    ) -> EngineResult<Vec<u8>>;
    /// Tensor names and shapes of a weights blob; an error when it does not
    /// parse or holds a non-finite value. Two blobs with the same signature
    /// can be averaged.
    fn weights_signature(&self, weights: &[u8]) -> EngineResult<String>;

    /// Sampler seed of shard `shard` in 1-based `round` (`WorkUnit.seed`).
    fn work_seed(&self, recipe_seed: u64, round: u32, shard: u32) -> u64 {
        crate::util::unit_seed(recipe_seed, round, shard)
    }
    /// Inner learning rate of 1-based `round`, schedule and warmup applied.
    fn inner_lr(&self, recipe: &Recipe, round: u32) -> f64;
    /// DiLoCo outer step. `results` are the members' weights with their
    /// weights in the average (summing to 1); `state = None` is a fresh state.
    fn outer_step(
        &self,
        global: &[u8],
        results: &[(&[u8], f64)],
        opt: &OuterOptimizer,
        state: Option<&[u8]>,
    ) -> EngineResult<OuterStep>;

    /// Checks and joins a round's results as `agg` says (which count, for
    /// how much, how far each drifted), then takes the outer step with what
    /// was accepted.
    fn join_step(
        &self,
        global: &[u8],
        results: &[MemberResult],
        agg: &Aggregation,
        opt: &OuterOptimizer,
        state: Option<&[u8]>,
    ) -> EngineResult<JoinedStep>;

    fn evaluate(
        &self,
        spec: &ArchitectureSpec,
        recipe: &Recipe,
        vocab: &VocabRef,
        data: &DatasetRef,
        weights: &[u8],
        round: u32,
    ) -> EngineResult<EvalReport>;
    #[allow(clippy::too_many_arguments)]
    fn infer(
        &self,
        spec: &ArchitectureSpec,
        recipe: &Recipe,
        vocab: &VocabRef,
        data: &DatasetRef,
        weights: &[u8],
        op: &InferOp,
        round: u32,
    ) -> EngineResult<InferResponse>;
    /// `embeddings.tsv` and `metadata.tsv` (word and group per line) for
    /// models that have word vectors.
    fn embeddings_tsv(
        &self,
        spec: &ArchitectureSpec,
        vocab: &VocabRef,
        categories: &BTreeMap<String, String>,
        weights: &[u8],
    ) -> EngineResult<Option<(String, String)>>;
}

pub type SharedEngine = Arc<dyn Engine>;

/// The engine the binary uses.
pub fn default_engine() -> crate::engine_real::RealEngine {
    crate::engine_real::RealEngine::default()
}

#[cfg(test)]
mod tests {
    use super::Lang;

    #[test]
    fn accept_language_picks_the_preferred_known_language() {
        assert_eq!(Lang::from_accept_language(None), Lang::En);
        assert_eq!(Lang::from_accept_language(Some("es")), Lang::Es);
        assert_eq!(Lang::from_accept_language(Some("es-MX,es;q=0.9")), Lang::Es);
        assert_eq!(Lang::from_accept_language(Some("en-US,es;q=0.5")), Lang::En);
        assert_eq!(
            Lang::from_accept_language(Some("fr,es;q=0.4,en;q=0.3")),
            Lang::Es
        );
        assert_eq!(Lang::from_accept_language(Some("de, fr")), Lang::En);
        assert_eq!(Lang::from_accept_language(Some("es;q=0")), Lang::En);
    }
}
