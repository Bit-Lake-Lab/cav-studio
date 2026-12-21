//! Evaluation on the held-out split (the training split when nothing is
//! held out).
//!
//! - **SGNS**: mean loss over every (center, context) pair of the held-out
//!   sentences within the recipe's window (at most 50,000 pairs, no
//!   subsampling), with negatives drawn from a fixed seed so rounds compare.
//!   `neighbor_accuracy` when the data has categories.
//! - **Sentence encoder**: symmetric InfoNCE over the held-out pairs in
//!   chunks of at most 256 (sizes as equal as possible), weighted by chunk
//!   size. `neighbor_accuracy` too when there are categories, on each
//!   categorized word encoded as a one-word text.
//! - **Classifier**: mean cross-entropy and accuracy (argmax, ties to the
//!   lowest label index).
//!
//! `neighbor_accuracy`: for each categorized word in the vocabulary, the
//! share of its 5 nearest categorized words (cosine) that are of its group;
//! chance is about 1 / number of groups.

use cav_studio_proto::{ArchitectureSpec, DatasetKind, EvalReport, Recipe, Task};

use crate::analyze::{sgns_params, temperature};
use crate::data::{DatasetContent, text_of};
use crate::infer::{View, eval_records, neighbor_accuracy};
use crate::model::{CONTEXT, EMBEDDING, Weights};
use crate::net;
use crate::rnd;
use crate::sgns::{Corpus, NegTable};
use crate::vocab::Vocab;
use crate::{Result, invalid};

const MAX_EVAL_PAIRS: usize = 50_000;
const SGNS_CHUNK: usize = 8_192;
const INFONCE_CHUNK: usize = 256;
const CLASSIFIER_CHUNK: usize = 1_024;
/// Neighbors scored per word.
pub const NEIGHBORS: usize = 5;

pub fn evaluate(
    spec: &ArchitectureSpec,
    recipe: &Recipe,
    vocab: &Vocab,
    data: &DatasetContent,
    weights: &Weights,
    round: u32,
) -> Result<EvalReport> {
    let view = View::new(spec, vocab, weights)?;
    let records = eval_records(data);
    let lookup = &view.lookup;
    let t = view.tensors();
    let mut report = EvalReport {
        round,
        holdout_loss: 0.0,
        neighbor_accuracy: None,
        accuracy: None,
        perplexity: None,
    };
    match spec.task {
        Task::EmbeddingSgns => {
            let p = sgns_params(recipe);
            let window = p.window.max(1) as usize;
            let k = p.negatives as usize;
            let mut corpus = Corpus::new(
                records
                    .iter()
                    .map(|r| vocab.encode(lookup, &text_of(&r.value))),
            );
            if !corpus.has_pairs() {
                corpus = Corpus::new(
                    data.records
                        .iter()
                        .map(|r| vocab.encode(lookup, &text_of(&r.value))),
                );
            }
            let (centers, contexts) = corpus.all_pairs(window, MAX_EVAL_PAIRS);
            if centers.is_empty() {
                return Err(invalid("no sentence with two known words to evaluate on"));
            }
            let neg = NegTable::new(&vocab.counts)?;
            let mut r = rnd::rng(0, "eval/negatives");
            let mut negs = Vec::new();
            let mut sum = 0.0;
            for (c, x) in centers.chunks(SGNS_CHUNK).zip(contexts.chunks(SGNS_CHUNK)) {
                neg.fill(&mut r, x, k, &mut negs);
                let l = net::sgns_loss_sum(&t[EMBEDDING], &t[CONTEXT], c, x, &negs, k)?;
                sum += net::scalar(&l)?;
            }
            report.holdout_loss = sum / centers.len() as f64;
            report.neighbor_accuracy = category_accuracy(&view, data)?;
        }
        Task::EmbeddingContrastive => {
            if data.kind != DatasetKind::Pairs {
                return Err(invalid("a sentence encoder is evaluated on pairs"));
            }
            let mut recs = records;
            if recs.len() < 2 {
                recs = data.records.iter().collect();
            }
            if recs.len() < 2 {
                return Err(invalid("InfoNCE needs at least two pairs to evaluate on"));
            }
            let field = |k: &str, r: &&crate::data::Record| {
                vocab.encode(
                    lookup,
                    r.value.get(k).and_then(|v| v.as_str()).unwrap_or(""),
                )
            };
            let a: Vec<Vec<u32>> = recs.iter().map(|r| field("a", r)).collect();
            let b: Vec<Vec<u32>> = recs.iter().map(|r| field("b", r)).collect();
            let za = view.encode_seqs(&a)?;
            let zb = view.encode_seqs(&b)?;
            let n = recs.len();
            let chunks = n.div_ceil(INFONCE_CHUNK);
            let temp = temperature(recipe);
            let (mut start, mut sum) = (0usize, 0.0f64);
            for c in 0..chunks {
                let size = n / chunks + usize::from(c < n % chunks);
                let ta = rows_tensor(&za[start..start + size])?;
                let tb = rows_tensor(&zb[start..start + size])?;
                sum += net::scalar(&net::info_nce(&ta, &tb, temp)?)? * size as f64;
                start += size;
            }
            report.holdout_loss = sum / n as f64;
            report.neighbor_accuracy = category_accuracy(&view, data)?;
        }
        Task::Classifier => {
            if data.kind != DatasetKind::Labeled {
                return Err(invalid("a classifier is evaluated on labeled data"));
            }
            let mut x = Vec::new();
            let mut y = Vec::new();
            for r in &records {
                let label = r.value.get("label").and_then(|v| v.as_str()).unwrap_or("");
                if let Some(i) = vocab.label_index(label) {
                    x.push(vocab.encode(lookup, &text_of(&r.value)));
                    y.push(i as u32);
                }
            }
            if x.is_empty() {
                return Err(invalid("no labeled record to evaluate on"));
            }
            let (mut sum, mut right) = (0.0f64, 0usize);
            for (cx, cy) in x.chunks(CLASSIFIER_CHUNK).zip(y.chunks(CLASSIFIER_CHUNK)) {
                let logits = view.encode_seqs(cx)?;
                let lt = rows_tensor(&logits)?;
                sum += net::scalar(&net::cross_entropy(&lt, cy)?)? * cy.len() as f64;
                for (row, &label) in logits.iter().zip(cy) {
                    let best = row
                        .iter()
                        .enumerate()
                        .fold((0usize, f32::NEG_INFINITY), |acc, (i, &v)| {
                            if v > acc.1 { (i, v) } else { acc }
                        })
                        .0;
                    right += usize::from(best == label as usize);
                }
            }
            report.holdout_loss = sum / x.len() as f64;
            report.accuracy = Some(right as f64 / x.len() as f64);
        }
        _ => {
            return Err(invalid(format!(
                "{:?} is not supported by this engine yet",
                spec.task
            )));
        }
    }
    Ok(report)
}

fn rows_tensor(rows: &[Vec<f32>]) -> Result<candle_core::Tensor> {
    let d = rows.first().map_or(0, Vec::len);
    let flat: Vec<f32> = rows.iter().flatten().copied().collect();
    Ok(candle_core::Tensor::from_vec(
        flat,
        (rows.len(), d),
        &net::device(),
    )?)
}

fn category_accuracy(view: &View, data: &DatasetContent) -> Result<Option<f64>> {
    if data.categories.is_empty() {
        return Ok(None);
    }
    let mut ids = Vec::new();
    let mut groups = Vec::new();
    for (word, group) in &data.categories {
        if let Some(&id) = view.lookup.get(word.as_str())
            && id != 0
        {
            ids.push(id);
            groups.push(group.as_str());
        }
    }
    let vecs = view.word_vectors(&ids)?;
    Ok(neighbor_accuracy(&vecs, &groups, NEIGHBORS))
}
