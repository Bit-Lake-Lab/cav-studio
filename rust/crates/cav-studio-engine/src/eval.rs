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
//! - **Language model**: mean cross-entropy per predicted token and its
//!   exponential, the perplexity. Text: the held-out token stream (each
//!   document then `eos`) in non-overlapping windows of `seq_len` from
//!   position 0; pairs: every held-out pair, loss on the answer and its
//!   `eos`. At most 65,536 predicted tokens, so a round's evaluation stays
//!   bounded.
//!
//! `neighbor_accuracy`: for each categorized word in the vocabulary, the
//! share of its 5 nearest categorized words (cosine) that are of its group;
//! chance is about 1 / number of groups.

use cav_studio_proto::{ArchitectureSpec, DatasetKind, EvalReport, Recipe, Task};

use crate::analyze::{seq_len, sgns_params, temperature};
use crate::data::{DatasetContent, text_of};
use crate::infer::{View, eval_records, neighbor_accuracy};
use crate::model::{CONTEXT, EMBEDDING, Weights};
use crate::net::{self, Fwd, Net};
use crate::rnd;
use crate::sgns::{Corpus, NegTable};
use crate::tokenizer::Tokenizer;
use crate::train::{lm_loss, lm_pair, lm_stream};
use crate::{Result, invalid};

const MAX_EVAL_PAIRS: usize = 50_000;
const SGNS_CHUNK: usize = 8_192;
const INFONCE_CHUNK: usize = 256;
const CLASSIFIER_CHUNK: usize = 1_024;
/// Predicted tokens a language model is evaluated on, at most.
pub const MAX_EVAL_TOKENS: usize = 65_536;
/// Tokens a pretrained encoder is evaluated on: about a minute of CPU for one
/// of 140M parameters. A larger held-out split is sampled (see [`sample`]).
pub const MAX_EVAL_ENCODER_TOKENS: usize = 131_072;
/// Windows per forward pass when evaluating a language model.
const LM_CHUNK: usize = 16;
/// Neighbors scored per word.
pub const NEIGHBORS: usize = 5;

pub fn evaluate(
    spec: &ArchitectureSpec,
    recipe: &Recipe,
    vocab: &Tokenizer,
    data: &DatasetContent,
    weights: &Weights,
    round: u32,
) -> Result<EvalReport> {
    let view = View::new(spec, vocab, weights)?;
    let records = eval_records(data);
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
            let mut corpus = Corpus::new(records.iter().map(|r| vocab.encode(&text_of(&r.value))));
            if !corpus.has_pairs() {
                corpus = Corpus::new(
                    data.records
                        .iter()
                        .map(|r| vocab.encode(&text_of(&r.value))),
                );
            }
            let (centers, contexts) = corpus.all_pairs(window, MAX_EVAL_PAIRS);
            if centers.is_empty() {
                return Err(invalid("no sentence with two known words to evaluate on"));
            }
            let neg = NegTable::new(vocab.counts())?;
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
            let max = net::max_tokens(spec, vocab);
            let field = |k: &str, r: &crate::data::Record| {
                vocab.encode_max(r.value.get(k).and_then(|v| v.as_str()).unwrap_or(""), max)
            };
            let mut pairs: Vec<[Vec<u32>; 2]> = recs
                .iter()
                .map(|r| [field("a", r), field("b", r)])
                .collect();
            if vocab.is_pretrained() {
                pairs = sample(pairs, |[a, b]| a.len() + b.len(), MAX_EVAL_ENCODER_TOKENS);
            }
            let (a, b): (Vec<_>, Vec<_>) = pairs.into_iter().map(|[a, b]| (a, b)).unzip();
            let za = view.encode_seqs(&a)?;
            let zb = view.encode_seqs(&b)?;
            let n = a.len();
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
            let max = net::max_tokens(spec, vocab);
            let mut rows = Vec::new();
            for r in &records {
                let label = r.value.get("label").and_then(|v| v.as_str()).unwrap_or("");
                if let Some(i) = vocab.label_index(label) {
                    rows.push((vocab.encode_max(&text_of(&r.value), max), i as u32));
                }
            }
            if vocab.is_pretrained() {
                rows = sample(rows, |(x, _)| x.len(), MAX_EVAL_ENCODER_TOKENS);
            }
            let (x, y): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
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
        Task::CausalLm => {
            let seq = seq_len(recipe)
                .ok_or_else(|| invalid("a language model needs recipe.lm (its seq_len)"))?;
            let rows = if data.kind == DatasetKind::Pairs {
                let mut rows = Vec::new();
                let mut count = 0;
                for r in &records {
                    let row = lm_pair(vocab, r, seq);
                    count += row.0.len().saturating_sub(1).saturating_sub(row.1);
                    rows.push(row);
                    if count >= MAX_EVAL_TOKENS {
                        break;
                    }
                }
                rows
            } else {
                text_windows(
                    &lm_stream(vocab, records.iter().copied()),
                    seq,
                    MAX_EVAL_TOKENS,
                )
            };
            let model = Net::new(spec, t)?;
            let (sum, count) = lm_nll(&model, &rows, vocab.pad_id())?;
            if count == 0 {
                return Err(invalid(
                    "no held-out text to evaluate the language model on",
                ));
            }
            report.holdout_loss = sum / count as f64;
            report.perplexity = Some(report.holdout_loss.exp());
        }
        other => {
            return Err(invalid(format!(
                "{} models are for design and analysis only: CavStudio cannot train them yet",
                crate::plan::task_name(other)
            )));
        }
    }
    Ok(report)
}

/// `items` when their tokens fit in `cap`; else as many as fit on average (at
/// least two), evenly spaced over the whole list: the same ones every round,
/// so that rounds compare.
fn sample<T>(items: Vec<T>, tokens: impl Fn(&T) -> usize, cap: usize) -> Vec<T> {
    let (n, total) = (items.len(), items.iter().map(tokens).sum::<usize>());
    if total <= cap {
        return items;
    }
    let keep = (n as u128 * cap as u128 / total as u128).max(2) as usize;
    let mut next = 0;
    items
        .into_iter()
        .enumerate()
        .filter(|(i, _)| {
            let take = next < keep && *i == next * n / keep;
            next += usize::from(take);
            take
        })
        .map(|(_, x)| x)
        .collect()
}

/// Non-overlapping windows of `seq` predicted tokens from position 0 (each
/// `seq + 1` tokens long, the last one shorter), at most `cap` predicted
/// tokens in all.
pub(crate) fn text_windows(stream: &[u32], seq: usize, cap: usize) -> Vec<(Vec<u32>, usize)> {
    let mut rows = Vec::new();
    let (mut s, mut count) = (0usize, 0usize);
    while s + 1 < stream.len() && count < cap {
        let end = (s + seq + 1)
            .min(stream.len())
            .min((s + 1).saturating_add(cap - count));
        rows.push((stream[s..end].to_vec(), 0));
        count += end - s - 1;
        s += seq;
    }
    rows
}

/// Summed negative log-likelihood and number of predicted tokens of
/// language-model rows (see `train::lm_loss`).
pub(crate) fn lm_nll(model: &Net, rows: &[(Vec<u32>, usize)], pad: u32) -> Result<(f64, usize)> {
    let (mut sum, mut count) = (0.0f64, 0usize);
    for chunk in rows.chunks(LM_CHUNK) {
        let (loss, n) = lm_loss(model, chunk, pad, &mut Fwd::new(None))?;
        sum += net::scalar(&loss)? * n as f64;
        count += n;
    }
    Ok((sum, count))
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
        if let Some(id) = view.tok.exact_id(word)
            && id >= view.tok.first_regular_id()
        {
            ids.push(id);
            groups.push(group.as_str());
        }
    }
    let vecs = view.word_vectors(&ids)?;
    Ok(neighbor_accuracy(&vecs, &groups, NEIGHBORS))
}

#[cfg(test)]
mod tests {
    use super::sample;

    #[test]
    fn a_large_split_is_sampled_evenly_and_always_alike() {
        let items: Vec<usize> = (0..1_000).collect();
        assert_eq!(sample(items.clone(), |_| 10, 10_000), items);
        let some = sample(items.clone(), |_| 10, 2_500);
        assert_eq!(some.len(), 250);
        assert!(some.windows(2).all(|w| w[1] - w[0] == 4));
        assert_eq!(some, sample(items.clone(), |_| 10, 2_500));
        assert_eq!(sample(items, |_| 10, 1).len(), 2);
        assert_eq!(sample(vec![7], |_| 10, 1), [7]);
    }
}
