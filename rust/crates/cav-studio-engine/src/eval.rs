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

use std::collections::{BTreeMap, HashMap};

use cav_studio_proto::{ArchitectureSpec, DatasetKind, EvalReport, Recipe, Task};

use crate::analyze::{seq_len, sgns_params, temperature};
use crate::data::{DatasetContent, list_of, text_of};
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
        f1: None,
        top_k: None,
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
            let positive = recipe
                .selection
                .positive
                .as_deref()
                .and_then(|p| vocab.label_index(p));
            // Records that are ranked together are evaluated together: a
            // sample takes whole lists, so its figure is that of real lists.
            let mut lists: Vec<Vec<Row>> = Vec::new();
            let mut known: HashMap<&str, usize> = HashMap::new();
            for r in &records {
                let label = r.value.get("label").and_then(|v| v.as_str()).unwrap_or("");
                let Some(label) = vocab.label_index(label) else {
                    continue;
                };
                let row = Row {
                    tokens: vocab.encode_max(&text_of(&r.value), max),
                    label,
                };
                match positive.and_then(|_| list_of(&r.value)) {
                    Some(id) => {
                        let at = *known.entry(id).or_insert_with(|| {
                            lists.push(Vec::new());
                            lists.len() - 1
                        });
                        lists[at].push(row);
                    }
                    None => lists.push(vec![row]),
                }
            }
            if vocab.is_pretrained() {
                let tokens = |l: &Vec<Row>| l.iter().map(|r| r.tokens.len()).sum();
                lists = sample(lists, tokens, MAX_EVAL_ENCODER_TOKENS);
            }
            let sizes: Vec<usize> = lists.iter().map(Vec::len).collect();
            let (x, y): (Vec<_>, Vec<_>) = lists
                .into_iter()
                .flatten()
                .map(|r| (r.tokens, r.label as u32))
                .unzip();
            if x.is_empty() {
                return Err(invalid("no labeled record to evaluate on"));
            }
            let mut sum = 0.0f64;
            let mut guessed = Vec::with_capacity(x.len());
            let mut margins = Vec::with_capacity(x.len());
            for (cx, cy) in x.chunks(CLASSIFIER_CHUNK).zip(y.chunks(CLASSIFIER_CHUNK)) {
                let logits = view.encode_seqs(cx)?;
                let lt = rows_tensor(&logits)?;
                sum += net::scalar(&net::cross_entropy(&lt, cy)?)? * cy.len() as f64;
                for row in &logits {
                    guessed.push(argmax(row));
                    if let Some(p) = positive {
                        margins.push(margin(row, p));
                    }
                }
            }
            let y: Vec<usize> = y.into_iter().map(|l| l as usize).collect();
            let right = guessed.iter().zip(&y).filter(|(g, l)| g == l).count();
            report.holdout_loss = sum / x.len() as f64;
            report.accuracy = Some(right as f64 / x.len() as f64);
            report.f1 = f1(&guessed, &y, positive);
            if let Some(p) = positive
                && !known.is_empty()
            {
                report.top_k = top_k(&margins, &y, &sizes, p, recipe.selection.top_k as usize);
            }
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

/// A labeled record as the model reads it.
struct Row {
    tokens: Vec<u32>,
    label: usize,
}

fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |acc, (i, &v)| {
            if v > acc.1 { (i, v) } else { acc }
        })
        .0
}

/// The log-odds of label `p`: the order of its probability, without the ties
/// of probabilities rounded to 0 or 1.
fn margin(logits: &[f32], p: usize) -> f64 {
    let others = || {
        logits
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != p)
            .map(|(_, v)| f64::from(*v))
    };
    let max = others().fold(f64::NEG_INFINITY, f64::max);
    let rest = max + others().map(|v| (v - max).exp()).sum::<f64>().ln();
    f64::from(logits[p]) - rest
}

/// F1 of `positive`, or the mean F1 of the labels that are there. `None`
/// when no record has the label and none is said to.
fn f1(guessed: &[usize], labels: &[usize], positive: Option<usize>) -> Option<f64> {
    // Per label: right, said, there.
    let mut counts: BTreeMap<usize, [usize; 3]> = BTreeMap::new();
    for (&g, &l) in guessed.iter().zip(labels) {
        counts.entry(g).or_default()[1] += 1;
        let c = counts.entry(l).or_default();
        c[2] += 1;
        c[0] += usize::from(g == l);
    }
    let of = |c: &[usize; 3]| 2.0 * c[0] as f64 / (c[1] + c[2]) as f64;
    match positive {
        Some(p) => counts.get(&p).map(of),
        None if counts.is_empty() => None,
        None => Some(counts.values().map(of).sum::<f64>() / counts.len() as f64),
    }
}

/// The share of the lists with a positive that have all of them among their
/// `k` highest scores (or `k` positives, when they have more). A tie counts
/// against: a model that tells nothing apart does not get them by their order.
fn top_k(
    scores: &[f64],
    labels: &[usize],
    sizes: &[usize],
    positive: usize,
    k: usize,
) -> Option<f64> {
    let (mut start, mut lists, mut full) = (0usize, 0usize, 0usize);
    for &n in sizes {
        let of = |yes: bool| {
            (start..start + n)
                .filter(move |&i| (labels[i] == positive) == yes)
                .map(|i| scores[i])
        };
        let mut wanted: Vec<f64> = of(true).collect();
        if !wanted.is_empty() {
            lists += 1;
            wanted.sort_by(|a, b| b.total_cmp(a));
            let need = wanted.len().min(k);
            let last = wanted[need - 1];
            let above = of(false).filter(|s| *s >= last || s.is_nan()).count();
            full += usize::from(!last.is_nan() && above + need <= k);
        }
        start += n;
    }
    (lists > 0).then_some(full as f64 / lists as f64)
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
    use super::{argmax, f1, margin, sample, top_k};

    #[test]
    fn f1_is_of_the_rare_label_when_it_is_named() {
        // 1 of 2 positives found, and 1 false one, among 10.
        let labels = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0];
        let guessed = [1, 0, 1, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(f1(&guessed, &labels, Some(1)), Some(0.5));
        assert_eq!(f1(&guessed, &labels, None), Some((0.5 + 0.875) / 2.0));
        // Always saying the common label is 80 % right and worth nothing.
        assert_eq!(f1(&[0; 10], &labels, Some(1)), Some(0.0));
        assert_eq!(f1(&guessed, &labels, Some(7)), None);
        assert_eq!(f1(&[], &[], None), None);
    }

    #[test]
    fn top_k_wants_every_positive_of_a_list() {
        let (labels, sizes) = ([1, 0, 0, 1, 1, 0, 0, 0], [3, 3, 2]);
        let at = |scores: [f64; 8], k| top_k(&scores, &labels, &sizes, 1, k);
        // First list found at rank 1; second has its two at ranks 1 and 3;
        // the third has no positive and does not count.
        let s = [9.0, 1.0, 2.0, 5.0, 1.0, 3.0, 0.0, 0.0];
        assert_eq!(at(s, 1), Some(1.0), "with k = 1 one of the two is enough");
        assert_eq!(at(s, 2), Some(0.5));
        assert_eq!(at(s, 3), Some(1.0));
        assert_eq!(at([0.0; 8], 2), Some(0.0), "ties are not found");
        assert_eq!(at([f64::NAN; 8], 5), Some(0.0));
        assert_eq!(top_k(&[1.0], &[0], &[1], 1, 5), None);
    }

    #[test]
    fn the_margin_orders_as_the_probability_without_its_ties() {
        assert!(margin(&[0.0, 60.0], 1) > margin(&[0.0, 50.0], 1));
        assert!(
            (margin(&[1.0, 2.0, 3.0], 2) - (3.0 - (1f64.exp() + 2f64.exp()).ln())).abs() < 1e-6
        );
        assert_eq!(argmax(&[0.1, 0.9, 0.9]), 1);
    }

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
