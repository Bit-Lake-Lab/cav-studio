//! Skip-gram sampling: (center, context) pairs with dynamic windows and
//! frequent-word subsampling, and negatives from the unigram distribution
//! raised to ¾ (Mikolov et al., 2013).

use crate::rnd::{self, Rng};
use crate::{Result, invalid};

/// The known words of a set of sentences, flattened.
pub(crate) struct Corpus {
    flat: Vec<u32>,
    /// Sentence of each token.
    sent: Vec<u32>,
    /// `[start, end)` of each sentence in `flat`.
    bounds: Vec<(u32, u32)>,
}

impl Corpus {
    /// Unknown words (id 0) are left out.
    pub(crate) fn new(seqs: impl IntoIterator<Item = Vec<u32>>) -> Corpus {
        let mut c = Corpus {
            flat: Vec::new(),
            sent: Vec::new(),
            bounds: Vec::new(),
        };
        for s in seqs {
            let start = c.flat.len() as u32;
            c.flat.extend(s.into_iter().filter(|&t| t != 0));
            let end = c.flat.len() as u32;
            if end > start {
                let idx = c.bounds.len() as u32;
                c.sent
                    .extend(std::iter::repeat_n(idx, (end - start) as usize));
                c.bounds.push((start, end));
            }
        }
        c
    }

    pub(crate) fn has_pairs(&self) -> bool {
        self.bounds.iter().any(|(s, e)| e - s >= 2)
    }

    /// Every (center, context) pair within `window`, sentence by sentence,
    /// at most `cap` of them. No randomness: the held-out loss uses it.
    pub(crate) fn all_pairs(&self, window: usize, cap: usize) -> (Vec<u32>, Vec<u32>) {
        let (mut centers, mut contexts) = (Vec::new(), Vec::new());
        'outer: for &(s, e) in &self.bounds {
            let (s, e) = (s as usize, e as usize);
            for i in s..e {
                let lo = i.saturating_sub(window).max(s);
                let hi = (i + window + 1).min(e);
                for j in lo..hi {
                    if j != i {
                        centers.push(self.flat[i]);
                        contexts.push(self.flat[j]);
                        if centers.len() >= cap {
                            break 'outer;
                        }
                    }
                }
            }
        }
        (centers, contexts)
    }
}

/// Draws negatives with probability ∝ count^0.75 (ids ≥ 1).
pub(crate) struct NegTable {
    cum: Vec<f64>,
}

impl NegTable {
    pub(crate) fn new(counts: &[u64]) -> Result<NegTable> {
        let mut cum = Vec::with_capacity(counts.len());
        let mut acc = 0.0;
        for (i, &c) in counts.iter().enumerate() {
            if i > 0 {
                acc += (c as f64).powf(0.75);
            }
            cum.push(acc);
        }
        if acc <= 0.0 {
            return Err(invalid(
                "the vocabulary has no counted word to draw negatives from",
            ));
        }
        Ok(NegTable { cum })
    }

    pub(crate) fn sample(&self, r: &mut Rng) -> u32 {
        let total = *self.cum.last().expect("non-empty");
        let x = rnd::unit(r) * total;
        self.cum
            .partition_point(|&c| c <= x)
            .min(self.cum.len() - 1) as u32
    }

    /// `k` negatives for each context, avoiding the context itself when the
    /// vocabulary allows.
    pub(crate) fn fill(&self, r: &mut Rng, contexts: &[u32], k: usize, out: &mut Vec<u32>) {
        out.clear();
        for &c in contexts {
            for _ in 0..k {
                let mut n = self.sample(r);
                for _ in 0..4 {
                    if n != c {
                        break;
                    }
                    n = self.sample(r);
                }
                out.push(n);
            }
        }
    }
}

/// word2vec's keep probability `(√(f/t) + 1) · t/f`, at most 1, where `f` is
/// the word's share of the counted words.
pub(crate) fn keep_probs(counts: &[u64], t: f64) -> Vec<f64> {
    let total: u64 = counts.iter().skip(1).sum();
    counts
        .iter()
        .map(|&c| {
            if t <= 0.0 || c == 0 || total == 0 {
                return 1.0;
            }
            let f = c as f64 / total as f64;
            (((f / t).sqrt() + 1.0) * t / f).min(1.0)
        })
        .collect()
}

pub(crate) struct Sampler {
    corpus: Corpus,
    keep: Vec<f64>,
    window: usize,
}

impl Sampler {
    pub(crate) fn new(corpus: Corpus, counts: &[u64], window: u32, t: f64) -> Result<Self> {
        if !corpus.has_pairs() {
            return Err(invalid(
                "no training sentence has two known words: nothing to learn from",
            ));
        }
        if window == 0 {
            return Err(invalid("sgns.window must be at least 1"));
        }
        Ok(Sampler {
            corpus,
            keep: keep_probs(counts, t),
            window: window as usize,
        })
    }

    pub(crate) fn corpus(&self) -> &Corpus {
        &self.corpus
    }

    fn kept(&self, r: &mut Rng, word: u32, subsample: bool) -> bool {
        !subsample || rnd::unit(r) < self.keep.get(word as usize).copied().unwrap_or(1.0)
    }

    /// One (center, context) pair: a token drawn uniformly (rejected with
    /// its discard probability), a window size drawn in `1..=window`, and one
    /// kept word of that window. After 64 rejections subsampling is turned
    /// off for the pair, so drawing always ends.
    pub(crate) fn pair(&self, r: &mut Rng, scratch: &mut Vec<usize>) -> (u32, u32) {
        let c = &self.corpus;
        for attempt in 0.. {
            let subsample = attempt < 64;
            let i = rnd::below(r, c.flat.len());
            let w = c.flat[i];
            if !self.kept(r, w, subsample) {
                continue;
            }
            let (s, e) = c.bounds[c.sent[i] as usize];
            let (s, e) = (s as usize, e as usize);
            if e - s < 2 {
                continue;
            }
            let b = 1 + rnd::below(r, self.window);
            scratch.clear();
            let lo = i.saturating_sub(b).max(s);
            for (j, &word) in c.flat.iter().enumerate().take((i + b + 1).min(e)).skip(lo) {
                if j != i && self.kept(r, word, subsample) {
                    scratch.push(j);
                }
            }
            if scratch.is_empty() {
                continue;
            }
            let j = scratch[rnd::below(r, scratch.len())];
            return (w, c.flat[j]);
        }
        unreachable!("the loop only ends by returning")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negatives_follow_the_three_quarter_power() {
        let t = NegTable::new(&[100, 1, 16]).unwrap();
        let mut r = rnd::rng(0, "t");
        let mut hits = [0usize; 3];
        for _ in 0..90_000 {
            hits[t.sample(&mut r) as usize] += 1;
        }
        assert_eq!(hits[0], 0, "<unk> is never a negative");
        // 1 : 16^0.75 = 1 : 8
        let ratio = hits[2] as f64 / hits[1] as f64;
        assert!((ratio - 8.0).abs() < 0.5, "{ratio}");
    }

    #[test]
    fn keep_probability_matches_word2vec() {
        let k = keep_probs(&[0, 9_000, 1_000], 1e-3);
        let f: f64 = 0.9;
        assert!((k[1] - ((f / 1e-3).sqrt() + 1.0) * 1e-3 / f).abs() < 1e-12);
        assert_eq!(k[0], 1.0);
        assert!(keep_probs(&[0, 5], 0.0).iter().all(|&p| p == 1.0));
    }

    #[test]
    fn pairs_stay_inside_sentences_and_windows() {
        let corpus = Corpus::new([vec![1, 2, 0, 3], vec![4], vec![5, 6]]);
        let (c, x) = corpus.all_pairs(1, 100);
        assert_eq!(c, [1, 2, 2, 3, 5, 6]);
        assert_eq!(x, [2, 1, 3, 2, 6, 5]);
        let s = Sampler::new(corpus, &[0, 1, 1, 1, 1, 1, 1], 1, 0.0).unwrap();
        let mut r = rnd::rng(1, "t");
        let mut scratch = Vec::new();
        for _ in 0..500 {
            let (a, b) = s.pair(&mut r, &mut scratch);
            let ok = matches!((a, b), (1, 2) | (2, 1) | (2, 3) | (3, 2) | (5, 6) | (6, 5));
            assert!(ok, "{a} {b}");
        }
        assert!(Sampler::new(Corpus::new([vec![1]]), &[0, 1], 2, 0.0).is_err());
    }
}
