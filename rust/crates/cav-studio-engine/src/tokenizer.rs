//! The run's tokenizer (its "vocabulary"): words, characters or byte-level
//! BPE. Built once per run by the control from the training split, shipped
//! to the agents as JSON, named by the BLAKE3 of that JSON.
//!
//! Ids:
//!
//! - `word`: the v1 [`Vocab`]: `0` = `<unk>`, then words by count. For a
//!   `causal_lm` run `1` = `<pad>` and `2` = `<eos>` come before the words.
//!   Its JSON is the v1 vocabulary JSON, so v1 runs keep their ids.
//! - `char`: `0` = `<unk>` (`1` = `<pad>`, `2` = `<eos>` for `causal_lm`),
//!   then the characters seen at least `min_count` times, by count (ties by
//!   character), at most `max_size` entries in all. Case is kept.
//! - `byte_bpe`: `0` = `<pad>`, `1` = `<eos>`, `2..=257` the bytes `0..=255`,
//!   then one id per merge. Text is pre-split into pieces (an optional
//!   leading space plus a run of letters/digits, or one other character);
//!   merges never cross pieces. Merges are learned on the training split:
//!   the most frequent adjacent pair (ties: the lower first id, then the
//!   lower second id) becomes the next token, until `vocab_size` tokens or
//!   until no pair is seen twice.
//!
//! - `pretrained`: the tokenizer of a pretrained base ([`Pretrained`]), with
//!   the ids its weights were trained with.
//!
//! Without specials (`word`/`char` outside language models) `pad_id` and
//! `eos_id` are `0`.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap};
use std::sync::Mutex;

use cav_studio_proto::{DatasetKind, Task, TokenizerKind, TokenizerSpec, VocabParams};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::data::{DatasetContent, text_of, tokenize};
use crate::pretrained::Pretrained;
use crate::vocab::{UNK, Vocab};
use crate::{Result, invalid};

pub const PAD: &str = "<pad>";
pub const EOS: &str = "<eos>";
/// Ids of `byte_bpe` before the merges: `<pad>`, `<eos>` and 256 bytes.
pub const BPE_BASE: u32 = 258;
/// A pair must be seen this many times to become a merge.
const MIN_PAIR_COUNT: i64 = 2;
/// Pieces remembered by a BPE tokenizer between `encode` calls.
const PIECE_CACHE: usize = 200_000;

/// A tokenizer. See the module documentation for the ids of each kind.
pub enum Tokenizer {
    Word(Words),
    Char(Chars),
    ByteBpe(Bpe),
    Pretrained(Pretrained),
}

/// The word tokenizer: a v1 [`Vocab`] (with `<pad>`, `<eos>` at 1 and 2 in
/// language models).
pub struct Words {
    pub vocab: Vocab,
    lookup: HashMap<String, u32>,
    specials: bool,
}

/// The character tokenizer.
pub struct Chars {
    /// `<unk>`, the specials when present, then one character per entry.
    pub tokens: Vec<String>,
    pub counts: Vec<u64>,
    pub labels: Vec<String>,
    index: HashMap<char, u32>,
    specials: bool,
}

/// The byte-level BPE tokenizer.
pub struct Bpe {
    /// Merge `r` makes id `258 + r` from the pair.
    pub merges: Vec<(u32, u32)>,
    /// Occurrences of each id in the training split.
    pub counts: Vec<u64>,
    pub labels: Vec<String>,
    ranks: HashMap<(u32, u32), u32>,
    bytes: Vec<Vec<u8>>,
    cache: Mutex<HashMap<String, Vec<u32>>>,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Wire {
    Char {
        tokens: Vec<String>,
        counts: Vec<u64>,
        labels: Vec<String>,
    },
    ByteBpe {
        merges: Vec<[u32; 2]>,
        counts: Vec<u64>,
        labels: Vec<String>,
    },
    Pretrained(crate::pretrained::TokenizerWire),
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Tokenizer({:?}, {} ids)", self.kind(), self.len())
    }
}

impl PartialEq for Tokenizer {
    fn eq(&self, other: &Tokenizer) -> bool {
        self.to_json() == other.to_json()
    }
}

impl Clone for Tokenizer {
    fn clone(&self) -> Tokenizer {
        if let Tokenizer::Pretrained(p) = self {
            return Tokenizer::Pretrained(p.clone());
        }
        Tokenizer::from_json(&self.to_json()).expect("a tokenizer's own JSON parses")
    }
}

/// Labels of a labeled dataset, sorted (from every record, so a label seen
/// only in the held-out split still has an index).
pub(crate) fn labels_of(data: &DatasetContent) -> Vec<String> {
    if data.kind != DatasetKind::Labeled {
        return Vec::new();
    }
    data.records
        .iter()
        .filter_map(|r| r.value.get("label").and_then(Value::as_str))
        .map(str::to_string)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Texts of the training split (for pairs, both sides).
fn training_texts(data: &DatasetContent) -> impl Iterator<Item = String> + '_ {
    data.records
        .iter()
        .filter(|r| !r.holdout)
        .map(|r| text_of(&r.value))
}

impl Tokenizer {
    /// Builds the tokenizer of a run from the training split of `data`.
    /// `word` and `char` get `<pad>` and `<eos>` when `task` is `causal_lm`.
    pub fn build(
        data: &DatasetContent,
        spec: &TokenizerSpec,
        params: &VocabParams,
        task: Task,
    ) -> Result<Tokenizer> {
        let lm = task == Task::CausalLm;
        Ok(match spec.kind {
            TokenizerKind::Word => {
                let mut p = params.clone();
                if lm && p.max_size != 0 {
                    p.max_size = p.max_size.saturating_sub(2).max(1);
                }
                let mut vocab = Vocab::build(data, &p);
                if lm {
                    vocab
                        .tokens
                        .splice(1..1, [PAD.to_string(), EOS.to_string()]);
                    vocab.counts.splice(1..1, [0, 0]);
                }
                Tokenizer::from_vocab(vocab)
            }
            TokenizerKind::Char => {
                let mut counts: HashMap<char, u64> = HashMap::new();
                for t in training_texts(data) {
                    for c in t.chars() {
                        *counts.entry(c).or_default() += 1;
                    }
                }
                let mut chars: Vec<(char, u64)> = counts.into_iter().collect();
                chars.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                let min = u64::from(params.min_count.max(1));
                let cap = if params.max_size == 0 {
                    usize::MAX
                } else {
                    params.max_size as usize
                };
                let mut tokens = vec![UNK.to_string()];
                let mut out = vec![0u64];
                if lm {
                    tokens.extend([PAD.to_string(), EOS.to_string()]);
                    out.extend([0, 0]);
                }
                for (c, n) in chars {
                    if n >= min && tokens.len() < cap {
                        tokens.push(c.to_string());
                        out.push(n);
                    } else {
                        out[0] += n;
                    }
                }
                Tokenizer::chars(tokens, out, labels_of(data))?
            }
            TokenizerKind::ByteBpe => {
                if spec.vocab_size < BPE_BASE {
                    return Err(invalid(format!(
                        "a byte-level BPE tokenizer needs vocab_size ≥ {BPE_BASE} (2 specials + 256 bytes)"
                    )));
                }
                let mut pieces: HashMap<String, u64> = HashMap::new();
                for t in training_texts(data) {
                    for p in split_pieces(&t) {
                        if let Some(n) = pieces.get_mut(p) {
                            *n += 1;
                        } else {
                            pieces.insert(p.to_string(), 1);
                        }
                    }
                }
                let merges = learn_merges(&pieces, spec.vocab_size as usize);
                let mut bpe = Bpe::new(merges, Vec::new(), labels_of(data))?;
                let mut counts = vec![0u64; bpe.len()];
                let mut ids = Vec::new();
                for (p, n) in &pieces {
                    ids.clear();
                    bpe.encode_piece(p, &mut ids);
                    for &i in &ids {
                        counts[i as usize] += n;
                    }
                }
                bpe.counts = counts;
                Tokenizer::ByteBpe(bpe)
            }
            TokenizerKind::Pretrained => {
                return Err(invalid(
                    "a pretrained tokenizer comes with a pretrained base: start the run from one",
                ));
            }
        })
    }

    /// Whether it came with a pretrained model (such models read long texts
    /// and are large).
    pub(crate) fn is_pretrained(&self) -> bool {
        matches!(self, Tokenizer::Pretrained(_))
    }

    /// This tokenizer (same ids) for a run of `task` on `data`: the labels
    /// become the data's.
    pub fn retarget(&self, data: &DatasetContent, task: Task) -> Tokenizer {
        let labels = labels_of(data);
        let mut t = self.clone();
        match &mut t {
            Tokenizer::Word(w) => w.vocab.labels = labels,
            Tokenizer::Char(c) => c.labels = labels,
            Tokenizer::ByteBpe(b) => b.labels = labels,
            Tokenizer::Pretrained(p) => p.retarget(labels, task),
        }
        t
    }

    /// The word tokenizer of a v1 vocabulary (specials when it has
    /// `<pad>`, `<eos>` at 1 and 2).
    pub fn from_vocab(vocab: Vocab) -> Tokenizer {
        let lookup = vocab
            .tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let specials = vocab.tokens.get(1).map(String::as_str) == Some(PAD)
            && vocab.tokens.get(2).map(String::as_str) == Some(EOS);
        Tokenizer::Word(Words {
            vocab,
            lookup,
            specials,
        })
    }

    fn chars(tokens: Vec<String>, counts: Vec<u64>, labels: Vec<String>) -> Result<Tokenizer> {
        if tokens.first().map(String::as_str) != Some(UNK) || tokens.len() != counts.len() {
            return Err(invalid("char tokenizer: bad tokens"));
        }
        let specials = tokens.get(1).map(String::as_str) == Some(PAD)
            && tokens.get(2).map(String::as_str) == Some(EOS);
        let first = if specials { 3 } else { 1 };
        let mut index = HashMap::new();
        for (i, t) in tokens.iter().enumerate().skip(first) {
            let mut cs = t.chars();
            match (cs.next(), cs.next()) {
                (Some(c), None) => {
                    index.insert(c, i as u32);
                }
                _ => {
                    return Err(invalid(format!(
                        "char tokenizer: {t:?} is not one character"
                    )));
                }
            }
        }
        Ok(Tokenizer::Char(Chars {
            tokens,
            counts,
            labels,
            index,
            specials,
        }))
    }

    /// The JSON shipped to agents: the v1 vocabulary JSON for `word`,
    /// `{"kind":"char"|"byte_bpe",…}` for the others.
    pub fn to_json(&self) -> Vec<u8> {
        match self {
            Tokenizer::Word(w) => w.vocab.to_json(),
            Tokenizer::Char(c) => serde_json::to_vec(&Wire::Char {
                tokens: c.tokens.clone(),
                counts: c.counts.clone(),
                labels: c.labels.clone(),
            })
            .expect("serializes"),
            Tokenizer::ByteBpe(b) => serde_json::to_vec(&Wire::ByteBpe {
                merges: b.merges.iter().map(|&(x, y)| [x, y]).collect(),
                counts: b.counts.clone(),
                labels: b.labels.clone(),
            })
            .expect("serializes"),
            Tokenizer::Pretrained(p) => {
                serde_json::to_vec(&Wire::Pretrained(p.wire())).expect("serializes")
            }
        }
    }

    pub fn from_json(bytes: &[u8]) -> Result<Tokenizer> {
        let v: Value = serde_json::from_slice(bytes)?;
        if v.get("kind").is_none() {
            return Ok(Tokenizer::from_vocab(Vocab::from_json(bytes)?));
        }
        match serde_json::from_value::<Wire>(v)? {
            Wire::Char {
                tokens,
                counts,
                labels,
            } => Tokenizer::chars(tokens, counts, labels),
            Wire::ByteBpe {
                merges,
                counts,
                labels,
            } => {
                let b = Bpe::new(
                    merges.iter().map(|m| (m[0], m[1])).collect(),
                    counts,
                    labels,
                )?;
                if b.counts.len() != b.len() {
                    return Err(invalid("byte_bpe tokenizer: counts do not match the ids"));
                }
                Ok(Tokenizer::ByteBpe(b))
            }
            Wire::Pretrained(w) => Ok(Tokenizer::Pretrained(Pretrained::from_wire(w)?)),
        }
    }

    /// BLAKE3 hex of [`Tokenizer::to_json`].
    pub fn id(&self) -> String {
        blake3::hash(&self.to_json()).to_hex().to_string()
    }

    pub fn kind(&self) -> TokenizerKind {
        match self {
            Tokenizer::Word(_) => TokenizerKind::Word,
            Tokenizer::Char(_) => TokenizerKind::Char,
            Tokenizer::ByteBpe(_) => TokenizerKind::ByteBpe,
            Tokenizer::Pretrained(_) => TokenizerKind::Pretrained,
        }
    }

    /// Number of ids (the rows of the embedding table).
    pub fn len(&self) -> usize {
        match self {
            Tokenizer::Word(w) => w.vocab.len(),
            Tokenizer::Char(c) => c.tokens.len(),
            Tokenizer::ByteBpe(b) => b.len(),
            Tokenizer::Pretrained(p) => p.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// True when `<pad>` and `<eos>` have ids of their own.
    pub fn has_specials(&self) -> bool {
        match self {
            Tokenizer::Word(w) => w.specials,
            Tokenizer::Char(c) => c.specials,
            Tokenizer::ByteBpe(_) | Tokenizer::Pretrained(_) => true,
        }
    }

    pub fn pad_id(&self) -> u32 {
        match self {
            Tokenizer::ByteBpe(_) => 0,
            Tokenizer::Pretrained(p) => p.pad_id(),
            _ if self.has_specials() => 1,
            _ => 0,
        }
    }

    pub fn eos_id(&self) -> u32 {
        match self {
            Tokenizer::ByteBpe(_) => 1,
            Tokenizer::Pretrained(p) => p.eos_id(),
            _ if self.has_specials() => 2,
            _ => 0,
        }
    }

    /// The first id of a real token (after `<unk>` and the specials).
    pub fn first_regular_id(&self) -> u32 {
        match self {
            Tokenizer::ByteBpe(_) => 2,
            Tokenizer::Pretrained(_) => 0,
            _ if self.has_specials() => 3,
            _ => 1,
        }
    }

    /// Ids of a text; unknown words or characters are `0` (`<unk>`). A
    /// pretrained tokenizer adds its special tokens, except for a language
    /// model.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            Tokenizer::Word(w) => tokenize(text)
                .iter()
                .map(|t| w.lookup.get(t.as_str()).copied().unwrap_or(0))
                .collect(),
            Tokenizer::Char(c) => text
                .chars()
                .map(|ch| c.index.get(&ch).copied().unwrap_or(0))
                .collect(),
            Tokenizer::ByteBpe(b) => {
                let mut out = Vec::with_capacity(text.len() / 3 + 1);
                b.encode_cached(text, &mut out);
                out
            }
            Tokenizer::Pretrained(p) => p.encode(text),
        }
    }

    /// [`Tokenizer::encode`] cut to `max` tokens. A pretrained tokenizer
    /// drops the end of the text and keeps the special tokens after it.
    pub fn encode_max(&self, text: &str, max: usize) -> Vec<u32> {
        let mut ids = self.encode(text);
        if let Tokenizer::Pretrained(p) = self {
            p.truncate(&mut ids, max);
        } else {
            ids.truncate(max);
        }
        ids
    }

    /// What a pooled model reads for the token `id` alone.
    pub(crate) fn as_text(&self, id: u32) -> Vec<u32> {
        match self {
            Tokenizer::Pretrained(p) => p.wrap(id),
            _ => vec![id],
        }
    }

    /// True for the id of a piece of text: not `<unk>` nor a special token.
    pub(crate) fn is_known(&self, id: u32) -> bool {
        match self {
            Tokenizer::Pretrained(p) => !p.is_special(id),
            _ => id != 0,
        }
    }

    /// The text of ids, specials left out (words joined by spaces).
    pub fn decode(&self, ids: &[u32]) -> String {
        let keep = |i: &&u32| !self.is_special(**i);
        match self {
            Tokenizer::Word(w) => ids
                .iter()
                .filter(keep)
                .map(|&i| w.vocab.tokens.get(i as usize).map_or(UNK, String::as_str))
                .collect::<Vec<_>>()
                .join(" "),
            Tokenizer::Char(c) => ids
                .iter()
                .filter(keep)
                .map(|&i| match i {
                    0 => "\u{FFFD}",
                    i => c.tokens.get(i as usize).map_or("\u{FFFD}", String::as_str),
                })
                .collect(),
            Tokenizer::ByteBpe(b) => {
                let mut bytes = Vec::new();
                for &i in ids.iter().filter(keep) {
                    if let Some(bs) = b.bytes.get(i as usize) {
                        bytes.extend_from_slice(bs);
                    }
                }
                String::from_utf8_lossy(&bytes).into_owned()
            }
            Tokenizer::Pretrained(p) => p.decode(ids),
        }
    }

    /// `<pad>` or `<eos>` (with their own ids).
    pub fn is_special(&self, id: u32) -> bool {
        self.has_specials() && (id == self.pad_id() || id == self.eos_id())
    }

    /// How one id reads (a word, a character, the bytes of a BPE token).
    pub fn token(&self, id: u32) -> String {
        match self {
            Tokenizer::Word(w) => w.vocab.tokens.get(id as usize).cloned().unwrap_or_default(),
            Tokenizer::Char(c) => c.tokens.get(id as usize).cloned().unwrap_or_default(),
            Tokenizer::ByteBpe(b) => match id {
                0 => PAD.to_string(),
                1 => EOS.to_string(),
                i => b
                    .bytes
                    .get(i as usize)
                    .map(|bs| String::from_utf8_lossy(bs).into_owned())
                    .unwrap_or_default(),
            },
            Tokenizer::Pretrained(p) => p.token(id),
        }
    }

    /// The id of a word that is exactly one token, if any (lowercased for
    /// the word tokenizer).
    pub fn word_id(&self, word: &str) -> Option<u32> {
        let ids = match self {
            Tokenizer::Pretrained(p) => p.encode_raw(word),
            Tokenizer::Word(w) => return w.lookup.get(word.to_lowercase().as_str()).copied(),
            _ => self.encode(word),
        };
        match ids.as_slice() {
            [i] if self.is_known(*i) => Some(*i),
            _ => None,
        }
    }

    /// The id of a token as written (no lowercasing), if it is one token.
    pub fn exact_id(&self, token: &str) -> Option<u32> {
        match self {
            Tokenizer::Word(w) => w.lookup.get(token).copied(),
            _ => self.word_id(token),
        }
    }

    /// Occurrences of each id in the training split (`counts[0]`: what was
    /// left out as `<unk>` for word and char).
    pub fn counts(&self) -> &[u64] {
        match self {
            Tokenizer::Word(w) => &w.vocab.counts,
            Tokenizer::Char(c) => &c.counts,
            Tokenizer::ByteBpe(b) => &b.counts,
            // SGNS is the only user of the counts, and it takes no base.
            Tokenizer::Pretrained(_) => &[],
        }
    }

    /// Classifier labels, sorted (empty for other datasets).
    pub fn labels(&self) -> &[String] {
        match self {
            Tokenizer::Word(w) => &w.vocab.labels,
            Tokenizer::Char(c) => &c.labels,
            Tokenizer::ByteBpe(b) => &b.labels,
            Tokenizer::Pretrained(p) => &p.labels,
        }
    }

    pub fn label_index(&self, label: &str) -> Option<usize> {
        self.labels()
            .binary_search_by(|l| l.as_str().cmp(label))
            .ok()
    }

    /// The v1 vocabulary of a word tokenizer.
    pub fn as_vocab(&self) -> Option<&Vocab> {
        match self {
            Tokenizer::Word(w) => Some(&w.vocab),
            _ => None,
        }
    }
}

impl Bpe {
    fn new(merges: Vec<(u32, u32)>, counts: Vec<u64>, labels: Vec<String>) -> Result<Bpe> {
        let mut bytes: Vec<Vec<u8>> = vec![Vec::new(), Vec::new()];
        bytes.extend((0..=255u8).map(|b| vec![b]));
        let mut ranks = HashMap::with_capacity(merges.len());
        for (r, &(a, b)) in merges.iter().enumerate() {
            let next = BPE_BASE as usize + r;
            if (a as usize) >= next || (b as usize) >= next || a < 2 || b < 2 {
                return Err(invalid(format!("byte_bpe tokenizer: bad merge {r}")));
            }
            let mut t = bytes[a as usize].clone();
            t.extend_from_slice(&bytes[b as usize]);
            bytes.push(t);
            ranks.insert((a, b), r as u32);
        }
        Ok(Bpe {
            merges,
            counts,
            labels,
            ranks,
            bytes,
            cache: Mutex::new(HashMap::new()),
        })
    }

    fn len(&self) -> usize {
        BPE_BASE as usize + self.merges.len()
    }

    /// Applies the merges to one piece, lowest rank first.
    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mut w: Vec<u32> = piece.bytes().map(|b| u32::from(b) + 2).collect();
        while w.len() >= 2 {
            let mut best: Option<u32> = None;
            for p in w.windows(2) {
                if let Some(&r) = self.ranks.get(&(p[0], p[1]))
                    && best.is_none_or(|b| r < b)
                {
                    best = Some(r);
                }
            }
            let Some(r) = best else { break };
            let (a, b) = self.merges[r as usize];
            let id = BPE_BASE + r;
            let mut i = 0;
            let mut j = 0;
            while i < w.len() {
                if i + 1 < w.len() && w[i] == a && w[i + 1] == b {
                    w[j] = id;
                    i += 2;
                } else {
                    w[j] = w[i];
                    i += 1;
                }
                j += 1;
            }
            w.truncate(j);
        }
        out.extend_from_slice(&w);
    }

    fn encode_cached(&self, text: &str, out: &mut Vec<u32>) {
        let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
        for p in split_pieces(text) {
            if let Some(ids) = cache.get(p) {
                out.extend_from_slice(ids);
                continue;
            }
            let start = out.len();
            self.encode_piece(p, out);
            if cache.len() >= PIECE_CACHE {
                cache.clear();
            }
            cache.insert(p.to_string(), out[start..].to_vec());
        }
    }
}

/// Pieces of a text for BPE: an optional leading space plus a run of
/// letters/digits, or a single other character.
pub(crate) fn split_pieces(text: &str) -> impl Iterator<Item = &str> {
    let mut rest = text;
    std::iter::from_fn(move || {
        let c = rest.chars().next()?;
        let word_from = if c == ' ' {
            rest[1..]
                .chars()
                .next()
                .filter(|n| n.is_alphanumeric())
                .map(|_| 1)
        } else if c.is_alphanumeric() {
            Some(0)
        } else {
            None
        };
        let end = match word_from {
            Some(s) => rest[s..]
                .char_indices()
                .find(|(_, n)| !n.is_alphanumeric())
                .map_or(rest.len(), |(i, _)| s + i),
            None => c.len_utf8(),
        };
        let (piece, tail) = rest.split_at(end);
        rest = tail;
        Some(piece)
    })
}

/// BPE merges over pieces with their counts, until `target` ids.
fn learn_merges(pieces: &HashMap<String, u64>, target: usize) -> Vec<(u32, u32)> {
    let mut sorted: Vec<(&String, &u64)> = pieces.iter().filter(|(p, _)| p.len() >= 2).collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0));
    let mut words: Vec<Vec<u32>> = sorted
        .iter()
        .map(|(p, _)| p.bytes().map(|b| u32::from(b) + 2).collect())
        .collect();
    let counts: Vec<i64> = sorted.iter().map(|(_, n)| **n as i64).collect();
    let mut pair_count: HashMap<(u32, u32), i64> = HashMap::new();
    let mut pair_words: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
    for (wi, w) in words.iter().enumerate() {
        for p in w.windows(2) {
            *pair_count.entry((p[0], p[1])).or_default() += counts[wi];
            pair_words.entry((p[0], p[1])).or_default().push(wi as u32);
        }
    }
    let mut heap: BinaryHeap<(i64, Reverse<u32>, Reverse<u32>)> = pair_count
        .iter()
        .map(|(&(a, b), &n)| (n, Reverse(a), Reverse(b)))
        .collect();
    let mut merges = Vec::new();
    let mut changed: Vec<(u32, u32)> = Vec::new();
    while (BPE_BASE as usize) + merges.len() < target {
        let Some((n, Reverse(a), Reverse(b))) = heap.pop() else {
            break;
        };
        if pair_count.get(&(a, b)).copied().unwrap_or(0) != n {
            continue; // stale: the current count has its own entry
        }
        if n < MIN_PAIR_COUNT {
            break;
        }
        let id = BPE_BASE + merges.len() as u32;
        merges.push((a, b));
        let mut ws = pair_words.remove(&(a, b)).unwrap_or_default();
        ws.sort_unstable();
        ws.dedup();
        changed.clear();
        for wi in ws {
            let w = &mut words[wi as usize];
            if !w.windows(2).any(|p| p[0] == a && p[1] == b) {
                continue;
            }
            let c = counts[wi as usize];
            for p in w.windows(2) {
                *pair_count.get_mut(&(p[0], p[1])).expect("counted") -= c;
                changed.push((p[0], p[1]));
            }
            let mut i = 0;
            let mut j = 0;
            while i < w.len() {
                if i + 1 < w.len() && w[i] == a && w[i + 1] == b {
                    w[j] = id;
                    i += 2;
                } else {
                    w[j] = w[i];
                    i += 1;
                }
                j += 1;
            }
            w.truncate(j);
            for p in w.windows(2) {
                *pair_count.entry((p[0], p[1])).or_default() += c;
                pair_words.entry((p[0], p[1])).or_default().push(wi);
                changed.push((p[0], p[1]));
            }
        }
        pair_count.remove(&(a, b));
        changed.sort_unstable();
        changed.dedup();
        for &(x, y) in &changed {
            if let Some(&n) = pair_count.get(&(x, y))
                && n > 0
            {
                heap.push((n, Reverse(x), Reverse(y)));
            }
        }
    }
    merges
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::from_source;
    use cav_studio_proto::DatasetSource;

    fn text(t: &str) -> DatasetContent {
        from_source(
            DatasetKind::Text,
            &DatasetSource::Text {
                text: t.into(),
                split: Default::default(),
            },
            0.0,
            0,
        )
        .unwrap()
    }

    fn spec(kind: TokenizerKind, n: u32) -> TokenizerSpec {
        TokenizerSpec {
            kind,
            vocab_size: n,
        }
    }

    const P: VocabParams = VocabParams {
        min_count: 1,
        max_size: 0,
    };

    #[test]
    fn pieces_split_words_with_their_leading_space() {
        let p: Vec<&str> = split_pieces("Hola, mundo  42! ¿Qué tal?\n a").collect();
        assert_eq!(
            p,
            [
                "Hola", ",", " mundo", " ", " 42", "!", " ", "¿", "Qué", " tal", "?", "\n", " a"
            ]
        );
        assert_eq!(split_pieces("").count(), 0);
        assert_eq!(split_pieces(" ").collect::<Vec<_>>(), [" "]);
        assert_eq!(split_pieces("ab").collect::<Vec<_>>(), ["ab"]);
        let s = "x, y z  ñandú.\t";
        assert_eq!(split_pieces(s).collect::<String>(), s);
    }

    #[test]
    fn bpe_merges_in_frequency_order_with_ties_by_ids() {
        // Pieces: "ab" ×1, " ab" ×2, " cd" ×3, " abab" ×1. Pairs: (a,b) 5,
        // (␠,a) 3, (␠,c) 3, (c,d) 3, (b,a) 1.
        // 1. (a,b) → 258. Now (␠,258) 3, (␠,c) 3, (c,d) 3, (258,258) 1.
        // 2. Ties at 3 go to the lower first id (␠), then the lower second id
        //    (c < 258): (␠,c) → 259. Now (259,d) 3.
        // 3. (␠,258) → 260 (␠ < 259). 4. (259,d) → 261. Then nothing twice.
        let d = text("ab ab ab cd cd cd abab");
        let t =
            Tokenizer::build(&d, &spec(TokenizerKind::ByteBpe, 300), &P, Task::CausalLm).unwrap();
        let Tokenizer::ByteBpe(b) = &t else { panic!() };
        let id = |c: char| c as u32 + 2;
        let sp = id(' ');
        assert_eq!(
            b.merges,
            [(id('a'), id('b')), (sp, id('c')), (sp, 258), (259, id('d'))]
        );
        assert_eq!(t.len(), 262);
        assert_eq!(t.encode("ab ab cd abab"), [258, 260, 261, 260, 258]);
        assert_eq!(t.token(261), " cd");
        assert_eq!(t.counts()[261], 3);
        // Round trip and determinism.
        for s in ["ab ab ab cd cd cd abab", "zzz, ¿qué?", ""] {
            assert_eq!(t.decode(&t.encode(s)), s);
        }
        let again =
            Tokenizer::build(&d, &spec(TokenizerKind::ByteBpe, 300), &P, Task::CausalLm).unwrap();
        assert_eq!(again.to_json(), t.to_json());
        let back = Tokenizer::from_json(&t.to_json()).unwrap();
        assert_eq!(back.encode("abab cd"), t.encode("abab cd"));
        assert_eq!(back.counts(), t.counts());
        assert_eq!((t.pad_id(), t.eos_id()), (0, 1));
        assert_eq!(t.decode(&[0, 258, 1]), "ab");
    }

    #[test]
    fn bpe_hand_example() {
        // pieces: "aab" ×4, "ab" ×2  → pairs (a,a) 4, (a,b) 6 → merge (a,b) = 258;
        // then "a"+258 ×4 → merge (a, 258) = 259; then nothing seen twice.
        let d = text("aab aab aab aab\nab\nab");
        let t =
            Tokenizer::build(&d, &spec(TokenizerKind::ByteBpe, 1000), &P, Task::CausalLm).unwrap();
        let Tokenizer::ByteBpe(b) = &t else { panic!() };
        let a = 'a' as u32 + 2;
        let bb = 'b' as u32 + 2;
        let sp = ' ' as u32 + 2;
        assert_eq!(b.merges[0], (a, bb));
        assert_eq!(b.merges[1], (a, 258));
        // " aab" ×3: after the first two merges (sp, 259) ×3.
        assert_eq!(b.merges[2], (sp, 259));
        assert_eq!(b.merges.len(), 3);
        assert_eq!(t.encode("aab aab"), [259, 260]);
        assert_eq!(t.token(260), " aab");
        assert_eq!(t.counts()[260], 3);
        // vocab_size caps the merges.
        let small =
            Tokenizer::build(&d, &spec(TokenizerKind::ByteBpe, 259), &P, Task::CausalLm).unwrap();
        assert_eq!(small.len(), 259);
        assert!(
            Tokenizer::build(&d, &spec(TokenizerKind::ByteBpe, 10), &P, Task::CausalLm).is_err()
        );
    }

    #[test]
    fn bpe_is_fast_enough_for_megabytes() {
        let mut s = String::new();
        let words = [
            "había", "una", "vez", "tortuga", "que", "quería", "volar", "su", "amigo", "pájaro",
            "le", "ayudó", "the", "little", "fox", "found", "a", "friend",
        ];
        let mut x = 7u64;
        while s.len() < 2_000_000 {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s.push_str(words[(x >> 33) as usize % words.len()]);
            s.push(if (x >> 20).is_multiple_of(13) {
                '\n'
            } else {
                ' '
            });
        }
        let d = text(&s);
        let t0 = std::time::Instant::now();
        let t =
            Tokenizer::build(&d, &spec(TokenizerKind::ByteBpe, 4096), &P, Task::CausalLm).unwrap();
        let built = t0.elapsed();
        let t1 = std::time::Instant::now();
        let n: usize = d
            .records
            .iter()
            .map(|r| t.encode(r.value["text"].as_str().unwrap()).len())
            .sum();
        println!(
            "bpe on {} bytes: build {built:?}, encode {:?}, {} ids, {n} tokens",
            s.len(),
            t1.elapsed(),
            t.len()
        );
        assert!(built.as_secs_f64() < 30.0);
    }

    #[test]
    fn word_and_char_tokenizers() {
        let d = text("El gato, el perro.\nel gato");
        let w = Tokenizer::build(&d, &TokenizerSpec::default(), &P, Task::EmbeddingSgns).unwrap();
        let v1 = Vocab::build(&d, &P);
        assert_eq!(w.to_json(), v1.to_json(), "v1 bytes for v1 tasks");
        assert_eq!(w.id(), v1.id());
        assert_eq!((w.pad_id(), w.eos_id(), w.first_regular_id()), (0, 0, 1));
        assert_eq!(w.encode("EL Gato zorro"), [1, 2, 0]);

        let lm = Tokenizer::build(&d, &TokenizerSpec::default(), &P, Task::CausalLm).unwrap();
        assert_eq!(lm.token(1), PAD);
        assert_eq!((lm.pad_id(), lm.eos_id(), lm.first_regular_id()), (1, 2, 3));
        assert_eq!(lm.encode("el gato"), [3, 4]);
        assert_eq!(lm.decode(&[3, 4, 2, 1]), "el gato");
        let back = Tokenizer::from_json(&lm.to_json()).unwrap();
        assert!(back.has_specials());
        assert_eq!(back, lm);

        let c = Tokenizer::build(
            &d,
            &spec(TokenizerKind::Char, 0),
            &VocabParams {
                min_count: 2,
                max_size: 0,
            },
            Task::CausalLm,
        )
        .unwrap();
        assert_eq!(c.token(0), UNK);
        assert_eq!((c.pad_id(), c.eos_id()), (1, 2));
        // 'e', 'l', ' ', 'o', 'g', 'a', 't', 'r'… seen twice or more; 'E' and ',' once.
        assert_eq!(c.encode("E")[0], 0);
        assert_eq!(c.decode(&c.encode("el gato")), "el gato");
        let back = Tokenizer::from_json(&c.to_json()).unwrap();
        assert_eq!(back.encode("el gato"), c.encode("el gato"));
        assert!(
            Tokenizer::from_json(br#"{"kind":"char","tokens":["x"],"counts":[1],"labels":[]}"#)
                .is_err()
        );
        assert!(Tokenizer::from_json(br#"{"kind":"nope"}"#).is_err());
    }
}
