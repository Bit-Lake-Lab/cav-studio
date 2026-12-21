//! The vocabulary of a run: words by frequency, index 0 = `<unk>`.

use std::collections::{BTreeSet, HashMap};

use cav_studio_proto::{DatasetKind, VocabParams};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::data::{DatasetContent, text_of, tokenize};
use crate::{Result, invalid};

/// The unknown word, always at index 0.
pub const UNK: &str = "<unk>";

/// Built once per run by the control and shipped to the agents as JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Vocab {
    /// Index 0 is [`UNK`]; then by count descending, ties by word.
    pub tokens: Vec<String>,
    /// Occurrences in the training split; `counts[0]` counts the words left
    /// out (below `min_count` or past `max_size`).
    pub counts: Vec<u64>,
    /// Classifier labels, sorted (empty for other datasets).
    pub labels: Vec<String>,
}

impl Vocab {
    /// Counts the words of the training split (held-out records do not
    /// count). Keeps words seen at least `min_count` times (0 means 1), and
    /// at most `max_size` entries including `<unk>` (0 means no limit).
    /// Labels come from every record, so a label seen only in the held-out
    /// split still has an index.
    pub fn build(data: &DatasetContent, params: &VocabParams) -> Vocab {
        let mut counts: HashMap<String, u64> = HashMap::new();
        for rec in data.records.iter().filter(|r| !r.holdout) {
            for w in tokenize(&text_of(&rec.value)) {
                *counts.entry(w).or_default() += 1;
            }
        }
        let mut words: Vec<(String, u64)> = counts.into_iter().collect();
        words.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let min = u64::from(params.min_count.max(1));
        let cap = if params.max_size == 0 {
            usize::MAX
        } else {
            params.max_size as usize
        };
        let mut tokens = vec![UNK.to_string()];
        let mut out_counts = vec![0u64];
        for (w, c) in words {
            if c >= min && tokens.len() < cap && w != UNK {
                tokens.push(w);
                out_counts.push(c);
            } else {
                out_counts[0] += c;
            }
        }
        let labels = if data.kind == DatasetKind::Labeled {
            data.records
                .iter()
                .filter_map(|r| r.value.get("label").and_then(Value::as_str))
                .map(str::to_string)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect()
        } else {
            Vec::new()
        };
        Vocab {
            tokens,
            counts: out_counts,
            labels,
        }
    }

    pub fn to_json(&self) -> Vec<u8> {
        serde_json::to_vec(self).expect("a vocabulary always serializes")
    }

    pub fn from_json(bytes: &[u8]) -> Result<Vocab> {
        let v: Vocab = serde_json::from_slice(bytes)?;
        if v.tokens.first().map(String::as_str) != Some(UNK) {
            return Err(invalid("vocabulary: index 0 must be <unk>"));
        }
        if v.tokens.len() != v.counts.len() {
            return Err(invalid("vocabulary: tokens and counts differ in length"));
        }
        Ok(v)
    }

    /// BLAKE3 hex of [`Vocab::to_json`].
    pub fn id(&self) -> String {
        blake3::hash(&self.to_json()).to_hex().to_string()
    }

    /// Entries including `<unk>`.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// word → index.
    pub fn lookup(&self) -> HashMap<&str, u32> {
        self.tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.as_str(), i as u32))
            .collect()
    }

    /// The indices of a text's words, unknown words as 0.
    pub fn encode(&self, lookup: &HashMap<&str, u32>, text: &str) -> Vec<u32> {
        tokenize(text)
            .iter()
            .map(|w| lookup.get(w.as_str()).copied().unwrap_or(0))
            .collect()
    }

    pub fn label_index(&self, label: &str) -> Option<usize> {
        self.labels.binary_search_by(|l| l.as_str().cmp(label)).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::from_source;
    use cav_studio_proto::DatasetSource;

    #[test]
    fn builds_by_frequency_and_round_trips() {
        let src = DatasetSource::Text {
            text: "b a b c\na b b\nd\nzzz zzz zzz zzz zzz".into(),
            split: Default::default(),
        };
        let mut data = from_source(DatasetKind::Text, &src, 0.0, 0).unwrap();
        data.records[3].holdout = true; // its words must not count
        let v = Vocab::build(
            &data,
            &VocabParams {
                min_count: 2,
                max_size: 10,
            },
        );
        assert_eq!(v.tokens, ["<unk>", "b", "a"]);
        assert_eq!(v.counts, [2, 4, 2]); // c and d left out
        let back = Vocab::from_json(&v.to_json()).unwrap();
        assert_eq!(back, v);
        assert_eq!(back.id(), v.id());
        assert_eq!(v.id().len(), 64);
        let l = v.lookup();
        assert_eq!(v.encode(&l, "A b Q"), [2, 1, 0]);

        let small = Vocab::build(
            &data,
            &VocabParams {
                min_count: 1,
                max_size: 2,
            },
        );
        assert_eq!(small.tokens, ["<unk>", "b"]);
        assert_eq!(small.counts, [4, 4]);
    }

    #[test]
    fn labels_are_sorted_and_indexed() {
        let src = DatasetSource::Jsonl {
            jsonl: "{\"text\":\"x\",\"label\":\"zeta\"}\n{\"text\":\"y\",\"label\":\"alpha\"}"
                .into(),
        };
        let data = from_source(DatasetKind::Labeled, &src, 0.5, 0).unwrap();
        let v = Vocab::build(
            &data,
            &VocabParams {
                min_count: 1,
                max_size: 0,
            },
        );
        assert_eq!(v.labels, ["alpha", "zeta"]);
        assert_eq!(v.label_index("zeta"), Some(1));
        assert_eq!(v.label_index("nope"), None);
        assert!(Vocab::from_json(b"{\"tokens\":[\"a\"],\"counts\":[1],\"labels\":[]}").is_err());
    }
}
