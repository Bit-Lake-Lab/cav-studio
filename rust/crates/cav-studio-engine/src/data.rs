//! Datasets: records, their held-out split, versions made by operations, and
//! the JSONL wire format of the agents.
//!
//! A version is named by its content: `v_` + the first 16 hex digits of the
//! BLAKE3 of its canonical JSONL ([`to_jsonl`]). The same records with the
//! same split always get the same id, whatever made them.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use cav_studio_proto::{
    DatasetKind, DatasetOp, DatasetPreview, DatasetSource, DatasetStats, PreviewRecord, VersionId,
};
use serde_json::{Map, Value};

use crate::rnd;
use crate::{Result, invalid};

pub mod synth;

/// One record and its split.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    /// `{"text"}`, `{"a", "b"}` or `{"text", "label"}` according to the kind,
    /// with string values and no other field.
    pub value: Value,
    pub holdout: bool,
}

/// The content of one dataset version.
#[derive(Debug, Clone, PartialEq)]
pub struct DatasetContent {
    pub kind: DatasetKind,
    pub records: Vec<Record>,
    /// word → group, for synthetic data (empty otherwise). Not part of the
    /// JSONL nor of the version id.
    pub categories: BTreeMap<String, String>,
}

/// Lowercase words: runs of letters and digits (an apostrophe inside a word
/// is kept, as in `don't`).
pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, out: &mut Vec<String>| {
        let w = cur.trim_end_matches('\'');
        if !w.is_empty() {
            out.push(w.to_string());
        }
        cur.clear();
    };
    for c in text.chars() {
        if c.is_alphanumeric() || (c == '\'' && !cur.is_empty()) {
            cur.extend(c.to_lowercase());
        } else if !cur.is_empty() {
            flush(&mut cur, &mut out);
        }
    }
    flush(&mut cur, &mut out);
    out
}

/// The text of a record for tokenization: `text`, or `a + " " + b` for pairs.
pub fn text_of(value: &Value) -> String {
    if let Some(t) = value.get("text").and_then(Value::as_str) {
        return t.to_string();
    }
    let a = value.get("a").and_then(Value::as_str).unwrap_or("");
    let b = value.get("b").and_then(Value::as_str).unwrap_or("");
    format!("{a} {b}")
}

/// Builds the first version of a dataset from its source and draws its
/// held-out split (`holdout_fraction` of the records, chosen with `seed`).
pub fn from_source(
    kind: DatasetKind,
    source: &DatasetSource,
    holdout_fraction: f64,
    seed: u64,
) -> Result<DatasetContent> {
    check_fraction("holdout fraction", holdout_fraction, false)?;
    let mut content = match source {
        DatasetSource::Text { text, .. } => {
            if kind != DatasetKind::Text {
                return Err(invalid(
                    "a plain-text source makes text datasets only; use JSONL for pairs or labeled records",
                ));
            }
            let records = text
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(|l| Record {
                    value: record_value(&[("text", l)]),
                    holdout: false,
                })
                .collect();
            DatasetContent {
                kind,
                records,
                categories: BTreeMap::new(),
            }
        }
        DatasetSource::Jsonl { jsonl } => {
            let mut records = Vec::new();
            for (i, line) in jsonl.lines().enumerate() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let v: Value = serde_json::from_str(line)
                    .map_err(|e| invalid(format!("line {}: not JSON: {e}", i + 1)))?;
                let value =
                    normalize(kind, &v).map_err(|e| invalid(format!("line {}: {e}", i + 1)))?;
                records.push(Record {
                    value,
                    holdout: false,
                });
            }
            DatasetContent {
                kind,
                records,
                categories: BTreeMap::new(),
            }
        }
        DatasetSource::Synthetic {
            generator,
            records,
            seed,
        } => {
            if generator != "semantic_toy" {
                return Err(invalid(format!(
                    "unknown generator {generator:?}; available: semantic_toy"
                )));
            }
            if *records == 0 || *records > 1_000_000 {
                return Err(invalid("a synthetic dataset needs 1 to 1,000,000 records"));
            }
            synth::semantic_toy(kind, *records, *seed)
        }
        DatasetSource::Files { .. } | DatasetSource::Path { .. } => {
            return Err(invalid("file and path sources are not supported yet"));
        }
    };
    if content.records.is_empty() {
        return Err(invalid("the source has no records"));
    }
    draw_holdout(&mut content.records, holdout_fraction, seed);
    Ok(content)
}

/// Applies operations in order and returns the new content. The categories
/// are kept.
pub fn apply(content: &DatasetContent, ops: &[DatasetOp]) -> Result<DatasetContent> {
    let mut records = content.records.clone();
    for op in ops {
        records = match op {
            DatasetOp::Subsample { fraction, seed } => {
                check_fraction("subsample fraction", *fraction, true)?;
                let mut r = rnd::rng(*seed, "subsample");
                records
                    .into_iter()
                    .filter(|_| rnd::unit(&mut r) < *fraction)
                    .collect()
            }
            DatasetOp::Shuffle { seed } => {
                let mut r = rnd::rng(*seed, "shuffle");
                rnd::shuffle(&mut r, &mut records);
                records
            }
            DatasetOp::Filter {
                contains,
                regex,
                exclude,
            } => {
                let re = match regex {
                    Some(p) => Some(
                        regex::Regex::new(p)
                            .map_err(|e| invalid(format!("bad regex {p:?}: {e}")))?,
                    ),
                    None => None,
                };
                if contains.is_none() && re.is_none() {
                    return Err(invalid("a filter needs `contains` or `regex`"));
                }
                records
                    .into_iter()
                    .filter(|rec| {
                        let text = text_of(&rec.value);
                        let hit = contains.as_deref().is_some_and(|c| text.contains(c))
                            || re.as_ref().is_some_and(|re| re.is_match(&text));
                        hit != *exclude
                    })
                    .collect()
            }
            DatasetOp::Dedup => {
                let mut seen = HashSet::new();
                records
                    .into_iter()
                    .filter(|rec| seen.insert(canonical(&rec.value)))
                    .collect()
            }
            DatasetOp::Lowercase => records
                .into_iter()
                .map(|rec| Record {
                    value: map_text_fields(&rec.value, |s| s.to_lowercase()),
                    holdout: rec.holdout,
                })
                .collect(),
            DatasetOp::Holdout { fraction, seed } => {
                check_fraction("holdout fraction", *fraction, false)?;
                draw_holdout(&mut records, *fraction, *seed);
                records
            }
            DatasetOp::WordDropout { p, copies, seed } => {
                check_fraction("word dropout p", *p, false)?;
                if *copies > 100 {
                    return Err(invalid("word dropout makes at most 100 copies per record"));
                }
                let mut r = rnd::rng(*seed, "word_dropout");
                let mut out = Vec::with_capacity(records.len() * (1 + *copies as usize));
                for rec in records {
                    let noisy = !rec.holdout;
                    let value = rec.value.clone();
                    out.push(rec);
                    if noisy {
                        for _ in 0..*copies {
                            let v = map_text_fields(&value, |s| drop_words(s, *p, &mut r));
                            out.push(Record {
                                value: v,
                                holdout: false,
                            });
                        }
                    }
                }
                out
            }
        };
    }
    Ok(DatasetContent {
        kind: content.kind,
        records,
        categories: content.categories.clone(),
    })
}

pub fn stats(content: &DatasetContent) -> DatasetStats {
    let mut tokens = 0u64;
    let mut distinct = BTreeSet::new();
    let mut holdout = 0u64;
    for rec in &content.records {
        let words = tokenize(&text_of(&rec.value));
        tokens += words.len() as u64;
        distinct.extend(words);
        holdout += u64::from(rec.holdout);
    }
    let records = content.records.len() as u64;
    DatasetStats {
        records,
        train_records: records - holdout,
        holdout_records: holdout,
        tokens,
        distinct_words: distinct.len() as u64,
        bytes: to_jsonl(content).len() as u64,
    }
}

/// `v_` + 16 hex digits of the BLAKE3 of [`to_jsonl`].
pub fn version_id(content: &DatasetContent) -> VersionId {
    let h = blake3::hash(&to_jsonl(content));
    format!("v_{}", &h.to_hex()[..16])
}

/// Canonical JSONL, the agents' wire format: one line per record,
/// `{"h":<holdout>,"r":<record>}`, keys sorted, no spaces, `\n` after each
/// line. Categories are not included.
pub fn to_jsonl(content: &DatasetContent) -> Vec<u8> {
    let mut out = String::new();
    for rec in &content.records {
        out.push_str("{\"h\":");
        out.push_str(if rec.holdout { "true" } else { "false" });
        out.push_str(",\"r\":");
        write_canonical(&rec.value, &mut out);
        out.push_str("}\n");
    }
    out.into_bytes()
}

/// Reads [`to_jsonl`]'s format (`h` may be missing: training record).
pub fn from_jsonl(kind: DatasetKind, bytes: &[u8]) -> Result<DatasetContent> {
    let text = std::str::from_utf8(bytes).map_err(|_| invalid("dataset JSONL is not UTF-8"))?;
    let mut records = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(line)
            .map_err(|e| invalid(format!("line {}: not JSON: {e}", i + 1)))?;
        let r = v
            .get("r")
            .ok_or_else(|| invalid(format!("line {}: no \"r\"", i + 1)))?;
        let holdout = v.get("h").and_then(Value::as_bool).unwrap_or(false);
        let value = normalize(kind, r).map_err(|e| invalid(format!("line {}: {e}", i + 1)))?;
        records.push(Record { value, holdout });
    }
    Ok(DatasetContent {
        kind,
        records,
        categories: BTreeMap::new(),
    })
}

/// The first `limit` records and up to 50 categories.
pub fn preview(content: &DatasetContent, limit: usize) -> DatasetPreview {
    DatasetPreview {
        version: version_id(content),
        records: content
            .records
            .iter()
            .take(limit)
            .enumerate()
            .map(|(i, r)| PreviewRecord {
                index: i as u64,
                record: r.value.clone(),
                holdout: r.holdout,
            })
            .collect(),
        next_cursor: None,
        total: Some(content.records.len() as u64),
        categories: content
            .categories
            .iter()
            .take(50)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
    }
}

// ───────────────────────────── helpers ─────────────────────────────

pub(crate) fn record_value(fields: &[(&str, &str)]) -> Value {
    let mut m = Map::new();
    for (k, v) in fields {
        m.insert((*k).to_string(), Value::String((*v).to_string()));
    }
    Value::Object(m)
}

/// Checks a record against its kind and keeps only its fields.
fn normalize(kind: DatasetKind, v: &Value) -> std::result::Result<Value, String> {
    let s = |name: &str| -> std::result::Result<String, String> {
        match v.get(name) {
            Some(Value::String(s)) => Ok(s.clone()),
            Some(_) => Err(format!("\"{name}\" must be a string")),
            None => Err(format!("missing \"{name}\"")),
        }
    };
    match kind {
        DatasetKind::Text => {
            if let Value::String(t) = v {
                return Ok(record_value(&[("text", t)]));
            }
            Ok(record_value(&[("text", &s("text")?)]))
        }
        DatasetKind::Pairs => Ok(record_value(&[("a", &s("a")?), ("b", &s("b")?)])),
        DatasetKind::Labeled => {
            let label = match v.get("label") {
                Some(Value::String(l)) => l.clone(),
                Some(Value::Number(n)) => n.to_string(),
                Some(Value::Bool(b)) => b.to_string(),
                Some(_) => return Err("\"label\" must be a string".into()),
                None => return Err("missing \"label\"".into()),
            };
            if label.is_empty() {
                return Err("\"label\" is empty".into());
            }
            Ok(record_value(&[("text", &s("text")?), ("label", &label)]))
        }
    }
}

fn check_fraction(what: &str, f: f64, allow_one: bool) -> Result<()> {
    let ok = f.is_finite() && f >= 0.0 && if allow_one { f <= 1.0 } else { f < 1.0 };
    if ok {
        Ok(())
    } else if allow_one {
        Err(invalid(format!("{what} must be in [0, 1]")))
    } else {
        Err(invalid(format!("{what} must be in [0, 1)")))
    }
}

/// Marks exactly `round(n × fraction)` records as held out (at least one
/// when `fraction > 0` and there are two or more records, and never all).
pub(crate) fn draw_holdout(records: &mut [Record], fraction: f64, seed: u64) {
    let n = records.len();
    let mut count = (n as f64 * fraction).round() as usize;
    if fraction > 0.0 && count == 0 && n >= 2 {
        count = 1;
    }
    if n >= 1 && count >= n {
        count = n - 1;
    }
    let mut idx: Vec<usize> = (0..n).collect();
    let mut r = rnd::rng(seed, "holdout");
    rnd::shuffle(&mut r, &mut idx);
    for rec in records.iter_mut() {
        rec.holdout = false;
    }
    for &i in &idx[..count] {
        records[i].holdout = true;
    }
}

fn map_text_fields(v: &Value, mut f: impl FnMut(&str) -> String) -> Value {
    let mut out = v.clone();
    if let Value::Object(m) = &mut out {
        for key in ["text", "a", "b"] {
            if let Some(Value::String(s)) = m.get_mut(key) {
                *s = f(s);
            }
        }
    }
    out
}

fn drop_words(s: &str, p: f64, r: &mut rnd::Rng) -> String {
    let words: Vec<&str> = s.split_whitespace().collect();
    if words.is_empty() {
        return String::new();
    }
    let kept: Vec<&str> = words
        .iter()
        .copied()
        .filter(|_| rnd::unit(r) >= p)
        .collect();
    if kept.is_empty() {
        return words[rnd::below(r, words.len())].to_string();
    }
    kept.join(" ")
}

fn canonical(v: &Value) -> String {
    let mut s = String::new();
    write_canonical(v, &mut s);
    s
}

/// JSON with object keys sorted at every level, whatever map type serde_json
/// was built with.
fn write_canonical(v: &Value, out: &mut String) {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).expect("strings serialize"));
                out.push(':');
                write_canonical(&m[k], out);
            }
            out.push('}');
        }
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(x, out);
            }
            out.push(']');
        }
        other => out.push_str(&serde_json::to_string(other).expect("scalars serialize")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text_source(lines: &[&str]) -> DatasetSource {
        DatasetSource::Text {
            text: lines.join("\n"),
            split: Default::default(),
        }
    }

    #[test]
    fn tokenize_lowercases_words() {
        assert_eq!(
            tokenize("The Cat, don't RUN! 42x 'quoted'"),
            ["the", "cat", "don't", "run", "42x", "quoted"]
        );
        assert!(tokenize("  ,.; ").is_empty());
    }

    #[test]
    fn text_source_skips_empty_lines_and_draws_holdout() {
        let src = text_source(&["a b", "", "  c d  ", "e", "f", "g", "h", "i", "j", "k", "l"]);
        let c = from_source(DatasetKind::Text, &src, 0.2, 1).unwrap();
        assert_eq!(c.records.len(), 10);
        assert_eq!(c.records[1].value["text"], "c d");
        assert_eq!(c.records.iter().filter(|r| r.holdout).count(), 2);
        let s = stats(&c);
        assert_eq!((s.records, s.train_records, s.holdout_records), (10, 8, 2));
        assert_eq!(s.tokens, 12);
        assert_eq!(s.distinct_words, 12);
    }

    #[test]
    fn jsonl_source_validates_records() {
        let ok = DatasetSource::Jsonl {
            jsonl:
                "{\"text\":\"hi there\",\"label\":3,\"extra\":1}\n{\"label\":\"x\",\"text\":\"yo\"}"
                    .into(),
        };
        let c = from_source(DatasetKind::Labeled, &ok, 0.0, 0).unwrap();
        assert_eq!(
            c.records[0].value,
            serde_json::json!({"text": "hi there", "label": "3"})
        );
        let bad = DatasetSource::Jsonl {
            jsonl: "{\"a\":\"x\"}".into(),
        };
        let err = from_source(DatasetKind::Pairs, &bad, 0.1, 0).unwrap_err();
        assert!(err.to_string().contains("missing \"b\""), "{err}");
    }

    #[test]
    fn version_id_is_stable_and_content_addressed() {
        let src = text_source(&["one two", "three four", "five six"]);
        let a = from_source(DatasetKind::Text, &src, 0.34, 9).unwrap();
        let b = from_source(DatasetKind::Text, &src, 0.34, 9).unwrap();
        let id = version_id(&a);
        assert_eq!(id, version_id(&b));
        assert!(id.starts_with("v_") && id.len() == 18);
        // A different split or a different record changes the id.
        let c = apply(
            &a,
            &[DatasetOp::Holdout {
                fraction: 0.34,
                seed: 10,
            }],
        )
        .unwrap();
        if c.records
            .iter()
            .map(|r| r.holdout)
            .ne(a.records.iter().map(|r| r.holdout))
        {
            assert_ne!(version_id(&c), id);
        }
        let d = apply(
            &a,
            &[DatasetOp::Filter {
                contains: Some("one".into()),
                regex: None,
                exclude: true,
            }],
        )
        .unwrap();
        assert_ne!(version_id(&d), id);
        // The wire format round-trips to the same id; categories do not count.
        let back = from_jsonl(DatasetKind::Text, &to_jsonl(&a)).unwrap();
        assert_eq!(back.records, a.records);
        assert_eq!(version_id(&back), id);
        // Golden value: the canonical form and the hash must not drift.
        let golden = DatasetContent {
            kind: DatasetKind::Pairs,
            records: vec![Record {
                value: record_value(&[("b", "y"), ("a", "x")]),
                holdout: true,
            }],
            categories: BTreeMap::new(),
        };
        assert_eq!(
            to_jsonl(&golden),
            b"{\"h\":true,\"r\":{\"a\":\"x\",\"b\":\"y\"}}\n"
        );
        let expect = format!("v_{}", &blake3::hash(&to_jsonl(&golden)).to_hex()[..16]);
        assert_eq!(version_id(&golden), expect);
    }

    #[test]
    fn ops_do_what_they_say() {
        let src = text_source(&["Cat Dog", "cat dog", "Red Blue", "apple", "Cat Dog"]);
        let base = from_source(DatasetKind::Text, &src, 0.0, 0).unwrap();

        let lower = apply(&base, &[DatasetOp::Lowercase, DatasetOp::Dedup]).unwrap();
        let texts: Vec<_> = lower
            .records
            .iter()
            .map(|r| r.value["text"].clone())
            .collect();
        assert_eq!(texts, ["cat dog", "red blue", "apple"]);

        let kept = apply(
            &base,
            &[DatasetOp::Filter {
                contains: None,
                regex: Some("(?i)^cat".into()),
                exclude: false,
            }],
        )
        .unwrap();
        assert_eq!(kept.records.len(), 3);

        let shuffled = apply(&base, &[DatasetOp::Shuffle { seed: 3 }]).unwrap();
        let mut a: Vec<_> = shuffled
            .records
            .iter()
            .map(|r| r.value.to_string())
            .collect();
        let mut b: Vec<_> = base.records.iter().map(|r| r.value.to_string()).collect();
        a.sort();
        b.sort();
        assert_eq!(a, b);
        assert_eq!(
            shuffled,
            apply(&base, &[DatasetOp::Shuffle { seed: 3 }]).unwrap()
        );

        let none = apply(
            &base,
            &[DatasetOp::Subsample {
                fraction: 0.0,
                seed: 1,
            }],
        )
        .unwrap();
        assert!(none.records.is_empty());
        let all = apply(
            &base,
            &[DatasetOp::Subsample {
                fraction: 1.0,
                seed: 1,
            }],
        )
        .unwrap();
        assert_eq!(all.records.len(), 5);

        let split = apply(
            &base,
            &[DatasetOp::Holdout {
                fraction: 0.4,
                seed: 2,
            }],
        )
        .unwrap();
        assert_eq!(split.records.iter().filter(|r| r.holdout).count(), 2);

        let noisy = apply(
            &split,
            &[DatasetOp::WordDropout {
                p: 0.5,
                copies: 2,
                seed: 4,
            }],
        )
        .unwrap();
        assert_eq!(noisy.records.len(), 5 + 3 * 2);
        assert!(
            noisy
                .records
                .iter()
                .all(|r| !r.value["text"].as_str().unwrap().is_empty())
        );
        assert_eq!(noisy.records.iter().filter(|r| r.holdout).count(), 2);

        assert!(
            apply(
                &base,
                &[DatasetOp::Filter {
                    contains: None,
                    regex: None,
                    exclude: false
                }]
            )
            .is_err()
        );
        assert!(
            apply(
                &base,
                &[DatasetOp::Holdout {
                    fraction: 1.0,
                    seed: 0
                }]
            )
            .is_err()
        );
    }

    #[test]
    fn plain_text_is_only_for_text_datasets() {
        let src = text_source(&["a"]);
        assert!(from_source(DatasetKind::Pairs, &src, 0.1, 0).is_err());
    }
}
