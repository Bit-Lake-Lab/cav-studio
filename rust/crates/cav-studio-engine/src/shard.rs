//! The member's part of the data, tokenized, for an engine that does not
//! read the dataset itself (the PyTorch worker). docs/ARCHITECTURE.md §
//! Shard file.
//!
//! | Tensor | Type | Shape | Meaning |
//! |---|---|---|---|
//! | `tokens` | I32 | `[T]` | token ids of every record of the shard, concatenated (pairs: the `a` sides) |
//! | `offsets` | I64 | `[R + 1]` | record `r` is `tokens[offsets[r]..offsets[r+1]]` |
//! | `b_tokens`, `b_offsets` | I32, I64 | | pairs: the `b` sides |
//! | `labels` | I64 | `[R]` | labeled data: label index |
//! | `counts` | I64 | `[V]` | SGNS: token counts (negatives, subsampling) |
//!
//! Records are the tokens of their text only: no `eos` (the worker adds it
//! after each document of a language model, and between and after the sides
//! of a pair), and for SGNS no `<unk>` (id 0), which SGNS never trains on.
//! The metadata entry `cav-studio/shard` is the JSON
//! `{"task", "vocab_size", "pad_id", "eos_id", "seq_len", "num_labels",
//! "records", "max_tokens"}` (keys sorted).

use std::collections::HashMap;

use cav_studio_proto::{ArchitectureSpec, DatasetKind, Recipe, Shard, Task, TokenizerKind};
use safetensors::tensor::{Dtype, TensorView};

use crate::analyze::seq_len;
use crate::data::{DatasetContent, Record, text_of};
use crate::net::{MAX_TOKENS, max_tokens};
use crate::tokenizer::Tokenizer;
use crate::train::shard_records;
use crate::{Result, invalid};

/// The metadata key of a shard file.
pub const SHARD_KEY: &str = "cav-studio/shard";

struct Ragged {
    tokens: Vec<i32>,
    offsets: Vec<i64>,
}

impl Ragged {
    fn new() -> Ragged {
        Ragged {
            tokens: Vec::new(),
            offsets: vec![0],
        }
    }

    fn push(&mut self, ids: impl IntoIterator<Item = u32>) {
        self.tokens.extend(ids.into_iter().map(|i| i as i32));
        self.offsets.push(self.tokens.len() as i64);
    }
}

fn le<T: Copy, const N: usize>(xs: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    let mut b = Vec::with_capacity(xs.len() * N);
    for &x in xs {
        b.extend_from_slice(&f(x));
    }
    b
}

/// The shard file of `shard` (see the module docs).
pub fn export(
    spec: &ArchitectureSpec,
    recipe: &Recipe,
    tok: &Tokenizer,
    data: &DatasetContent,
    shard: Shard,
    num_labels: Option<u32>,
) -> Result<Vec<u8>> {
    let task = spec.task;
    if shard.count == 0 || shard.index >= shard.count {
        return Err(invalid(format!(
            "bad shard {}/{}",
            shard.index, shard.count
        )));
    }
    let records: Vec<&Record> = shard_records(data, &shard);
    if records.is_empty() {
        return Err(invalid(format!(
            "shard {}/{} has no training records",
            shard.index, shard.count
        )));
    }
    let pairs = data.kind == DatasetKind::Pairs
        && matches!(task, Task::EmbeddingContrastive | Task::CausalLm);
    let field = |r: &Record, k: &str| -> String {
        r.value
            .get(k)
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string()
    };
    // A pooled model with a pretrained tokenizer: the texts are cut here,
    // which keeps the special token that ends them.
    let pretrained = tok.kind() == TokenizerKind::Pretrained;
    let max_tokens = if pretrained {
        max_tokens(spec, tok)
    } else {
        MAX_TOKENS
    };
    let encode = |text: &str| {
        if pretrained && task != Task::CausalLm {
            tok.encode_max(text, max_tokens)
        } else {
            tok.encode(text)
        }
    };
    let mut a = Ragged::new();
    let mut b = Ragged::new();
    let mut labels: Vec<i64> = Vec::new();
    for r in &records {
        if pairs {
            a.push(encode(&field(r, "a")));
            b.push(encode(&field(r, "b")));
            continue;
        }
        let ids = encode(&text_of(&r.value));
        if task == Task::EmbeddingSgns {
            a.push(ids.into_iter().filter(|&i| i != 0));
        } else {
            a.push(ids);
        }
        if task == Task::Classifier {
            let label = field(r, "label");
            let i = tok
                .label_index(&label)
                .ok_or_else(|| invalid(format!("label {label:?} is not in the run's labels")))?;
            labels.push(i as i64);
        }
    }
    if task == Task::EmbeddingContrastive && !pairs {
        return Err(invalid("a sentence encoder trains on pairs data"));
    }
    if task == Task::Classifier && data.kind != DatasetKind::Labeled {
        return Err(invalid("a classifier trains on labeled data"));
    }
    let counts: Vec<i64> = tok.counts().iter().map(|&c| c as i64).collect();

    let mut owned: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)> = vec![
        (
            "tokens",
            Dtype::I32,
            vec![a.tokens.len()],
            le(&a.tokens, i32::to_le_bytes),
        ),
        (
            "offsets",
            Dtype::I64,
            vec![a.offsets.len()],
            le(&a.offsets, i64::to_le_bytes),
        ),
    ];
    if pairs {
        owned.push((
            "b_tokens",
            Dtype::I32,
            vec![b.tokens.len()],
            le(&b.tokens, i32::to_le_bytes),
        ));
        owned.push((
            "b_offsets",
            Dtype::I64,
            vec![b.offsets.len()],
            le(&b.offsets, i64::to_le_bytes),
        ));
    }
    if task == Task::Classifier {
        owned.push((
            "labels",
            Dtype::I64,
            vec![labels.len()],
            le(&labels, i64::to_le_bytes),
        ));
    }
    if task == Task::EmbeddingSgns {
        owned.push((
            "counts",
            Dtype::I64,
            vec![counts.len()],
            le(&counts, i64::to_le_bytes),
        ));
    }
    let views: Vec<(&str, TensorView<'_>)> = owned
        .iter()
        .map(|(name, dt, shape, bytes)| {
            let v = TensorView::new(*dt, shape.clone(), bytes)
                .expect("the byte length always matches the shape");
            (*name, v)
        })
        .collect();
    let labels_n = match task {
        Task::Classifier => Some(num_labels.unwrap_or(tok.labels().len() as u32)),
        _ => None,
    };
    let meta = serde_json::json!({
        "task": crate::plan::task_name(task),
        "vocab_size": tok.len(),
        "pad_id": tok.pad_id(),
        "eos_id": tok.eos_id(),
        "seq_len": if task == Task::CausalLm { seq_len(recipe) } else { None },
        "num_labels": labels_n,
        "records": records.len(),
        "max_tokens": max_tokens,
    });
    let metadata = HashMap::from([(SHARD_KEY.to_string(), meta.to_string())]);
    Ok(safetensors::serialize(views, Some(metadata))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{self, DatasetContent};
    use cav_studio_proto::{DatasetSource, TextSplit, TokenizerKind, TokenizerSpec, VocabParams};
    use safetensors::SafeTensors;

    fn ints(st: &SafeTensors, name: &str) -> Vec<i64> {
        let v = st.tensor(name).unwrap();
        match v.dtype() {
            Dtype::I32 => v
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i64::from(i32::from_le_bytes(*c)))
                .collect(),
            Dtype::I64 => v
                .data()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect(),
            d => panic!("{d:?}"),
        }
    }

    fn arch(task: Task) -> ArchitectureSpec {
        ArchitectureSpec {
            schema: 2,
            name: "t".into(),
            task,
            input: None,
            layers: vec![],
        }
    }

    fn vp() -> VocabParams {
        VocabParams {
            min_count: 1,
            max_size: 0,
        }
    }

    fn content(kind: DatasetKind, jsonl: &str) -> DatasetContent {
        data::from_source(
            kind,
            &DatasetSource::Jsonl {
                jsonl: jsonl.into(),
            },
            0.0,
            1,
        )
        .unwrap()
    }

    #[test]
    fn shard_files_have_the_contract_layout() {
        let d = content(
            DatasetKind::Text,
            "{\"text\":\"ab ab\"}\n{\"text\":\"cd\"}\n{\"text\":\"ab cd ab\"}\n",
        );
        let spec = TokenizerSpec {
            kind: TokenizerKind::ByteBpe,
            vocab_size: 300,
        };
        let tok = Tokenizer::build(&d, &spec, &vp(), Task::CausalLm).unwrap();
        let recipe = cav_studio_proto::defaults::recipe(Task::CausalLm);
        let shard = Shard { index: 0, count: 2 };
        let bytes = export(
            &arch(Task::CausalLm),
            &recipe,
            &tok,
            &d,
            shard.clone(),
            None,
        )
        .unwrap();
        assert_eq!(
            bytes,
            export(&arch(Task::CausalLm), &recipe, &tok, &d, shard, None).unwrap()
        );
        let st = SafeTensors::deserialize(&bytes).unwrap();
        let tokens = ints(&st, "tokens");
        let offsets = ints(&st, "offsets");
        // Records 0 and 2 of the training split.
        assert_eq!(offsets.len(), 3);
        let first: Vec<u32> = tokens[..offsets[1] as usize]
            .iter()
            .map(|&t| t as u32)
            .collect();
        assert_eq!(tok.decode(&first), "ab ab");
        assert_eq!(*offsets.last().unwrap() as usize, tokens.len());
        let (_, meta) = SafeTensors::read_metadata(&bytes).unwrap();
        let m: serde_json::Value =
            serde_json::from_str(&meta.metadata().as_ref().unwrap()[SHARD_KEY]).unwrap();
        assert_eq!(m["task"], "causal_lm");
        assert_eq!(m["records"], 2);
        assert_eq!(m["pad_id"], 0);
        assert_eq!(m["eos_id"], 1);
        assert_eq!(m["seq_len"], 256);
        assert_eq!(m["vocab_size"], tok.len());
        assert!(st.tensor("labels").is_err());

        let p = content(
            DatasetKind::Pairs,
            "{\"a\":\"x y\",\"b\":\"z\"}\n{\"a\":\"y\",\"b\":\"x z\"}\n",
        );
        let tok = Tokenizer::build(
            &p,
            &TokenizerSpec {
                kind: TokenizerKind::Word,
                vocab_size: 0,
            },
            &vp(),
            Task::CausalLm,
        )
        .unwrap();
        let bytes = export(
            &arch(Task::CausalLm),
            &recipe,
            &tok,
            &p,
            Shard { index: 0, count: 1 },
            None,
        )
        .unwrap();
        let st = SafeTensors::deserialize(&bytes).unwrap();
        assert_eq!(ints(&st, "offsets"), [0, 2, 3]);
        assert_eq!(ints(&st, "b_offsets"), [0, 1, 3]);
        assert_eq!(ints(&st, "b_tokens").len(), 3);

        let l = content(
            DatasetKind::Labeled,
            "{\"text\":\"good movie\",\"label\":\"pos\"}\n{\"text\":\"bad\",\"label\":\"neg\"}\n",
        );
        let tok = Tokenizer::build(
            &l,
            &TokenizerSpec {
                kind: TokenizerKind::Word,
                vocab_size: 0,
            },
            &vp(),
            Task::Classifier,
        )
        .unwrap();
        let recipe = cav_studio_proto::defaults::recipe(Task::Classifier);
        let bytes = export(
            &arch(Task::Classifier),
            &recipe,
            &tok,
            &l,
            Shard { index: 0, count: 1 },
            None,
        )
        .unwrap();
        let st = SafeTensors::deserialize(&bytes).unwrap();
        assert_eq!(ints(&st, "labels"), [1, 0]);
        let _ = TextSplit::Lines;
    }
}
