//! The shard file of a PyTorch unit (docs/ARCHITECTURE.md § "Shard file").
//!
//! The engine's `shard::export` (contract v2) will write it for every task
//! and tokenizer; until it lands this writes the same file for the v1 tasks
//! (`embedding_sgns`, `embedding_contrastive`, `classifier`) from the v1 word
//! vocabulary, so the agent's PyTorch path runs end to end today.

use std::collections::HashMap;

use cav_studio_engine as eng;
use cav_studio_engine::data::{Record, text_of};
use cav_studio_engine::vocab::Vocab;
use cav_studio_proto::{Task, WorkUnit};
use safetensors::tensor::{Dtype, TensorView};
use serde_json::json;

use crate::trainer::TrainError;
use crate::trainer_real::kind_for;

/// Tokens per text of pooled models (v1).
const MAX_TOKENS: usize = 256;

fn failed(e: impl std::fmt::Display) -> TrainError {
    TrainError::Failed(e.to_string())
}

fn task_name(t: Task) -> String {
    serde_json::to_value(t)
        .ok()
        .and_then(|v| v.as_str().map(String::from))
        .unwrap_or_default()
}

fn concat(seqs: &[Vec<u32>]) -> (Vec<u8>, Vec<u8>, usize, usize) {
    let mut tokens = Vec::new();
    let mut offsets = Vec::with_capacity((seqs.len() + 1) * 8);
    let mut at: i64 = 0;
    offsets.extend_from_slice(&at.to_le_bytes());
    let mut n = 0;
    for s in seqs {
        for &t in s {
            tokens.extend_from_slice(&(t as i32).to_le_bytes());
        }
        n += s.len();
        at += s.len() as i64;
        offsets.extend_from_slice(&at.to_le_bytes());
    }
    (tokens, offsets, n, seqs.len() + 1)
}

/// The shard of `unit` from the dataset JSONL and the vocabulary JSON.
pub fn export(unit: &WorkUnit, dataset: &[u8], vocab: &[u8]) -> Result<Vec<u8>, TrainError> {
    let task = unit.architecture.task;
    if !matches!(
        task,
        Task::EmbeddingSgns | Task::EmbeddingContrastive | Task::Classifier
    ) {
        return Err(TrainError::Failed(format!(
            "{} units need the engine's tokenizers and shard export (contract v2), not in this agent yet",
            task_name(task)
        )));
    }
    let data = eng::data::from_jsonl(kind_for(task), dataset).map_err(failed)?;
    let vocab = Vocab::from_json(vocab).map_err(failed)?;
    let lookup = vocab.lookup();
    let shard = unit.shard.clone();
    if shard.count == 0 || shard.index >= shard.count {
        return Err(failed(format!("bad shard {}/{}", shard.index, shard.count)));
    }
    let records: Vec<&Record> = data
        .records
        .iter()
        .filter(|r| !r.holdout)
        .enumerate()
        .filter(|(i, _)| *i as u32 % shard.count == shard.index)
        .map(|(_, r)| r)
        .collect();
    if records.is_empty() {
        return Err(failed(format!(
            "shard {}/{} has no training records",
            shard.index, shard.count
        )));
    }
    let field = |r: &Record, k: &str| -> Vec<u32> {
        vocab.encode(
            &lookup,
            r.value.get(k).and_then(|v| v.as_str()).unwrap_or(""),
        )
    };
    let mut a = Vec::with_capacity(records.len());
    let mut b = Vec::new();
    let mut labels: Vec<u8> = Vec::new();
    for r in &records {
        match task {
            Task::EmbeddingContrastive => {
                a.push(field(r, "a"));
                b.push(field(r, "b"));
            }
            Task::Classifier => {
                a.push(vocab.encode(&lookup, &text_of(&r.value)));
                let label = r.value.get("label").and_then(|v| v.as_str()).unwrap_or("");
                let idx = vocab
                    .label_index(label)
                    .ok_or_else(|| failed(format!("label {label:?} is not in the run's labels")))?;
                labels.extend_from_slice(&(idx as i64).to_le_bytes());
            }
            // SGNS never trains on `<unk>` (id 0): it is left out, as the engine's export.
            _ => a.push(
                vocab
                    .encode(&lookup, &text_of(&r.value))
                    .into_iter()
                    .filter(|&i| i != 0)
                    .collect(),
            ),
        }
    }
    let (tokens, offsets, nt, no) = concat(&a);
    let (b_tokens, b_offsets, nbt, nbo) = concat(&b);
    let counts: Vec<u8> = vocab
        .counts
        .iter()
        .flat_map(|&c| (c as i64).to_le_bytes())
        .collect();
    let mut views: Vec<(&str, TensorView<'_>)> = vec![
        (
            "tokens",
            TensorView::new(Dtype::I32, vec![nt], &tokens).map_err(failed)?,
        ),
        (
            "offsets",
            TensorView::new(Dtype::I64, vec![no], &offsets).map_err(failed)?,
        ),
    ];
    match task {
        Task::EmbeddingContrastive => {
            views.push((
                "b_tokens",
                TensorView::new(Dtype::I32, vec![nbt], &b_tokens).map_err(failed)?,
            ));
            views.push((
                "b_offsets",
                TensorView::new(Dtype::I64, vec![nbo], &b_offsets).map_err(failed)?,
            ));
        }
        Task::Classifier => {
            views.push((
                "labels",
                TensorView::new(Dtype::I64, vec![records.len()], &labels).map_err(failed)?,
            ));
        }
        _ => views.push((
            "counts",
            TensorView::new(Dtype::I64, vec![vocab.counts.len()], &counts).map_err(failed)?,
        )),
    }
    let meta = json!({
        "task": task_name(task),
        "vocab_size": vocab.len(),
        "pad_id": null,
        "eos_id": null,
        "seq_len": null,
        "num_labels": match task {
            Task::Classifier => unit.num_labels.or(Some(vocab.labels.len() as u32)),
            _ => unit.num_labels,
        },
        "records": records.len(),
        "max_tokens": MAX_TOKENS,
    });
    let info = HashMap::from([("cav-studio/shard".to_string(), meta.to_string())]);
    safetensors::tensor::serialize(views, Some(info)).map_err(failed)
}
