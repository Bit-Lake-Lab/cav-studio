//! Pretrained bases: imported models give the numbers `transformers` gives
//! (`fixtures/pretrained/make.py`), and runs start from them.

use std::path::{Path, PathBuf};

use cav_studio_engine::data::{self, DatasetContent};
use cav_studio_engine::model::{self, Weights};
use cav_studio_engine::pretrained::{self, Imported, Source};
use cav_studio_engine::train::{InnerJob, run_inner};
use cav_studio_engine::{Tokenizer, eval, infer};
use cav_studio_proto::{
    ArchitectureSpec, DatasetKind, DatasetSource, InferOp, InferResponse, Layer, Recipe, Shard,
    Task, TokenizerKind, defaults,
};
use serde_json::Value;

const MAX_LEN: u32 = 24;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pretrained")
}

fn import(name: &str) -> Imported {
    pretrained::import(&fixtures().join(name), name).unwrap()
}

fn expected(name: &str) -> Vec<Value> {
    let all: Value =
        serde_json::from_slice(&std::fs::read(fixtures().join("expected.json")).unwrap()).unwrap();
    all[name].as_array().unwrap().clone()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn labeled(rows: &[(&str, &str)]) -> DatasetContent {
    let jsonl: String = rows
        .iter()
        .map(|(t, l)| serde_json::json!({"text": t, "label": l}).to_string() + "\n")
        .collect();
    data::from_source(
        DatasetKind::Labeled,
        &DatasetSource::Jsonl { jsonl },
        0.0,
        1,
    )
    .unwrap()
}

fn pairs() -> DatasetContent {
    let jsonl: String = (0..16)
        .map(|i| serde_json::json!({"a": format!("boat {i}"), "b": format!("the boat {i}")}))
        .map(|v| v.to_string() + "\n")
        .collect();
    data::from_source(DatasetKind::Pairs, &DatasetSource::Jsonl { jsonl }, 0.0, 1).unwrap()
}

/// Three labels, in another order than the fixtures' heads have them.
fn three_labels() -> DatasetContent {
    labeled(&[
        ("a cat", "cat"),
        ("the red house", "house"),
        ("the river runs to the sea", "sea"),
        ("red cat", "cat"),
        ("the house by night", "house"),
        ("a boat to the sea", "sea"),
    ])
}

fn start(
    b: &Imported,
    task: Task,
    d: &DatasetContent,
    max_len: u32,
) -> (ArchitectureSpec, Tokenizer, Weights) {
    let spec = pretrained::spec_for(&b.specs, Some(task), Some(max_len)).unwrap();
    let tok = b.tokenizer.retarget(d, task);
    let src = Source {
        spec: &b.specs[0],
        weights: &b.weights,
        labels: &b.labels,
        reuse_head: true,
    };
    let w = pretrained::warm_start(&src, &spec, &tok, None, 5).unwrap();
    (spec, tok, w)
}

#[test]
fn encoders_classify_like_transformers() {
    let d = three_labels();
    for name in ["modernbert", "bert", "xlm-roberta"] {
        let b = import(name);
        assert_eq!(b.labels, ["sea", "house", "cat"], "{name}");
        let (spec, tok, w) = start(&b, Task::Classifier, &d, MAX_LEN);
        assert_eq!(tok.labels(), ["cat", "house", "sea"], "{name}");
        for row in expected(name) {
            let text = row["text"].as_str().unwrap();
            let ids: Vec<u32> = serde_json::from_value(row["ids"].clone()).unwrap();
            assert_eq!(
                tok.encode_max(text, MAX_LEN as usize),
                ids,
                "{name}: {text}"
            );
            let logits = floats(&row["logits"]);
            let top = logits.iter().copied().fold(f64::MIN, f64::max);
            let sum: f64 = logits.iter().map(|l| (l - top).exp()).sum();
            let op = InferOp::Classify { text: text.into() };
            let InferResponse::Classify { labels, .. } =
                infer::infer(&spec, &tok, &d, &w, &op, 0).unwrap()
            else {
                panic!()
            };
            for (label, logit) in b.labels.iter().zip(&logits) {
                let got = labels.iter().find(|s| &s.item == label).unwrap().score;
                let want = (logit - top).exp() / sum;
                assert!(
                    (got - want).abs() < 2e-5,
                    "{name}, {text:?}, {label}: {got} vs {want}"
                );
            }
        }
    }
}

#[test]
fn decoders_predict_like_transformers() {
    let d = data::from_source(
        DatasetKind::Text,
        &DatasetSource::Jsonl {
            jsonl: "{\"text\": \"a cat\"}\n".into(),
        },
        0.0,
        1,
    )
    .unwrap();
    for name in ["llama", "mistral", "qwen2", "qwen3"] {
        let b = import(name);
        let (spec, tok, w) = start(&b, Task::CausalLm, &d, 64);
        for row in expected(name) {
            let text = row["text"].as_str().unwrap();
            let ids: Vec<u32> = serde_json::from_value(row["ids"].clone()).unwrap();
            assert_eq!(
                tok.encode_max(text, MAX_LEN as usize),
                ids,
                "{name}: {text}"
            );
            let got = infer::next_token_logits(&spec, &tok, &w, &ids).unwrap();
            for (i, (g, want)) in got.iter().zip(floats(&row["logits"])).enumerate() {
                assert!(
                    (f64::from(*g) - want).abs() < 1e-4 * (1.0 + want.abs()),
                    "{name}, {text:?}, token {i}: {g} vs {want}"
                );
            }
        }
        let op = InferOp::Generate {
            prompt: "the river".into(),
            max_tokens: 5,
            temperature: 0.0,
            top_k: 0,
            seed: 1,
        };
        infer::infer(&spec, &tok, &d, &w, &op, 0).unwrap();
    }
}

#[test]
fn a_tokenizer_round_trips_and_keeps_its_ids() {
    let d = three_labels();
    for name in ["modernbert", "xlm-roberta", "llama"] {
        let tok = import(name).tokenizer.retarget(&d, Task::Classifier);
        assert_eq!(tok.kind(), TokenizerKind::Pretrained);
        let back = Tokenizer::from_json(&tok.to_json()).unwrap();
        assert_eq!(back.id(), tok.id(), "{name}");
        assert_eq!(back.labels(), tok.labels());
        assert_eq!((back.pad_id(), back.eos_id()), (tok.pad_id(), tok.eos_id()));
        let ids = back.encode("the red boat");
        assert_eq!(ids, tok.encode("the red boat"), "{name}");
        assert_eq!(back.decode(&ids).trim(), "the red boat", "{name}");
    }
}

#[test]
fn other_labels_get_a_new_output_layer_over_the_same_body() {
    let b = import("modernbert");
    let d = labeled(&[("a cat", "yes"), ("a boat", "no"), ("red", "yes")]);
    let (spec, _, w) = start(&b, Task::Classifier, &d, MAX_LEN);
    let last = format!("layers.{}.weight", spec.layers.len() - 1);
    assert_eq!(w.get(&last).unwrap().0, [2, 16]);
    for (name, shape, x) in b
        .weights
        .iter()
        .filter(|(n, ..)| !n.starts_with("layers.15"))
    {
        assert_eq!(w.get(name), Some((shape, x)), "{name}");
    }
    assert!(b.weights.get("layers.15.weight").is_some(), "the old head");
}

#[test]
fn a_base_only_starts_what_it_can() {
    let b = import("bert");
    let e = pretrained::spec_for(&b.specs, Some(Task::CausalLm), None).unwrap_err();
    assert!(
        e.to_string().contains("classifier, embedding_contrastive"),
        "{e}"
    );
    let e = pretrained::spec_for(&b.specs, None, Some(33)).unwrap_err();
    assert!(e.to_string().contains("32 tokens"), "{e}");
    // Fewer positions than the base has: the table is cut.
    let (spec, _, w) = start(&b, Task::Classifier, &three_labels(), 10);
    assert!(
        spec.layers
            .contains(&Layer::PositionalEmbedding { max_len: 10 })
    );
    assert_eq!(w.get("layers.1.weight").unwrap().0, [10, 16]);
}

#[test]
fn a_folder_that_cannot_be_imported_says_why() {
    let tmp = std::env::temp_dir().join(format!("cav-studio-import-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let err = |dir: &Path| {
        pretrained::import(dir, "x")
            .err()
            .expect("must fail")
            .to_string()
    };
    assert!(err(&tmp).contains("config.json"));
    std::fs::write(tmp.join("config.json"), r#"{"model_type": "gpt2"}"#).unwrap();
    assert!(err(&tmp).contains("gpt2"));
    let from = fixtures().join("llama");
    let mut config: Value =
        serde_json::from_slice(&std::fs::read(from.join("config.json")).unwrap()).unwrap();
    std::fs::write(tmp.join("config.json"), config.to_string()).unwrap();
    assert!(err(&tmp).contains("tokenizer.json"));
    std::fs::copy(from.join("tokenizer.json"), tmp.join("tokenizer.json")).unwrap();
    assert!(err(&tmp).contains("pytorch_model.bin"));
    let index = r#"{"weight_map": {"a": "../llama/model.safetensors"}}"#;
    std::fs::write(tmp.join("model.safetensors.index.json"), index).unwrap();
    assert!(err(&tmp).contains("other folders"));
    std::fs::copy(
        fixtures().join("qwen3/model.safetensors"),
        tmp.join("model.safetensors"),
    )
    .unwrap();
    config["num_hidden_layers"] = 3.into();
    std::fs::write(tmp.join("config.json"), config.to_string()).unwrap();
    assert!(err(&tmp).contains("layers.2"), "{}", err(&tmp));
    config["rope_parameters"] = serde_json::json!({"rope_type": "yarn", "rope_theta": 1e4});
    std::fs::write(tmp.join("config.json"), config.to_string()).unwrap();
    let e = err(&tmp);
    assert!(e.contains("layers.2") || e.contains("RoPE"), "{e}");
    std::fs::remove_dir_all(&tmp).unwrap();
}

fn recipe(task: Task) -> Recipe {
    let mut r = defaults::recipe(task);
    r.tokenizer.kind = TokenizerKind::Pretrained;
    r
}

fn train(
    spec: &ArchitectureSpec,
    tok: &Tokenizer,
    d: &DatasetContent,
    w: &Weights,
    batch: u32,
) -> (f64, f64) {
    let r = recipe(spec.task);
    let before = eval::evaluate(spec, &r, tok, d, w, 0).unwrap();
    let job = InnerJob {
        spec,
        recipe: &r,
        vocab: tok,
        data: d,
        shard: Shard { index: 0, count: 1 },
        steps: 40,
        batch,
        lr: 5e-3,
        seed: 1,
    };
    let out = run_inner(&job, w, None, &mut |_| true).unwrap();
    let after = eval::evaluate(spec, &r, tok, d, &out.weights, 1).unwrap();
    (before.holdout_loss, after.holdout_loss)
}

#[test]
fn an_encoder_learns_every_task_it_can_start() {
    let b = import("xlm-roberta");
    let d = three_labels();
    let (spec, tok, w) = start(&b, Task::Classifier, &d, MAX_LEN);
    let (before, after) = train(&spec, &tok, &d, &w, 6);
    assert!(after < before * 0.6, "classifier: {before} → {after}");
    let d = pairs();
    let (spec, tok, w) = start(&b, Task::EmbeddingContrastive, &d, MAX_LEN);
    let (before, after) = train(&spec, &tok, &d, &w, 8);
    assert!(after < before, "encoder: {before} → {after}");
}

/// A run of one task continues as another: same body and tokenizer, new head.
#[test]
fn a_trained_model_changes_task() {
    let b = import("modernbert");
    let p = pairs();
    let (enc, enc_tok, enc_w) = start(&b, Task::EmbeddingContrastive, &p, MAX_LEN);
    let d = labeled(&[
        ("a cat", "yes"),
        ("a boat", "no"),
        ("red cat", "yes"),
        ("red boat", "no"),
    ]);
    let spec = pretrained::spec_with_head(&enc, Task::Classifier).unwrap();
    let tok = enc_tok.retarget(&d, Task::Classifier);
    let src = Source {
        spec: &enc,
        weights: &enc_w,
        labels: enc_tok.labels(),
        reuse_head: false,
    };
    let w = pretrained::warm_start(&src, &spec, &tok, None, 9).unwrap();
    for (name, shape, x) in enc_w.iter() {
        assert_eq!(w.get(name), Some((shape, x)), "{name}");
    }
    let (before, after) = train(&spec, &tok, &d, &w, 4);
    assert!(after < before * 0.6, "{before} → {after}");
    assert!(pretrained::spec_with_head(&enc, Task::CausalLm).is_err());

    // Also between CavStudio's own models.
    let own = ArchitectureSpec {
        schema: 2,
        name: "own".into(),
        task: Task::EmbeddingContrastive,
        input: None,
        layers: vec![
            Layer::Embedding {
                dim: 8,
                scale_by_sqrt_dim: false,
            },
            Layer::MeanPool,
            Layer::Linear { out: 8, bias: true },
            Layer::L2Normalize,
        ],
    };
    let r = defaults::recipe(own.task);
    let tok = Tokenizer::build(&p, &r.tokenizer, &r.vocab, own.task).unwrap();
    let w = model::init(&own, &tok, None, 1).unwrap();
    let spec = pretrained::spec_with_head(&own, Task::Classifier).unwrap();
    let src = Source {
        spec: &own,
        weights: &w,
        labels: &[],
        reuse_head: false,
    };
    let next = tok.retarget(&d, Task::Classifier);
    let moved = pretrained::warm_start(&src, &spec, &next, None, 1).unwrap();
    assert_eq!(moved.get("embedding.weight"), w.get("embedding.weight"));
    assert_eq!(moved.get("layers.2.weight").unwrap().0, [2, 8]);
    assert_eq!(next.labels(), ["no", "yes"]);
}
