//! The engine learns on `semantic_toy`, alone and in DiLoCo rounds.

mod common;

use cav_studio_engine::infer;
use cav_studio_engine::proto::{InferOp, InferResponse, Task};
use common::{setup, simulate};

fn last_neighbor_accuracy(h: &common::History) -> f64 {
    h.evals.last().unwrap().neighbor_accuracy.unwrap()
}

#[test]
fn sgns_groups_words_and_two_shards_match_one() {
    let s = setup(Task::EmbeddingSgns, 3000);
    let one = simulate(&s, 1);
    let two = simulate(&s, 2);
    let (a1, a2) = (last_neighbor_accuracy(&one), last_neighbor_accuracy(&two));
    let chance = 11.0 / 119.0;
    println!(
        "sgns neighbor accuracy: start {:.3}, 1 shard {a1:.3}, 2 shards {a2:.3} (chance {chance:.3})",
        one.evals[0].neighbor_accuracy.unwrap()
    );
    assert!(one.evals[0].neighbor_accuracy.unwrap() < 0.3);
    assert!(a1 >= 0.6, "1 shard: {a1}");
    assert!(a2 >= 0.6, "2 shards: {a2}");
    assert!((a1 - a2).abs() <= 0.15, "1 shard {a1} vs 2 shards {a2}");
    let (l1, l2) = (
        one.evals.last().unwrap().holdout_loss,
        two.evals.last().unwrap().holdout_loss,
    );
    println!(
        "sgns held-out loss: start {:.3}, 1 shard {l1:.3}, 2 shards {l2:.3}",
        one.evals[0].holdout_loss
    );
    assert!(l1 < one.evals[0].holdout_loss && l2 < two.evals[0].holdout_loss);
    assert!(
        (l1 - l2).abs() / l1 < 0.1,
        "held-out loss 1 shard {l1} vs 2 shards {l2}"
    );

    // The playground on the trained model.
    let near = |q: &str| match infer::infer(
        &s.spec,
        &s.vocab,
        &s.data,
        &one.weights,
        &InferOp::Neighbors {
            query: q.into(),
            k: 5,
        },
        5,
    )
    .unwrap()
    {
        InferResponse::Neighbors { items, .. } => items,
        other => panic!("{other:?}"),
    };
    let items = near("cat");
    assert_eq!(items.len(), 5);
    let animals = items
        .iter()
        .filter(|i| s.data.categories.get(&i.item).map(String::as_str) == Some("animals"))
        .count();
    assert!(animals >= 3, "{items:?}");
    let sim = |a: &str, b: &str| match infer::infer(
        &s.spec,
        &s.vocab,
        &s.data,
        &one.weights,
        &InferOp::Similarity {
            a: a.into(),
            b: b.into(),
        },
        5,
    )
    .unwrap()
    {
        InferResponse::Similarity { score, .. } => score,
        other => panic!("{other:?}"),
    };
    assert!(sim("cat", "dog") > sim("cat", "piano"));
    match infer::infer(
        &s.spec,
        &s.vocab,
        &s.data,
        &one.weights,
        &InferOp::Project {
            words: None,
            limit: 50,
        },
        5,
    )
    .unwrap()
    {
        InferResponse::Project { points, round } => {
            assert_eq!(round, 5);
            assert_eq!(points.len(), 50);
            assert!(points.iter().any(|p| p.category.is_some()));
            assert!(points.iter().all(|p| p.x.is_finite() && p.y.is_finite()));
        }
        other => panic!("{other:?}"),
    }
    assert!(
        infer::infer(
            &s.spec,
            &s.vocab,
            &s.data,
            &one.weights,
            &InferOp::Neighbors {
                query: "qwerty".into(),
                k: 3
            },
            5
        )
        .is_err()
    );
    assert!(
        infer::infer(
            &s.spec,
            &s.vocab,
            &s.data,
            &one.weights,
            &InferOp::Classify { text: "cat".into() },
            5
        )
        .is_err()
    );
}

#[test]
fn contrastive_held_out_loss_drops() {
    let s = setup(Task::EmbeddingContrastive, 3000);
    let h = simulate(&s, 1);
    let losses: Vec<f64> = h.evals.iter().map(|e| e.holdout_loss).collect();
    println!("contrastive held-out loss: {losses:?}");
    println!(
        "contrastive neighbor accuracy: {:?}",
        h.evals
            .iter()
            .map(|e| e.neighbor_accuracy.unwrap())
            .collect::<Vec<_>>()
    );
    let (first, last) = (losses[0], *losses.last().unwrap());
    assert!(last < 0.6 * first, "{first} → {last}");
    assert!(h.evals.last().unwrap().neighbor_accuracy.unwrap() >= 0.6);

    match infer::infer(
        &s.spec,
        &s.vocab,
        &s.data,
        &h.weights,
        &InferOp::Neighbors {
            query: "the lion and the tiger".into(),
            k: 3,
        },
        5,
    )
    .unwrap()
    {
        InferResponse::Neighbors { items, .. } => {
            assert_eq!(items.len(), 3);
            let animal_texts = items
                .iter()
                .filter(|i| {
                    i.item
                        .split_whitespace()
                        .any(|w| s.data.categories.get(w).map(String::as_str) == Some("animals"))
                })
                .count();
            assert!(animal_texts >= 2, "{items:?}");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn classifier_reaches_high_accuracy_alone_and_in_two_shards() {
    let s = setup(Task::Classifier, 3000);
    let one = simulate(&s, 1);
    let two = simulate(&s, 2);
    let a1 = one.evals.last().unwrap().accuracy.unwrap();
    let a2 = two.evals.last().unwrap().accuracy.unwrap();
    println!(
        "classifier accuracy: start {:.3}, 1 shard {a1:.3}, 2 shards {a2:.3}",
        one.evals[0].accuracy.unwrap()
    );
    assert!(a1 >= 0.9, "{a1}");
    assert!(a2 >= 0.9, "{a2}");

    match infer::infer(
        &s.spec,
        &s.vocab,
        &s.data,
        &one.weights,
        &InferOp::Classify {
            text: "my friend likes the guitar more than the violin".into(),
        },
        5,
    )
    .unwrap()
    {
        InferResponse::Classify { labels, .. } => {
            assert_eq!(labels.len(), 10);
            assert_eq!(labels[0].item, "instruments");
            let total: f64 = labels.iter().map(|l| l.score).sum();
            assert!((total - 1.0).abs() < 1e-6);
        }
        other => panic!("{other:?}"),
    }
}
