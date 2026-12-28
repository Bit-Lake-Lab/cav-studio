//! Pure decisions of the coordinator: how a round's batch is split, how the
//! members' results are weighted, which checkpoints are kept, which
//! evaluation is the best. Kept free of I/O so they are tested directly.

use cav_studio_proto::{Balance, BestBy, EvalReport, Task};

/// Each member's share of `global_batch`. `speeds[i]` is member `i`'s
/// examples/s in its last round, if measured. Shares sum to `global_batch`
/// (when it is at least the number of members) and are never below 1.
pub fn split_batch(global_batch: u32, speeds: &[Option<f64>], balance: Balance) -> Vec<u32> {
    let n = speeds.len();
    if n == 0 {
        return vec![];
    }
    let known: Vec<f64> = speeds
        .iter()
        .flatten()
        .copied()
        .filter(|s| *s > 0.0)
        .collect();
    let weights: Vec<f64> = if balance == Balance::Equal || known.is_empty() {
        vec![1.0; n]
    } else {
        let mean = known.iter().sum::<f64>() / known.len() as f64;
        speeds
            .iter()
            .map(|s| s.filter(|v| *v > 0.0).unwrap_or(mean))
            .collect()
    };
    let total: f64 = weights.iter().sum();
    let exact: Vec<f64> = weights
        .iter()
        .map(|w| global_batch as f64 * w / total)
        .collect();
    let mut shares: Vec<u32> = exact.iter().map(|x| x.floor() as u32).collect();
    // Largest remainder; ties go to the lower index so the split is stable.
    let mut left = global_batch.saturating_sub(shares.iter().sum());
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let fa = exact[a] - exact[a].floor();
        let fb = exact[b] - exact[b].floor();
        fb.partial_cmp(&fa)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    for &i in order.iter().cycle() {
        if left == 0 {
            break;
        }
        shares[i] += 1;
        left -= 1;
    }
    // Never below 1: take the unit from the largest share that can spare it.
    for i in 0..n {
        if shares[i] == 0 {
            shares[i] = 1;
            if let Some(j) = (0..n)
                .filter(|&j| shares[j] > 1)
                .max_by_key(|&j| (shares[j], n - j))
            {
                shares[j] -= 1;
            }
        }
    }
    shares
}

/// Weights of the members' results in the pseudo-gradient average:
/// `examplesᵢ / Σ examples` (equal when nobody counted examples).
pub fn outer_weights(examples: &[u64]) -> Vec<f64> {
    let total: u64 = examples.iter().sum();
    if total == 0 {
        return vec![1.0 / examples.len().max(1) as f64; examples.len()];
    }
    examples.iter().map(|e| *e as f64 / total as f64).collect()
}

/// Checkpoints kept per run before thinning starts.
pub const KEEP_ALL_UP_TO: usize = 50;

/// Rounds whose checkpoint can be deleted: none while there are at most 50;
/// beyond that every 5th round is kept, plus `keep` (best, champion, latest).
pub fn prune_checkpoints(rounds: &[u32], keep: &[u32]) -> Vec<u32> {
    if rounds.len() <= KEEP_ALL_UP_TO {
        return vec![];
    }
    rounds
        .iter()
        .copied()
        .filter(|r| r % 5 != 0 && !keep.contains(r))
        .collect()
}

/// Checkpoints this large are also kept within [`LARGE_BUDGET`] per run.
pub const LARGE_CHECKPOINT: u64 = 100 << 20;
/// Disk the checkpoints of a run of large ones take, about.
pub const LARGE_BUDGET: u64 = 10 << 30;

/// Rounds of `(round, bytes)`, oldest first, to delete so that a run of large
/// checkpoints stays within the budget: the oldest ones but `keep`. None for
/// a run of small ones.
pub fn over_budget(checkpoints: &[(u32, u64)], keep: &[u32]) -> Vec<u32> {
    if checkpoints
        .iter()
        .all(|(_, bytes)| *bytes < LARGE_CHECKPOINT)
    {
        return vec![];
    }
    let mut total: u64 = checkpoints.iter().map(|(_, b)| b).sum();
    let mut gone = Vec::new();
    for (round, bytes) in checkpoints {
        if total <= LARGE_BUDGET {
            break;
        }
        if !keep.contains(round) {
            gone.push(*round);
            total -= bytes;
        }
    }
    gone
}

/// Whether round `round` (1-based) of a run of `total` rounds is evaluated.
pub fn eval_due(round: u32, every: u32, total: u32) -> bool {
    round == total || (every > 0 && round.is_multiple_of(every))
}

/// What rounds are compared by, higher is better: the figure the recipe asks
/// for, or by default the held-out loss of a language model and the neighbor
/// accuracy, accuracy or held-out loss of the others, the first there is.
/// NaN when the evaluation has no such figure.
pub fn score_for(task: Task, by: BestBy, e: &EvalReport) -> f64 {
    match by {
        BestBy::Auto if task == Task::CausalLm => -e.holdout_loss,
        BestBy::Auto => e
            .neighbor_accuracy
            .or(e.accuracy)
            .unwrap_or(-e.holdout_loss),
        BestBy::Loss => -e.holdout_loss,
        BestBy::Accuracy => e.accuracy.unwrap_or(f64::NAN),
        BestBy::F1 => e.f1.unwrap_or(f64::NAN),
        BestBy::TopK => e.top_k.unwrap_or(f64::NAN),
    }
}

/// Whether `candidate` beats `best`: a higher score, or the same score with a
/// lower held-out loss. Accuracy saturates (the toy data reaches 100 % in the
/// first round), and without the tie-break the best round stayed at the first
/// one while the held-out loss kept improving.
pub fn better_for(
    task: Task,
    by: BestBy,
    candidate: &EvalReport,
    best: Option<&EvalReport>,
) -> bool {
    let score = score_for(task, by, candidate);
    if !score.is_finite() {
        return false;
    }
    let Some(b) = best else { return true };
    let other = score_for(task, by, b);
    !other.is_finite()
        || score > other
        || (score == other
            && candidate.holdout_loss.is_finite()
            && candidate.holdout_loss < b.holdout_loss)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_checkpoints_stay_within_the_budget() {
        let gb = 1u64 << 30;
        let ck: Vec<(u32, u64)> = (0..=14).map(|r| (r, gb)).collect();
        assert_eq!(over_budget(&ck, &[1, 14]), [0, 2, 3, 4, 5]);
        assert!(over_budget(&ck[..10], &[9]).is_empty());
        // Small ones are only thinned.
        let small: Vec<(u32, u64)> = (0..2000).map(|r| (r, 50 << 20)).collect();
        assert!(over_budget(&small, &[]).is_empty());
    }

    #[test]
    fn language_models_keep_the_lowest_holdout_loss() {
        let e = |loss: f64, acc: Option<f64>| EvalReport {
            round: 1,
            holdout_loss: loss,
            neighbor_accuracy: None,
            accuracy: acc,
            f1: None,
            top_k: None,
            perplexity: Some(loss.exp()),
        };
        // A token accuracy does not decide for a language model.
        assert!(better_for(
            Task::CausalLm,
            BestBy::Auto,
            &e(2.0, Some(0.1)),
            Some(&e(3.0, Some(0.9)))
        ));
        assert!(!better_for(
            Task::CausalLm,
            BestBy::Auto,
            &e(3.0, Some(0.9)),
            Some(&e(2.0, Some(0.1)))
        ));
        assert!(better_for(
            Task::CausalLm,
            BestBy::Auto,
            &e(3.0, None),
            None
        ));
        assert!(!better_for(
            Task::CausalLm,
            BestBy::Auto,
            &e(f64::NAN, None),
            None
        ));
        assert_eq!(
            score_for(Task::CausalLm, BestBy::Auto, &e(2.0, Some(0.5))),
            -2.0
        );
        assert_eq!(
            score_for(Task::Classifier, BestBy::Auto, &e(2.0, Some(0.5))),
            0.5
        );
    }

    #[test]
    fn equal_split_sums_to_the_global_batch() {
        assert_eq!(
            split_batch(256, &[None, None], Balance::Equal),
            vec![128, 128]
        );
        assert_eq!(
            split_batch(10, &[None, None, None], Balance::Equal),
            vec![4, 3, 3]
        );
        assert_eq!(split_batch(7, &[None], Balance::Equal), vec![7]);
        assert!(split_batch(5, &[], Balance::Equal).is_empty());
        for n in 1..9 {
            for gb in [1u32, 7, 64, 255, 256, 1000] {
                let s = split_batch(gb, &vec![None; n], Balance::Equal);
                assert!(s.iter().all(|&x| x >= 1));
                if gb as usize >= n {
                    assert_eq!(s.iter().sum::<u32>(), gb, "n={n} gb={gb}");
                }
            }
        }
    }

    #[test]
    fn by_speed_follows_the_measurements() {
        let s = split_batch(300, &[Some(100.0), Some(200.0)], Balance::BySpeed);
        assert_eq!(s, vec![100, 200]);
        // Equal balance ignores speeds.
        let s = split_batch(300, &[Some(100.0), Some(200.0)], Balance::Equal);
        assert_eq!(s, vec![150, 150]);
        // An unmeasured member gets the mean of the measured ones.
        let s = split_batch(400, &[Some(100.0), Some(300.0), None], Balance::BySpeed);
        assert_eq!(s.iter().sum::<u32>(), 400);
        assert!(s[2] > s[0] && s[2] < s[1], "{s:?}");
        // Nothing measured: equal.
        assert_eq!(split_batch(10, &[None, None], Balance::BySpeed), vec![5, 5]);
    }

    #[test]
    fn by_speed_never_gives_zero() {
        let s = split_batch(10, &[Some(1.0), Some(10_000.0)], Balance::BySpeed);
        assert_eq!(s, vec![1, 9]);
        let s = split_batch(
            100,
            &[Some(0.001), Some(1e9), Some(0.001)],
            Balance::BySpeed,
        );
        assert!(s.iter().all(|&x| x >= 1));
        assert_eq!(s.iter().sum::<u32>(), 100);
    }

    #[test]
    fn outer_weights_follow_examples() {
        assert_eq!(outer_weights(&[300, 100]), vec![0.75, 0.25]);
        assert_eq!(outer_weights(&[0, 0]), vec![0.5, 0.5]);
        let w = outer_weights(&[1, 2, 3]);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn checkpoints_are_thinned_after_fifty() {
        let rounds: Vec<u32> = (0..=50).collect();
        assert_eq!(rounds.len(), 51);
        let gone = prune_checkpoints(&rounds, &[50, 33]);
        assert!(gone.contains(&1) && gone.contains(&49));
        assert!(!gone.contains(&0) && !gone.contains(&5) && !gone.contains(&50));
        assert!(!gone.contains(&33), "the best is kept");
        assert!(prune_checkpoints(&(0..50).collect::<Vec<_>>(), &[]).is_empty());
    }

    #[test]
    fn evaluation_schedule_includes_the_last_round() {
        assert!(eval_due(3, 3, 10));
        assert!(!eval_due(4, 3, 10));
        assert!(eval_due(10, 3, 10));
        assert!(eval_due(1, 1, 10));
    }

    #[test]
    fn best_prefers_accuracy_over_loss() {
        let a = EvalReport {
            round: 1,
            holdout_loss: 2.0,
            neighbor_accuracy: Some(0.3),
            accuracy: None,
            f1: None,
            top_k: None,
            perplexity: None,
        };
        let b = EvalReport {
            round: 2,
            holdout_loss: 3.0,
            neighbor_accuracy: Some(0.5),
            accuracy: None,
            f1: None,
            top_k: None,
            perplexity: None,
        };
        assert!(better_for(Task::Classifier, BestBy::Auto, &b, Some(&a)));
        assert!(!better_for(Task::Classifier, BestBy::Auto, &a, Some(&b)));
        let c = EvalReport {
            round: 3,
            holdout_loss: 1.0,
            neighbor_accuracy: None,
            accuracy: None,
            f1: None,
            top_k: None,
            perplexity: None,
        };
        let d = EvalReport {
            round: 4,
            holdout_loss: 0.5,
            neighbor_accuracy: None,
            accuracy: None,
            f1: None,
            top_k: None,
            perplexity: None,
        };
        assert!(better_for(Task::Classifier, BestBy::Auto, &d, Some(&c)));
        assert!(better_for(Task::Classifier, BestBy::Auto, &c, None));
    }

    #[test]
    fn a_tie_in_accuracy_goes_to_the_lower_holdout_loss() {
        let first = EvalReport {
            round: 1,
            holdout_loss: 2.6,
            neighbor_accuracy: Some(1.0),
            accuracy: None,
            f1: None,
            top_k: None,
            perplexity: None,
        };
        let later = EvalReport {
            round: 6,
            holdout_loss: 2.3,
            neighbor_accuracy: Some(1.0),
            accuracy: None,
            f1: None,
            top_k: None,
            perplexity: None,
        };
        assert!(better_for(
            Task::Classifier,
            BestBy::Auto,
            &later,
            Some(&first)
        ));
        assert!(!better_for(
            Task::Classifier,
            BestBy::Auto,
            &first,
            Some(&later)
        ));
        assert!(!better_for(
            Task::Classifier,
            BestBy::Auto,
            &later,
            Some(&later)
        ));
    }

    #[test]
    fn the_recipe_says_what_the_best_round_is_chosen_by() {
        let e = |loss, accuracy, f1, top_k| EvalReport {
            round: 1,
            holdout_loss: loss,
            neighbor_accuracy: None,
            accuracy: Some(accuracy),
            f1: Some(f1),
            top_k,
            perplexity: None,
        };
        // Accuracy picks the first, everything else the second.
        let a = e(0.30, 0.92, 0.50, Some(0.6));
        let b = e(0.20, 0.90, 0.70, Some(0.8));
        let picks_b = |by| better_for(Task::Classifier, by, &b, Some(&a));
        assert!(!picks_b(BestBy::Auto) && !picks_b(BestBy::Accuracy));
        assert!(picks_b(BestBy::Loss) && picks_b(BestBy::F1) && picks_b(BestBy::TopK));
        // A round without the figure is never the best, not even the first.
        let none = e(0.10, 0.99, 0.99, None);
        assert!(!better_for(Task::Classifier, BestBy::TopK, &none, None));
        assert!(!better_for(Task::Classifier, BestBy::TopK, &none, Some(&a)));
    }
}
