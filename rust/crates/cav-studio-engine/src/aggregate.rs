//! Checking and joining the members' results of a round, before the outer
//! step ([`crate::outer`]).
//!
//! [`join`] takes every result that arrived and answers, per member, whether
//! it counts and for how much, and how far it drifted from the others. What
//! it hands to [`crate::outer::step`] is either the accepted results with
//! their weights (the mean) or one combined result (the median, the trimmed
//! mean), so the outer optimizer is the same whatever the rule.
//!
//! A result that cannot be used (other tensors, a value that is not finite,
//! one that moved too far) is left out on its own; the round goes on with
//! the rest when they are a quorum. Nothing is averaged first and judged
//! later.
//!
//! The members are taken in the order of their ids, so the answer does not
//! depend on the order the results arrived in. Sums are f64 per element.

use cav_studio_proto::{Aggregation, CombineRule, Rejection, Weighting};

use crate::model::Weights;
use crate::{Result, invalid};

/// One member's result of a round.
pub struct Member {
    /// What orders the members (the node id).
    pub id: String,
    pub weights: Weights,
    /// Examples it trained on in the round, by its own count.
    pub examples: u64,
}

/// What [`join`] decided about one member.
#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    pub id: String,
    /// Its share of the average, 0 when it was left out. Under the median
    /// and the trimmed mean, which do not weigh, every accepted member has
    /// `1 / accepted`.
    pub weight: f64,
    /// `‖θₖ − θ‖`: how far it moved from the round's start. `None` when it
    /// could not be measured (shape, values).
    pub distance: Option<f64>,
    /// `‖θₖ − θ̄‖ / ‖θ̄‖` with θ̄ the weighted mean of the accepted results.
    /// `None` for a member that was left out, or when the round published
    /// nothing.
    pub drift: Option<f64>,
    pub rejected: Option<Rejection>,
}

/// The outcome of a round's results.
pub struct Joined {
    /// One per member, in the order of their ids.
    pub verdicts: Vec<Verdict>,
    /// What to give [`crate::outer::step`]. Empty when the quorum was not
    /// met: the round changes nothing.
    pub results: Vec<(Weights, f64)>,
    pub accepted: usize,
}

impl Joined {
    /// Whether the round has something to publish.
    pub fn published(&self) -> bool {
        !self.results.is_empty()
    }
}

fn distance(a: &Weights, b: &Weights) -> f64 {
    let mut sq = 0.0f64;
    for ((_, _, x), (_, _, y)) in a.iter().zip(b.iter()) {
        for (p, q) in x.iter().zip(y) {
            let d = f64::from(*p) - f64::from(*q);
            sq += d * d;
        }
    }
    sq.sqrt()
}

/// Normalized weights of `raw` counts with at most `cap` each: whoever is
/// over the cap gets the cap and the rest share what is left in proportion
/// (equally when their counts are all 0).
pub fn capped(raw: &[f64], cap: Option<f64>) -> Result<Vec<f64>> {
    let n = raw.len();
    let total: f64 = raw.iter().sum();
    if n == 0 || raw.iter().any(|r| !r.is_finite() || *r < 0.0) {
        return Err(invalid("weights need finite counts ≥ 0, at least one"));
    }
    let mut p: Vec<f64> = if total > 0.0 {
        raw.iter().map(|r| r / total).collect()
    } else {
        vec![1.0 / n as f64; n]
    };
    let Some(cap) = cap else { return Ok(p) };
    if !(cap > 0.0 && cap <= 1.0) {
        return Err(invalid("max_weight must be in (0, 1]"));
    }
    if cap * (n as f64) < 1.0 {
        // Nobody may weigh that little when there are this few: equal shares
        // are the closest there is.
        return Ok(vec![1.0 / n as f64; n]);
    }
    let mut fixed = vec![false; n];
    loop {
        let over: Vec<usize> = (0..n)
            .filter(|&i| !fixed[i] && p[i] > cap + 1e-15)
            .collect();
        if over.is_empty() {
            break;
        }
        for i in over {
            fixed[i] = true;
        }
        let held = fixed.iter().filter(|f| **f).count();
        let rest = 1.0 - cap * held as f64;
        let free: Vec<usize> = (0..n).filter(|&i| !fixed[i]).collect();
        let mass: f64 = free.iter().map(|&i| raw[i]).sum();
        for i in 0..n {
            if fixed[i] {
                p[i] = cap;
            }
        }
        for &i in &free {
            p[i] = if mass > 0.0 {
                rest * raw[i] / mass
            } else {
                rest / free.len() as f64
            };
        }
    }
    Ok(p)
}

fn check(agg: &Aggregation) -> Result<()> {
    if agg.quorum == 0 {
        return Err(invalid("aggregation: quorum must be at least 1"));
    }
    if !(agg.max_distance_ratio.is_finite() && agg.max_distance_ratio >= 0.0) {
        return Err(invalid("aggregation: max_distance_ratio must be ≥ 0"));
    }
    if let Some(c) = agg.max_weight
        && !(c > 0.0 && c <= 1.0)
    {
        return Err(invalid("aggregation: max_weight must be in (0, 1]"));
    }
    Ok(())
}

/// Each coordinate's values across `members` reduced by `f` (which gets them
/// sorted, as f64).
fn per_coordinate(
    global: &Weights,
    members: &[&Weights],
    f: impl Fn(&[f64]) -> f64,
) -> Result<Weights> {
    let mut out = Weights::new();
    let mut column = vec![0.0f64; members.len()];
    for (name, shape, theta) in global.iter() {
        let rows: Vec<&[f32]> = members
            .iter()
            .map(|w| w.get(name).expect("same shapes").1)
            .collect();
        let mut data = Vec::with_capacity(theta.len());
        for j in 0..theta.len() {
            for (c, r) in column.iter_mut().zip(&rows) {
                *c = f64::from(r[j]);
            }
            column.sort_by(f64::total_cmp);
            data.push(f(&column) as f32);
        }
        out.insert(name, shape.to_vec(), data)?;
    }
    Ok(out)
}

/// Checks and joins a round's results. See the module.
pub fn join(global: &Weights, mut members: Vec<Member>, agg: &Aggregation) -> Result<Joined> {
    check(agg)?;
    members.sort_by(|a, b| a.id.cmp(&b.id));
    if members.windows(2).any(|w| w[0].id == w[1].id) {
        return Err(invalid("two results of the same member in one round"));
    }
    let mut verdicts: Vec<Verdict> = members
        .iter()
        .map(|m| {
            let rejected = if !m.weights.same_shapes(global) {
                Some(Rejection::Shape)
            } else if !m.weights.all_finite() {
                Some(Rejection::NotFinite)
            } else {
                None
            };
            Verdict {
                id: m.id.clone(),
                weight: 0.0,
                distance: rejected.is_none().then(|| distance(&m.weights, global)),
                drift: None,
                rejected,
            }
        })
        .collect();
    // Too far: against the median of the distances that could be measured.
    if agg.max_distance_ratio > 0.0 {
        let mut ds: Vec<f64> = verdicts.iter().filter_map(|v| v.distance).collect();
        if ds.len() >= 3 {
            ds.sort_by(f64::total_cmp);
            let limit = agg.max_distance_ratio * ds[ds.len() / 2];
            for v in &mut verdicts {
                if v.rejected.is_none() && v.distance.is_some_and(|d| d > limit) {
                    v.rejected = Some(Rejection::TooFar);
                }
            }
        }
    }
    let ok: Vec<usize> = (0..members.len())
        .filter(|&i| verdicts[i].rejected.is_none())
        .collect();
    let accepted = ok.len();
    let trim = match agg.rule {
        CombineRule::TrimmedMean { trim } => trim as usize,
        _ => 0,
    };
    if accepted < agg.quorum as usize || accepted == 0 || 2 * trim >= accepted {
        return Ok(Joined {
            verdicts,
            results: vec![],
            accepted,
        });
    }
    let raw: Vec<f64> = ok
        .iter()
        .map(|&i| match agg.weighting {
            Weighting::Examples => members[i].examples as f64,
            Weighting::Uniform => 1.0,
        })
        .collect();
    let p = match agg.rule {
        CombineRule::Mean => capped(&raw, agg.max_weight)?,
        _ => vec![1.0 / accepted as f64; accepted],
    };
    for (&i, w) in ok.iter().zip(&p) {
        verdicts[i].weight = *w;
    }
    // Drift against the weighted mean of the accepted results, whatever the
    // rule: it is a measure of how far apart the members are.
    let refs: Vec<&Weights> = ok.iter().map(|&i| &members[i].weights).collect();
    let mut mean = Weights::new();
    for (name, shape, theta) in global.iter() {
        let rows: Vec<&[f32]> = refs
            .iter()
            .map(|w| w.get(name).expect("same shapes").1)
            .collect();
        let mut data = Vec::with_capacity(theta.len());
        for j in 0..theta.len() {
            let mut s = 0.0f64;
            for (r, w) in rows.iter().zip(&p) {
                s += w * f64::from(r[j]);
            }
            data.push(s as f32);
        }
        mean.insert(name, shape.to_vec(), data)?;
    }
    let norm = mean.l2_norm().max(1e-12);
    for &i in &ok {
        verdicts[i].drift = Some(distance(&members[i].weights, &mean) / norm);
    }
    let results = match agg.rule {
        CombineRule::Mean => {
            drop(refs);
            let mut keep = vec![false; members.len()];
            for &i in &ok {
                keep[i] = true;
            }
            members
                .into_iter()
                .zip(keep)
                .filter(|(_, k)| *k)
                .zip(p)
                .map(|((m, _), w)| (m.weights, w))
                .collect()
        }
        CombineRule::Median => {
            let w = per_coordinate(global, &refs, |c| {
                let n = c.len();
                (c[(n - 1) / 2] + c[n / 2]) / 2.0
            })?;
            vec![(w, 1.0)]
        }
        CombineRule::TrimmedMean { .. } => {
            let w = per_coordinate(global, &refs, |c| {
                let kept = &c[trim..c.len() - trim];
                kept.iter().sum::<f64>() / kept.len() as f64
            })?;
            vec![(w, 1.0)]
        }
    };
    Ok(Joined {
        verdicts,
        results,
        accepted,
    })
}

#[cfg(test)]
mod tests {
    use cav_studio_proto::OuterOptimizer;

    use super::*;
    use crate::outer::{self, OuterState};

    fn w(x: &[f32]) -> Weights {
        let mut w = Weights::new();
        w.insert("p", vec![x.len()], x.to_vec()).unwrap();
        w
    }

    fn m(id: &str, x: &[f32], examples: u64) -> Member {
        Member {
            id: id.into(),
            weights: w(x),
            examples,
        }
    }

    fn vals(w: &Weights) -> Vec<f32> {
        w.get("p").unwrap().1.to_vec()
    }

    const PLAIN: OuterOptimizer = OuterOptimizer {
        lr: 1.0,
        momentum: 0.0,
        nesterov: false,
    };

    fn publish(global: &Weights, j: &Joined) -> Weights {
        outer::step(global, &j.results, &PLAIN, &mut OuterState::new())
            .unwrap()
            .0
    }

    #[test]
    fn the_default_is_the_mean_by_examples() {
        let g = w(&[1.0, 2.0]);
        let agg = Aggregation::default();
        let j = join(
            &g,
            vec![m("b", &[1.0, 0.0], 3), m("a", &[0.0, 2.0], 1)],
            &agg,
        )
        .unwrap();
        assert_eq!(j.accepted, 2);
        assert_eq!(
            j.verdicts.iter().map(|v| v.id.as_str()).collect::<Vec<_>>(),
            ["a", "b"]
        );
        assert_eq!(
            j.verdicts.iter().map(|v| v.weight).collect::<Vec<_>>(),
            [0.25, 0.75]
        );
        // The same step outer::step takes from the examples themselves.
        let direct = outer::step(
            &g,
            &[(w(&[0.0, 2.0]), 1.0), (w(&[1.0, 0.0]), 3.0)],
            &PLAIN,
            &mut OuterState::new(),
        )
        .unwrap()
        .0;
        assert_eq!(publish(&g, &j), direct);
        assert_eq!(vals(&direct), [0.75, 0.5]);
        // Drift against the mean [0.75, 0.5].
        let norm = (0.75f64 * 0.75 + 0.25).sqrt();
        let da = (0.75f64 * 0.75 + 1.5 * 1.5).sqrt() / norm;
        assert!((j.verdicts[0].drift.unwrap() - da).abs() < 1e-12);
        assert_eq!(j.verdicts[0].distance, Some(1.0));
        assert_eq!(j.verdicts[1].distance, Some(2.0));
    }

    #[test]
    fn the_answer_does_not_depend_on_the_order_of_arrival() {
        let g = w(&[0.1, 0.2, 0.3]);
        let ms = |order: &[usize]| {
            let all = [
                ("n1", [0.3f32, 0.1, 0.7], 5u64),
                ("n2", [0.9, 0.4, 0.2], 7),
                ("n3", [0.5, 0.6, 0.1], 11),
            ];
            order
                .iter()
                .map(|&i| m(all[i].0, &all[i].1, all[i].2))
                .collect::<Vec<_>>()
        };
        let agg = Aggregation::default();
        let a = join(&g, ms(&[0, 1, 2]), &agg).unwrap();
        let b = join(&g, ms(&[2, 0, 1]), &agg).unwrap();
        assert_eq!(a.verdicts, b.verdicts);
        assert_eq!(publish(&g, &a), publish(&g, &b));
    }

    #[test]
    fn a_bad_result_is_left_out_alone() {
        let g = w(&[1.0, 1.0]);
        let mut other = Weights::new();
        other.insert("q", vec![2], vec![0.0, 0.0]).unwrap();
        let members = vec![
            m("a", &[0.0, 0.0], 1),
            m("b", &[f32::NAN, 0.0], 100),
            Member {
                id: "c".into(),
                weights: other,
                examples: 100,
            },
            m("d", &[2.0, 2.0], 1),
        ];
        let j = join(&g, members, &Aggregation::default()).unwrap();
        assert_eq!(
            j.verdicts.iter().map(|v| v.rejected).collect::<Vec<_>>(),
            [
                None,
                Some(Rejection::NotFinite),
                Some(Rejection::Shape),
                None
            ]
        );
        assert_eq!(j.verdicts[1].weight, 0.0);
        assert_eq!(j.verdicts[1].drift, None);
        assert_eq!(j.accepted, 2);
        assert_eq!(vals(&publish(&g, &j)), [1.0, 1.0]);
    }

    #[test]
    fn under_the_quorum_nothing_is_published() {
        let g = w(&[1.0]);
        let agg = Aggregation {
            quorum: 2,
            ..Aggregation::default()
        };
        let j = join(
            &g,
            vec![m("a", &[0.0], 1), m("b", &[f32::INFINITY], 1)],
            &agg,
        )
        .unwrap();
        assert!(!j.published());
        assert_eq!(j.accepted, 1);
        assert!(
            j.verdicts
                .iter()
                .all(|v| v.weight == 0.0 && v.drift.is_none())
        );
        let j = join(&g, vec![m("a", &[0.0], 1), m("b", &[2.0], 1)], &agg).unwrap();
        assert!(j.published());
        // No results at all is not an error either: nothing to publish.
        assert!(
            !join(&g, vec![], &Aggregation::default())
                .unwrap()
                .published()
        );
        // The same member twice is one.
        assert!(join(&g, vec![m("a", &[0.0], 1), m("a", &[2.0], 1)], &agg).is_err());
    }

    #[test]
    fn a_cap_bounds_what_a_count_is_worth() {
        // One member says it saw a thousand times more than the others.
        let p = capped(&[1000.0, 1.0, 1.0, 2.0], Some(0.4)).unwrap();
        assert!((p[0] - 0.4).abs() < 1e-15);
        assert!((p[1] - 0.15).abs() < 1e-15 && (p[2] - 0.15).abs() < 1e-15);
        assert!((p[3] - 0.3).abs() < 1e-15);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        // Capping one can push another over: it is capped too.
        let p = capped(&[10.0, 6.0, 1.0, 1.0], Some(0.4)).unwrap();
        assert!((p[0] - 0.4).abs() < 1e-15 && (p[1] - 0.4).abs() < 1e-15);
        assert!((p[2] - 0.1).abs() < 1e-15 && (p[3] - 0.1).abs() < 1e-15);
        // No counts: equal. A cap nobody can meet: equal.
        assert_eq!(capped(&[0.0, 0.0], None).unwrap(), [0.5, 0.5]);
        assert_eq!(capped(&[5.0, 1.0], Some(0.3)).unwrap(), [0.5, 0.5]);
        assert_eq!(capped(&[3.0, 1.0], None).unwrap(), [0.75, 0.25]);
        assert!(capped(&[1.0, -1.0], None).is_err());
        assert!(capped(&[1.0], Some(0.0)).is_err());
        // Through join.
        let g = w(&[0.0]);
        let agg = Aggregation {
            max_weight: Some(0.5),
            ..Aggregation::default()
        };
        let j = join(
            &g,
            vec![
                m("a", &[4.0], 1_000_000),
                m("b", &[0.0], 1),
                m("c", &[0.0], 1),
            ],
            &agg,
        )
        .unwrap();
        assert_eq!(vals(&publish(&g, &j)), [2.0]);
    }

    #[test]
    fn uniform_ignores_the_counts() {
        let g = w(&[0.0]);
        let agg = Aggregation {
            weighting: Weighting::Uniform,
            ..Aggregation::default()
        };
        let j = join(&g, vec![m("a", &[4.0], 1_000_000), m("b", &[0.0], 1)], &agg).unwrap();
        assert_eq!(vals(&publish(&g, &j)), [2.0]);
    }

    #[test]
    fn a_result_that_moved_too_far_is_left_out() {
        let g = w(&[0.0, 0.0]);
        let agg = Aggregation {
            max_distance_ratio: 3.0,
            ..Aggregation::default()
        };
        let members = |far: f32| {
            vec![
                m("a", &[1.0, 0.0], 1),
                m("b", &[0.0, 1.0], 1),
                m("c", &[1.0, 1.0], 1),
                m("z", &[far, 0.0], 1),
            ]
        };
        // Distances 1, 1, √2, far; the median taken is √2.
        let j = join(&g, members(-10.0), &agg).unwrap();
        assert_eq!(j.verdicts[3].rejected, Some(Rejection::TooFar));
        assert_eq!(j.accepted, 3);
        let third = 1.0f32 / 3.0;
        let got = vals(&publish(&g, &j));
        assert!((got[0] - 2.0 * third).abs() < 1e-6 && (got[1] - 2.0 * third).abs() < 1e-6);
        // Within three medians it stays.
        let j = join(&g, members(4.0), &agg).unwrap();
        assert_eq!(j.accepted, 4);
        // Two results say nothing about which is the odd one.
        let j = join(
            &g,
            vec![m("a", &[1.0, 0.0], 1), m("z", &[-99.0, 0.0], 1)],
            &agg,
        )
        .unwrap();
        assert_eq!(j.accepted, 2);
        // Off by default.
        let j = join(&g, members(-10.0), &Aggregation::default()).unwrap();
        assert_eq!(j.accepted, 4);
    }

    #[test]
    fn the_median_and_the_trimmed_mean() {
        let g = w(&[0.0, 0.0]);
        let members = || {
            vec![
                m("a", &[1.0, 10.0], 1),
                m("b", &[2.0, 20.0], 1),
                m("c", &[3.0, 30.0], 1),
                m("d", &[-500.0, 40.0], 900),
            ]
        };
        let median = Aggregation {
            rule: CombineRule::Median,
            ..Aggregation::default()
        };
        let j = join(&g, members(), &median).unwrap();
        assert_eq!(j.results.len(), 1);
        // Sorted columns: [-500, 1, 2, 3] and [10, 20, 30, 40].
        assert_eq!(vals(&publish(&g, &j)), [1.5, 25.0]);
        assert!(j.verdicts.iter().all(|v| v.weight == 0.25));
        let trimmed = Aggregation {
            rule: CombineRule::TrimmedMean { trim: 1 },
            ..Aggregation::default()
        };
        let j = join(&g, members(), &trimmed).unwrap();
        assert_eq!(vals(&publish(&g, &j)), [1.5, 25.0]);
        // Three results, the median is the middle one.
        let j = join(&g, members().into_iter().take(3).collect(), &median).unwrap();
        assert_eq!(vals(&publish(&g, &j)), [2.0, 20.0]);
        // Trimming all there is publishes nothing.
        let j = join(&g, members().into_iter().take(2).collect(), &trimmed).unwrap();
        assert!(!j.published());
    }

    #[test]
    fn bad_settings_are_refused() {
        let g = w(&[0.0]);
        for agg in [
            Aggregation {
                quorum: 0,
                ..Aggregation::default()
            },
            Aggregation {
                max_weight: Some(1.5),
                ..Aggregation::default()
            },
            Aggregation {
                max_distance_ratio: -1.0,
                ..Aggregation::default()
            },
        ] {
            assert!(join(&g, vec![m("a", &[1.0], 1)], &agg).is_err());
        }
    }

    #[test]
    fn the_settings_default_from_an_empty_object() {
        let a: Aggregation = serde_json::from_str("{}").unwrap();
        assert_eq!(a, Aggregation::default());
        let a: Aggregation = serde_json::from_str(
            r#"{"weighting":"uniform","rule":{"kind":"trimmed_mean","trim":1},"quorum":3,"max_weight":0.4,"max_distance_ratio":3.0}"#,
        )
        .unwrap();
        assert_eq!(a.rule, CombineRule::TrimmedMean { trim: 1 });
        assert_eq!((a.weighting, a.quorum), (Weighting::Uniform, 3));
    }
}
