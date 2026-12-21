//! The inner learning rate of each round.
//!
//! Rounds are 1-based (`1..=recipe.rounds`; checkpoint 0 is the initial
//! weights). Rounds `1..=warmup_rounds` warm up linearly:
//! `peak · r / (warmup_rounds + 1)`. After the warmup, over the `n` rounds
//! left (`j = 0..n`):
//!
//! - `constant`: the peak;
//! - `cosine`: from the peak (j = 0) to 10 % of it (j = n − 1);
//! - `wsd`: the peak, then over the last `D = ⌈rounds · decay_fraction⌉`
//!   rounds `peak · (rounds − r + 1) / (D + 1)`, a straight line that would
//!   reach 0 one round after the end.
//!
//! A round past `recipe.rounds` gets the last round's value; round 0 gets
//! round 1's.

use cav_studio_proto::{Recipe, Schedule};

pub fn inner_lr(recipe: &Recipe, round: u32) -> f64 {
    let peak = recipe.inner_lr;
    let total = recipe.rounds.max(1);
    let r = round.clamp(1, total);
    let warmup = recipe.warmup_rounds;
    if r <= warmup {
        return peak * f64::from(r) / f64::from(warmup + 1);
    }
    let n = total - warmup; // ≥ 1, since warmup < r ≤ total
    let j = r - warmup - 1;
    match recipe.schedule {
        Schedule::Constant => peak,
        Schedule::Cosine => {
            if n <= 1 {
                return peak;
            }
            let min = 0.1 * peak;
            let x = f64::from(j) / f64::from(n - 1);
            min + (peak - min) * 0.5 * (1.0 + (std::f64::consts::PI * x).cos())
        }
        Schedule::Wsd { decay_fraction } => {
            let d = ((f64::from(total) * decay_fraction.clamp(0.0, 1.0)).ceil() as u32).min(n);
            if r <= total - d {
                peak
            } else {
                peak * f64::from(total - r + 1) / f64::from(d + 1)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_studio_proto::{Task, defaults};

    fn recipe(schedule: Schedule, rounds: u32, warmup: u32) -> Recipe {
        Recipe {
            schedule,
            rounds,
            warmup_rounds: warmup,
            inner_lr: 1.0,
            ..defaults::recipe(Task::Classifier)
        }
    }

    fn all(r: &Recipe) -> Vec<f64> {
        (1..=r.rounds).map(|i| inner_lr(r, i)).collect()
    }

    #[test]
    fn wsd_warms_up_holds_and_decays() {
        let r = recipe(
            Schedule::Wsd {
                decay_fraction: 0.2,
            },
            10,
            1,
        );
        let lr = all(&r);
        assert_eq!(lr[0], 0.5);
        assert_eq!(&lr[1..8], &[1.0; 7]);
        assert!((lr[8] - 2.0 / 3.0).abs() < 1e-12);
        assert!((lr[9] - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(inner_lr(&r, 0), 0.5);
        assert_eq!(inner_lr(&r, 99), lr[9]);
    }

    #[test]
    fn cosine_and_constant() {
        let r = recipe(Schedule::Cosine, 5, 0);
        let lr = all(&r);
        assert_eq!(lr[0], 1.0);
        assert!((lr[4] - 0.1).abs() < 1e-12);
        assert!(lr.windows(2).all(|w| w[1] < w[0]));
        let r = recipe(Schedule::Constant, 4, 2);
        assert_eq!(all(&r), [1.0 / 3.0, 2.0 / 3.0, 1.0, 1.0]);
        // A warmup as long as the run never reaches the peak.
        let r = recipe(Schedule::Constant, 2, 5);
        assert_eq!(all(&r), [1.0 / 6.0, 2.0 / 6.0]);
    }

    #[test]
    fn default_recipe_is_sane() {
        let r = defaults::recipe(Task::EmbeddingSgns);
        let lr = all(&r);
        assert_eq!(lr.len(), r.rounds as usize);
        assert!(lr.iter().all(|&x| x > 0.0 && x <= r.inner_lr));
    }
}
