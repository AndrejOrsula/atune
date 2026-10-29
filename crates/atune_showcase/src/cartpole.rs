//! CartPole-v1 and the Augmented Random Search learner behind the `cartpole`
//! problem.
//!
//! The environment follows Gymnasium's `CartPole-v1`: gravity 9.8, a cart of
//! mass 1.0, a pole of mass 0.1 and half-length 0.5, a push of 10 newtons to
//! either side, and Euler integration at `tau = 0.02` seconds. An episode
//! terminates when the cart leaves `|x| ≤ 2.4` or the pole leaves `|θ| ≤ 12°`,
//! and is truncated at 500 steps; its return is its length.
//!
//! The learner is basic Augmented Random Search (Mania, Guy and Recht 2018,
//! V1) on a linear deterministic policy `w ∈ R⁵`: it pushes right iff
//! `w · (x, ẋ, θ, θ̇, 1) > 0`. Each iteration draws [`DIRECTIONS`] Rademacher
//! directions `δ ∈ {−1, +1}⁵`, runs one episode at `w + νδ` and one at
//! `w − νδ` from a shared start state, and moves
//! `w ← w + α / (N σ_R) · Σ (r₊ − r₋) δ`, with `σ_R` the standard deviation of
//! the `2N` returns (no update when it is 0). An epoch is [`ITERATIONS`]
//! iterations followed by [`EVAL_EPISODES`] evaluation episodes from fixed
//! start states; the epoch's shortfall is 500 minus their mean length.
//!
//! A run reports, after epoch `k`, the mean shortfall over its epochs `1..=k`:
//! the area above its learning curve so far, which rewards learning fast as
//! well as learning well. After [`crate::training::STEPS`] epochs that mean is the objective,
//! so a scheduler's rung at epoch `k` compares runs over the same epochs. 0 is
//! a lower bound: it would mean balancing the pole for all 500 steps of every
//! evaluation episode from the first epoch on. A checkpoint carries the
//! shortfall sum with the weights, so a paused run resumes its own mean, and a
//! PBT or PB2 fork inherits its parent's: the child's report at epoch `k`
//! averages the parent's epochs up to the fork and its own after it.
//!
//! A linear policy only reads the sign of `w · s`, so plain ARS from `w = 0`
//! is scale-equivariant: scaling `α` and `ν` together scales every iterate,
//! and the landscape would depend on `ν / α` alone. Training therefore starts
//! from the fixed weights [`INITIAL_WEIGHTS`], which sets a scale: a step size
//! far below it barely moves the policy in [`crate::training::STEPS`] epochs, and a noise far
//! below it rarely changes an action.
//!
//! Everything is integer hashing (the `SplitMix64` finalizer of
//! [`crate::training::unit_noise`]) and basic float arithmetic: sine and
//! cosine are fixed polynomials ([`sin`], [`cos`]), `10^x` is [`pow10`], and
//! the only other operations are `+ − × ÷`, `sqrt` and `floor`, which IEEE 754
//! rounds exactly. The host and the browser therefore train bit for bit the
//! same policies.

mod environment;
mod training;

pub use environment::{
    DIRECTIONS, EVAL_EPISODES, EVAL_SEED, FORCE, GRAVITY, HALF_LENGTH, Hyper, INITIAL_WEIGHTS,
    ITERATIONS, MASS_CART, MASS_POLE, MAX_STEPS, START_SPREAD, State, TAU, THETA_LIMIT, TRAIN_SEED,
    WEIGHTS, X_LIMIT, act, advance, cos, episode, eval_start, evaluate, pow10, replay, sin,
    terminated,
};
pub use training::{Learner, objective, train};

#[cfg(test)]
mod tests {
    use super::training::{DRAWS_PER_EPOCH, MAX_EPOCH};
    use super::{
        INITIAL_WEIGHTS, Learner, MAX_STEPS, THETA_LIMIT, advance, cos, episode, eval_start,
        evaluate, objective, pow10, replay, sin, terminated, train,
    };
    use crate::training::STEPS;

    #[test]
    fn the_polynomials_match_the_library() {
        const N: i32 = 4000;
        const { assert!(THETA_LIMIT < 0.25) };
        for i in -N..=N {
            let x = 0.25 * f64::from(i) / f64::from(N);
            assert!((sin(x) - x.sin()).abs() < 1e-12, "sin {x}");
            assert!((cos(x) - x.cos()).abs() < 1e-12, "cos {x}");
        }
        assert_eq!(sin(0.0).to_bits(), 0.0_f64.to_bits());
        assert_eq!(cos(0.0).to_bits(), 1.0_f64.to_bits());
        for i in -440..=220 {
            let x = f64::from(i) / 20.0;
            let want = 10_f64.powf(x);
            assert!(((pow10(x) - want) / want).abs() < 1e-14, "10^{x}");
        }
        assert_eq!(pow10(0.0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(pow10(-3.0).to_bits(), 0.001_f64.to_bits());
        assert!(pow10(f64::NAN).is_nan());
    }

    #[test]
    fn the_dynamics_match_gymnasium() {
        // Gymnasium 1.3.0 `CartPole-v1` after `reset(seed=0)`: its internal
        // float64 state, then after the actions below (`env.unwrapped.state`).
        let mut state = [
            0.013_696_168_732_145_436,
            -0.023_021_328_623_612_97,
            -0.045_902_647_606_380_534,
            -0.048_347_236_447_147_09,
        ];
        for action in [1, 0, 0, 1, 1, 1, 0, 1, 0, 0] {
            state = advance(state, action == 1);
        }
        let want = [
            0.037_084_847_589_416_78,
            -0.013_960_643_916_825_277,
            -0.111_605_399_248_976_71,
            -0.249_638_399_368_715_46,
        ];
        for (got, want) in state.iter().zip(want) {
            assert!((got - want).abs() < 1e-12, "{state:?}");
        }
        // Pushing left from rest tips the pole right.
        let left = advance([0.0; 4], false);
        assert!(left[1] < 0.0 && left[3] > 0.0, "{left:?}");
        assert!(!terminated(&[2.4, 0.0, THETA_LIMIT, 0.0]));
        assert!(terminated(&[2.41, 0.0, 0.0, 0.0]));
        assert!(terminated(&[0.0, 0.0, -0.21, 0.0]));
    }

    #[test]
    fn episodes_end_at_termination_or_truncation() {
        let start = eval_start(0);
        assert!(start.iter().all(|v| v.abs() <= 0.05), "{start:?}");
        // Always pushing one way falls within a few steps (Gymnasium: 8 from
        // its seed-0 start).
        let right = episode(&[0.0, 0.0, 0.0, 0.0, 1.0], start);
        assert!((5..20).contains(&right), "{right}");
        // A hand-tuned linear controller balances to the limit.
        let balanced = [0.0, 0.5, 10.0, 2.0, 0.0];
        assert_eq!(episode(&balanced, start), MAX_STEPS);
        assert_eq!(replay(&balanced).len(), MAX_STEPS as usize + 1);
        let fallen = replay(&[0.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(fallen.len(), right as usize + 1);
        assert!(terminated(fallen.last().unwrap()));
    }

    #[test]
    fn a_checkpoint_round_trips_and_resumes_bit_for_bit() {
        let hyper = super::Hyper::new(-0.5, -1.0);
        let mut whole = Learner::new();
        let mut paused = Learner::new();
        for _ in 0..3 {
            let _ = whole.train_epoch(hyper);
            let _ = paused.train_epoch(hyper);
        }
        let text = paused.checkpoint();
        let mut resumed = Learner::from_checkpoint(&text).expect("a checkpoint parses");
        assert_eq!(resumed, paused);
        for _ in 0..2 {
            assert_eq!(
                whole.train_epoch(hyper).to_bits(),
                resumed.train_epoch(hyper).to_bits()
            );
        }
        assert_eq!(whole, resumed);
        for bad in [
            "",
            "ars2",
            "ars1:0:0:0:0:0:0:0",
            "ars3:0:0:0:0:0:0:0:0",
            "ars2:0:0:0:0:0:0:0",
            "ars2:0:0:7ff0000000000000:0:0:0:0:0",
            "1.5",
        ] {
            assert_eq!(Learner::from_checkpoint(bad), None, "{bad:?}");
        }
        for suffix in [":0", ":junk", ":"] {
            let extra = format!("{text}{suffix}");
            assert_eq!(Learner::from_checkpoint(&extra), None, "{extra:?}");
        }
        let fresh = Learner::new().checkpoint();
        assert_eq!(Learner::from_checkpoint(&fresh), Some(Learner::new()));
        for (epoch, draws) in [(1, 0), (0, 1), (u64::MAX, u64::MAX), (MAX_EPOCH + 1, 0)] {
            let forged = fresh.replacen("ars2:0:0:", &format!("ars2:{epoch:x}:{draws:x}:"), 1);
            assert_eq!(Learner::from_checkpoint(&forged), None, "{forged:?}");
        }
        // Each epoch's shortfall is in [0, 500], so the sum is in [0, 500 × epoch].
        let with_sum = |epoch: u64, sum: f64| {
            let draws = epoch * DRAWS_PER_EPOCH;
            fresh.replacen(
                "ars2:0:0:0:",
                &format!("ars2:{epoch:x}:{draws:x}:{:x}:", sum.to_bits()),
                1,
            )
        };
        for (epoch, sum, ok) in [
            (0, 0.0, true),
            (0, 1.0, false),
            (1, 500.0, true),
            (1, 500.000_000_000_1, false),
            (2, -1.0, false),
            (2, 999.5, true),
        ] {
            let text = with_sum(epoch, sum);
            assert_eq!(Learner::from_checkpoint(&text).is_some(), ok, "{text:?}");
        }
    }

    #[test]
    fn training_is_deterministic_and_learns_somewhere() {
        let (learner, value) = train(-0.5, -1.0);
        let (again, repeat) = train(-0.5, -1.0);
        assert_eq!(learner, again);
        assert_eq!(value.to_bits(), repeat.to_bits());
        assert_eq!(objective(-0.5, -1.0).to_bits(), value.to_bits());
        assert!((0.0..=f64::from(MAX_STEPS)).contains(&value));
    }

    /// A run reports the mean shortfall over its epochs so far, so the final
    /// report is the objective and a run that learns earlier scores lower.
    #[test]
    fn a_run_reports_the_running_mean_shortfall() {
        let hyper = super::Hyper::new(-1.5, -1.0);
        let mut learner = Learner::new();
        assert_eq!(
            learner.value().to_bits(),
            evaluate(&INITIAL_WEIGHTS).to_bits()
        );
        let (mut sum, mut count) = (0.0, 0.0);
        for epoch in 1..=STEPS {
            let report = learner.train_epoch(hyper);
            sum += evaluate(&learner.weights);
            count += 1.0;
            assert_eq!(learner.epoch, epoch);
            assert_eq!(report.to_bits(), (sum / count).to_bits(), "epoch {epoch}");
            assert_eq!(report.to_bits(), learner.value().to_bits());
        }
        assert_eq!(learner.value().to_bits(), objective(-1.5, -1.0).to_bits());
    }

    /// The fixed-seed landscape the page shows is graded, not a plateau: the
    /// fastest learners near `(−1, −0.9)` solve the task after one epoch,
    /// slower step sizes take several, and a tiny step size or noise barely
    /// learns at all.
    #[test]
    fn the_landscape_is_graded_from_fast_learners_to_failing_edges() {
        assert!(evaluate(&INITIAL_WEIGHTS) > 400.0, "training starts poor");
        let fast = objective(-1.0, -0.9);
        assert!(fast > 0.0 && fast < 30.0, "{fast}");
        let slower = objective(-1.8, -1.0);
        assert!(slower > 100.0 && slower < 300.0, "{slower}");
        for (x, y) in [(-2.4, -0.2), (-1.5, -2.45)] {
            assert!(objective(x, y) > 400.0, "({x}, {y})");
        }
    }
}
