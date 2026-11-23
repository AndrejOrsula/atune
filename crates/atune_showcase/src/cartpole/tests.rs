use super::training::{DRAWS_PER_EPOCH, MAX_EPOCH};
use super::{Hyper, INITIAL_WEIGHTS, Learner, MAX_STEPS, THETA_LIMIT};
use crate::training::STEPS;

#[test]
fn the_polynomials_match_the_library() {
    const N: i32 = 4000;
    const { assert!(THETA_LIMIT < 0.25) };
    for i in -N..=N {
        let x = 0.25 * f64::from(i) / f64::from(N);
        assert!((super::sin(x) - x.sin()).abs() < 1e-12, "sin {x}");
        assert!((super::cos(x) - x.cos()).abs() < 1e-12, "cos {x}");
    }
    assert_eq!(super::sin(0.0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(super::cos(0.0).to_bits(), 1.0_f64.to_bits());
    for i in -440..=220 {
        let x = f64::from(i) / 20.0;
        let want = 10_f64.powf(x);
        assert!(((super::pow10(x) - want) / want).abs() < 1e-14, "10^{x}");
    }
    assert_eq!(super::pow10(0.0).to_bits(), 1.0_f64.to_bits());
    assert_eq!(super::pow10(-3.0).to_bits(), 0.001_f64.to_bits());
    assert!(super::pow10(f64::NAN).is_nan());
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
        state = super::advance(state, action == 1);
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
    let left = super::advance([0.0; 4], false);
    assert!(left[1] < 0.0 && left[3] > 0.0, "{left:?}");
    assert!(!super::terminated(&[2.4, 0.0, THETA_LIMIT, 0.0]));
    assert!(super::terminated(&[2.41, 0.0, 0.0, 0.0]));
    assert!(super::terminated(&[0.0, 0.0, -0.21, 0.0]));
}

#[test]
fn episodes_end_at_termination_or_truncation() {
    let start = super::eval_start(0);
    assert!(start.iter().all(|v| v.abs() <= 0.05), "{start:?}");
    // Always pushing one way falls within a few steps (Gymnasium: 8 from
    // its seed-0 start).
    let right = super::episode(&[0.0, 0.0, 0.0, 0.0, 1.0], start);
    assert!((5..20).contains(&right), "{right}");
    // A hand-tuned linear controller balances to the limit.
    let balanced = [0.0, 0.5, 10.0, 2.0, 0.0];
    assert_eq!(super::episode(&balanced, start), MAX_STEPS);
    assert_eq!(super::replay(&balanced).len(), MAX_STEPS as usize + 1);
    let fallen = super::replay(&[0.0, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(fallen.len(), right as usize + 1);
    assert!(super::terminated(fallen.last().unwrap()));
}

#[test]
fn a_checkpoint_round_trips_and_resumes_bit_for_bit() {
    let hyper = Hyper::new(-0.5, -1.0);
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
    let (learner, value) = super::train(-0.5, -1.0);
    let (again, repeat) = super::train(-0.5, -1.0);
    assert_eq!(learner, again);
    assert_eq!(value.to_bits(), repeat.to_bits());
    assert_eq!(super::objective(-0.5, -1.0).to_bits(), value.to_bits());
    assert!((0.0..=f64::from(MAX_STEPS)).contains(&value));
}

/// A run reports the mean shortfall over its epochs so far, so the final
/// report is the objective and a run that learns earlier scores lower.
#[test]
fn a_run_reports_the_running_mean_shortfall() {
    let hyper = Hyper::new(-1.5, -1.0);
    let mut learner = Learner::new();
    assert_eq!(
        learner.value().to_bits(),
        super::evaluate(&INITIAL_WEIGHTS).to_bits()
    );
    let (mut sum, mut count) = (0.0, 0.0);
    for epoch in 1..=STEPS {
        let report = learner.train_epoch(hyper);
        sum += super::evaluate(&learner.weights);
        count += 1.0;
        assert_eq!(learner.epoch, epoch);
        assert_eq!(report.to_bits(), (sum / count).to_bits(), "epoch {epoch}");
        assert_eq!(report.to_bits(), learner.value().to_bits());
    }
    assert_eq!(
        learner.value().to_bits(),
        super::objective(-1.5, -1.0).to_bits()
    );
}

/// The fixed-seed landscape the page shows is graded, not a plateau: the
/// fastest learners near `(−1, −0.9)` solve the task after one epoch,
/// slower step sizes take several, and a tiny step size or noise barely
/// learns at all.
#[test]
fn the_landscape_is_graded_from_fast_learners_to_failing_edges() {
    assert!(
        super::evaluate(&INITIAL_WEIGHTS) > 400.0,
        "training starts poor"
    );
    let fast = super::objective(-1.0, -0.9);
    assert!(fast > 0.0 && fast < 30.0, "{fast}");
    let slower = super::objective(-1.8, -1.0);
    assert!(slower > 100.0 && slower < 300.0, "{slower}");
    for (x, y) in [(-2.4, -0.2), (-1.5, -2.45)] {
        assert!(super::objective(x, y) > 400.0, "({x}, {y})");
    }
}
