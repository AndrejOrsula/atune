//! The sampler-driving engine, at the seam and nothing above it.
//!
//! Both deliverables of the sampler-quality gate reduce to the same loop: hand
//! a [`Sampler`] a growing history and ask it for the next point. This module
//! is that loop, expressed as three primitives — [`suggest`] (one sampler
//! decision), [`record`] (fold one observation into the history), and
//! [`optimize`] (the sequential oracle that composes them into a best-value
//! curve).
//!
//! # Why drive the sampler seam directly, not the `Study` loop
//!
//! `atune_core`'s [`Study`](atune_core::study::Study) is the full ask/tell
//! driver, but its `TrialCtx` borrows the study, so holding several open trials
//! across the kurobako adapter's message boundary would need a self-referential
//! handle. Driving the [`Sampler`] seam against a
//! hand-maintained [`StudyView`] avoids that
//! entirely and is *exactly* the translation the gate is specified as — "ask →
//! sampler suggest, tell → observe" — while still using the real samplers, the
//! real transform layer, the real history/visibility model and the real
//! trial-number seed derivation. Nothing here re-implements a sampler.
//!
//! # Determinism
//!
//! [`optimize`] is a pure function of `(sampler kind, problem, seed, budget)`:
//! the sampler's per-trial RNG is keyed on the trial number and the study seed
//! ([`TrialMeta::new_with_study_seed`](atune_core::trial::TrialMeta::new_with_study_seed)), the problem
//! objectives are pure, and the history is folded in trial-number order. Run it
//! twice and the curve is byte-identical (a property the regression test
//! asserts). That identity is per platform (`docs/concepts/determinism.md`):
//! samplers such as [`Tpe`](atune_core::sampler::Tpe) use `f64`
//! transcendentals, so a committed curve is pinned with a tolerance rather than
//! bit-for-bit.

use crate::problem::{Curve, Problem};
use atune_core::Result;
use atune_core::id::{StudyId, TrialId, TrialNumber};
use atune_core::sampler::Sampler;
use atune_core::space::{Assignment, SpaceSchema};
use atune_core::study::{Direction, StudyView};
use atune_core::trial::{FrozenTrial, TrialMeta, TrialState};

/// The synthetic study id every harness view uses.
///
/// A benchmark run is a single study; the id is only ever compared to itself.
const STUDY: StudyId = StudyId::new(0);

/// Asks `sampler` for the next point, given the history in `view`.
///
/// Derives the trial's seed from `(seed, number)`, infers the relative space
/// (for a declared-space view that is the schema verbatim) and samples it
/// jointly — the same three steps the real study loop performs at ask time.
///
/// # Errors
///
/// Whatever the sampler reports: an inference failure or a malformed
/// distribution ([`Error::Sampler`](atune_core::Error::Sampler) /
/// [`Error::InvalidSpace`](atune_core::Error::InvalidSpace)).
pub fn suggest(
    sampler: &dyn Sampler,
    view: &StudyView,
    seed: u64,
    number: u64,
) -> Result<Assignment> {
    let meta =
        TrialMeta::new_with_study_seed(TrialId::new(number + 1), TrialNumber::new(number), seed);
    let space = sampler.infer_relative_space(view)?;
    sampler.sample_relative(view, &meta, &space)
}

/// Folds one trial's outcome into `view`, in the state a sampler should see it.
///
/// - `TrialState::Complete` with `value = Some(v)` — a finished observation the
///   sampler learns from ([`StudyView::visible`]).
/// - `TrialState::Running` with `value = None` — an in-flight trial, so a
///   parallel-repulsion sampler (TPE's constant liar) can see it as pending.
/// - `TrialState::Failed` with `value = None` — an unevaluable trial, invisible
///   to the sampler but recorded.
///
/// The distributions are copied from `schema` so the recorded trial carries the
/// support each value was drawn from, exactly as storage would.
pub fn record(
    view: &mut StudyView,
    schema: &SpaceSchema,
    number: u64,
    params: Assignment,
    state: TrialState,
    value: Option<f64>,
) {
    let mut trial = FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
    trial.state = state;
    for spec in schema {
        trial
            .distributions
            .insert(spec.name().to_owned(), spec.distribution().clone());
    }
    trial.params = params;
    trial.values = value.map(|v| vec![v]);
    view.upsert(trial);
}

/// Runs `sampler` on `problem` for `budget` trials and returns the best-value
/// curve.
///
/// The sequential oracle: each trial is completed and folded into the history
/// before the next is asked, so the sampler always sees the full record of what
/// came before — which is the standard, single-worker benchmark protocol. The
/// returned [`Curve`] has one entry per trial: the best objective seen so far.
///
/// # Errors
///
/// As [`suggest`], plus [`Error::InvalidSpace`](atune_core::Error::InvalidSpace)
/// if the problem's schema is malformed (the built-in problems never are).
pub fn optimize(
    sampler: &dyn Sampler,
    problem: &Problem,
    seed: u64,
    budget: usize,
) -> Result<Curve> {
    let schema = problem.schema()?;
    let mut view = StudyView::new(STUDY, vec![Direction::Minimize], Some(schema.clone()));
    let mut best = f64::INFINITY;
    let mut curve = Vec::with_capacity(budget);

    for n in 0..budget {
        let number = n as u64;
        let params = suggest(sampler, &view, seed, number)?;
        let value = problem.eval(&params);
        record(
            &mut view,
            &schema,
            number,
            params,
            TrialState::Complete,
            Some(value),
        );
        // `min` on the raw f64 would let a NaN objective poison the curve; the
        // explicit guard keeps a malformed evaluation from hiding the real best.
        if value < best {
            best = value;
        }
        curve.push(best);
    }

    Ok(Curve::new(curve))
}

#[cfg(test)]
mod tests {
    use crate::problem::Problem;
    use crate::sampler::SamplerKind;

    #[test]
    fn the_curve_is_monotone_non_increasing_and_full_length() {
        let curve = super::optimize(
            &*SamplerKind::Tpe.build(),
            &Problem::new_with_sphere(2),
            0,
            64,
        )
        .unwrap();
        assert_eq!(curve.len(), 64);
        for window in curve.values().windows(2) {
            assert!(window[1] <= window[0], "best-so-far must never rise");
        }
    }

    #[test]
    fn a_run_is_a_pure_function_of_seed_and_budget() {
        // Same inputs, twice, byte-identical — the determinism promise the gate
        // relies on. Covers every sampler, including the learning one.
        for kind in SamplerKind::ALL {
            let a = super::optimize(&*kind.build(), &Problem::new_with_sphere(3), 7, 48).unwrap();
            let b = super::optimize(&*kind.build(), &Problem::new_with_sphere(3), 7, 48).unwrap();
            assert_eq!(a, b, "{} is not reproducible", kind.label());
        }
    }

    #[test]
    fn a_different_seed_moves_the_stochastic_samplers() {
        // Random and TPE depend on the seed; Sobol deliberately does not.
        let a = super::optimize(
            &*SamplerKind::Random.build(),
            &Problem::new_with_sphere(3),
            1,
            32,
        )
        .unwrap();
        let b = super::optimize(
            &*SamplerKind::Random.build(),
            &Problem::new_with_sphere(3),
            2,
            32,
        )
        .unwrap();
        assert_ne!(a, b, "the study seed must matter for Random");

        let s1 = super::optimize(
            &*SamplerKind::Sobol.build(),
            &Problem::new_with_sphere(3),
            1,
            32,
        )
        .unwrap();
        let s2 = super::optimize(
            &*SamplerKind::Sobol.build(),
            &Problem::new_with_sphere(3),
            2,
            32,
        )
        .unwrap();
        assert_eq!(s1, s2, "Sobol is unscrambled: the seed must not move it");
    }
}
