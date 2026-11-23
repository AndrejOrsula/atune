//! Typed constraints: the sign convention, the arithmetic, and where a trial's
//! constraint values live.
//!
//! # The recording mechanism
//!
//! A constraint value is **typed state on the trial**, not an extra objective
//! column and not a new [`Storage`](crate::storage::Storage) operation — the
//! trait is frozen, and the design's answer to "somewhere to put structured
//! side-data" is a versioned [`StateBlob`](crate::storage::StateBlob) in a
//! [`Scope`] — "no `system_attrs` junk drawer".
//! Concretely:
//!
//! - an objective calls
//!   [`TrialCtx::record_constraints`](crate::objective::TrialCtx::record_constraints),
//!   which writes a [`TrialConstraints`] blob to [`constraint_scope`] — a
//!   [`Scope::Named`] slot keyed by the trial, exactly like a checkpoint
//!   reference and independently keyed from retry, fan, and legacy
//!   [`Scope::Trial`] state;
//! - the study loop copies the values onto the finishing trial's
//!   [`FrozenTrial::constraints`](crate::trial::FrozenTrial::constraints) before
//!   [`after_trial`](crate::sampler::Sampler::after_trial), which is how
//!   [`Nsga2`](crate::sampler::Nsga2) sees them (the same channel the per-seed
//!   replicate fan uses);
//! - [`Study::trial_constraints`](crate::study::Study::trial_constraints) reads
//!   them back for a report, a dashboard or
//!   [`Study::pareto_front`](crate::study::Study::pareto_front).
//!
//! A study that never records a constraint writes no constraint state at all,
//! so nothing about its storage bytes changes.
//!
//! # A multi-seed fan is aggregated conservatively
//!
//! Under a [`SeedProtocol`](crate::seed_protocol::SeedProtocol) fan one trial is
//! *k* evaluations, so it records *k* constraint vectors. They collapse into the
//! trial's one vector through [`worst_constraints`] — the **componentwise
//! maximum**, i.e. the worst violation any replicate saw — because "this
//! configuration is feasible" has to mean *feasible on every seed*. The
//! per-replicate vectors are kept alongside on
//! [`ReplicateResult::constraints`](crate::seed_protocol::ReplicateResult::constraints),
//! exactly as the per-seed objective values are, so aggregation loses nothing.
//!
//! # The sign convention
//!
//! **`≤ 0` is satisfied, `> 0` is violated** (Optuna's convention, so a study
//! ported from there keeps its constraint functions). The magnitude matters: it
//! is what ranks two infeasible solutions against each other
//! ([`compare_violations`](crate::pareto::compare_violations)).

use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId};
use crate::storage::Scope;
use crate::storage::trial_state::TrialStateSpec;
use serde::{Deserialize, Serialize};
use std::borrow::Borrow;

/// The `kind` tag of a trial's constraint-value state blob.
pub const CONSTRAINT_BLOB_KIND: &str = "atune.constraints";

/// The schema version of the [`CONSTRAINT_BLOB_KIND`] payload
/// ([`TrialConstraints`]).
pub const CONSTRAINT_BLOB_VERSION: u32 = 1;

pub(crate) const CONSTRAINT_STATE: TrialStateSpec = TrialStateSpec::new(
    CONSTRAINT_BLOB_KIND,
    CONSTRAINT_BLOB_VERSION,
    /* legacy_shared_scope */ false,
);

/// The [`Scope`] a trial's constraint values are stored under.
///
/// A [`Scope::Named`] slot keyed by the trial id, independently keyed from
/// retry, fan, checkpoint, and the historical shared [`Scope::Trial`] slot.
#[must_use]
pub fn constraint_scope(study: StudyId, trial: TrialId) -> Scope {
    CONSTRAINT_STATE.scope(study, trial)
}

/// The number of constraint dimensions, as the `u32` storage records.
///
/// # Errors
///
/// [`Error::OutOfRange`] if `dimensions` exceeds `u32::MAX`.
pub(crate) fn arity(dimensions: usize) -> Result<u32> {
    u32::try_from(dimensions).map_err(|_| Error::OutOfRange {
        param: "constraints".into(),
        detail: "constraint vector has more than u32::MAX dimensions".into(),
    })
}

/// The constraint values a trial recorded.
///
/// One number per constraint, in the order the objective reported them.
/// **`≤ 0` is satisfied, `> 0` is violated.**
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TrialConstraints {
    /// The recorded values, in report order.
    pub values: Vec<f64>,
}

impl TrialConstraints {
    /// Wraps recorded values.
    #[must_use]
    pub fn new(values: Vec<f64>) -> Self {
        Self { values }
    }

    /// `true` if every recorded value is satisfied ([`is_feasible`]).
    #[must_use]
    pub fn is_feasible(&self) -> bool {
        is_feasible(&self.values)
    }

    /// The scalar total violation ([`total_violation`]). This may be infinite
    /// when a finite positive sum overflows; use
    /// [`compare_violations`](crate::pareto::compare_violations) to
    /// compare constraint vectors without losing their finite ordering.
    #[must_use]
    pub fn total_violation(&self) -> f64 {
        total_violation(&self.values)
    }
}

/// Whether every constraint value is satisfied — the feasibility test.
///
/// Satisfied means `≤ 0`. A `NaN` is **not** satisfied: `NaN <= 0.0` is `false`
/// in IEEE arithmetic, which happens to be the answer we want, and it is
/// asserted rather than left to luck — a constraint that could not be evaluated
/// must never read as met. `-∞` is satisfied (it is a legitimate "very much
/// inside the feasible region").
///
/// An **empty** slice is vacuously feasible; callers that need to distinguish
/// "declared nothing" from "declared and satisfied" use
/// [`Point::constraints`](crate::pareto::Point::constraints), which is `None` in
/// the first case.
///
/// ```
/// use atune_core::pareto::is_feasible;
///
/// assert!(is_feasible(&[-1.0, 0.0]));
/// assert!(!is_feasible(&[-1.0, 0.5]));
/// assert!(!is_feasible(&[f64::NAN]), "an unevaluated constraint is not met");
/// assert!(is_feasible(&[]), "nothing to violate");
/// ```
#[must_use]
pub fn is_feasible<I>(constraints: I) -> bool
where
    I: IntoIterator,
    I::Item: Borrow<f64>,
{
    constraints.into_iter().all(|value| {
        let value = *value.borrow();
        !value.is_nan() && value <= 0.0
    })
}

/// The scalar total constraint violation: the sum of the **positive** parts.
///
/// This `f64` can be `+∞` if a finite positive sum overflows, as well as for a
/// `NaN` or `+∞` input. To rank constraint vectors while preserving the order
/// between finite sums that overflow, use
/// [`compare_violations`](crate::pareto::compare_violations).
///
/// [`constrained_dominates`](crate::pareto::constrained_dominates) uses the
/// same positive-sum ordering: the solution closer to the feasible region wins,
/// which drives an infeasible population toward feasibility.
///
/// Satisfied constraints contribute nothing (they are *not* rewarded — a
/// solution deep inside the feasible region does not get to out-rank one merely
/// inside it on that basis). A `NaN` value yields `+∞`: a constraint that could
/// not be evaluated is treated as maximally violated, so it cannot slip through
/// as "contributes zero" the way a naive `if v > 0.0` sum would let it.
///
/// ```
/// use atune_core::pareto::total_violation;
///
/// assert_eq!(total_violation(&[-5.0, 0.0]), 0.0);
/// assert_eq!(total_violation(&[2.0, -1.0, 0.5]), 2.5);
/// assert_eq!(total_violation(&[f64::NAN, -1.0]), f64::INFINITY);
/// ```
#[must_use]
pub fn total_violation<I>(constraints: I) -> f64
where
    I: IntoIterator,
    I::Item: Borrow<f64>,
{
    let mut total = 0.0;
    for value in constraints {
        let value = *value.borrow();
        if value.is_nan() {
            return f64::INFINITY;
        }
        if value > 0.0 {
            total += value;
        }
    }
    total
}

/// The **conservative aggregate** of several evaluations' constraint vectors:
/// the componentwise **worst (maximum)** value.
///
/// This is how a multi-seed fan's *k* replicate vectors become the one vector the
/// trial carries. Maximum, and not the mean or the last one, because the sign
/// convention makes the largest value the worst one, and because "this
/// configuration is feasible" must mean **feasible under every seed**: a
/// configuration that satisfies a constraint on two replicates and violates it on
/// the third has not satisfied it. Averaging would let two comfortable replicates
/// pay for one violation, and keeping the last would make feasibility a function
/// of replicate order.
///
/// If every replicate recorded **nothing** (including when there are no
/// replicates), the result is empty: the fan is unconstrained. Once one
/// replicate declares a width `N`, every replicate must declare exactly `N`
/// values, including the replicates that recorded nothing. A missing or ragged
/// row therefore returns an all-`NaN` marker with the maximum declared width.
/// That marker is deliberately unmistakably invalid: it is not feasible and
/// has infinite total violation, so it cannot rank as feasible. Its shape is
/// stable under replicate permutation. For equal-width rows, a `NaN` wins over
/// any finite value in its component, so an unevaluated constraint cannot be
/// averaged away either — though
/// [`TrialCtx::record_constraints`](crate::objective::TrialCtx::record_constraints)
/// refuses a non-finite value at the source, so it should never get this far.
///
/// ```
/// use atune_core::pareto::worst_constraints;
///
/// // Satisfied on two seeds, violated on the third: the trial is infeasible.
/// let fan = [vec![-1.0, -2.0], vec![-3.0, 0.5], vec![2.0, -1.0]];
/// assert_eq!(worst_constraints(&fan), vec![2.0, 0.5]);
///
/// // Feasible on every replicate stays feasible.
/// let clean = [vec![-1.0], vec![-0.5]];
/// assert_eq!(worst_constraints(&clean), vec![-0.5]);
///
/// // Nothing recorded is not a declaration.
/// let silent: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
/// assert!(worst_constraints(&silent).is_empty());
/// ```
#[must_use]
pub fn worst_constraints<S: AsRef<[f64]>>(replicates: &[S]) -> Vec<f64> {
    let width = replicates
        .iter()
        .map(|values| values.as_ref().len())
        .max()
        .unwrap_or(0);

    // No declaration is the one valid zero-width shape. Once any row is
    // non-empty, however, an empty row is a missing declaration, not a row to
    // skip. Return a non-empty NaN marker rather than silently dropping that
    // replicate's constraints. Using the maximum width makes the marker's
    // shape independent of which mismatched row appears first.
    if width == 0 {
        return Vec::new();
    }
    if replicates
        .iter()
        .any(|values| values.as_ref().len() != width)
    {
        return vec![f64::NAN; width];
    }

    let Some(first) = replicates.first() else {
        return Vec::new();
    };
    let mut worst = first.as_ref().to_vec();
    for values in replicates {
        for (slot, value) in worst.iter_mut().zip(values.as_ref()) {
            // `NaN` is maximally violated, so it wins any comparison; the
            // plain `>` would answer `false` both ways and keep the finite
            // value instead. Canonicalise it so even different NaN payloads
            // cannot make the aggregate depend on replicate order. `total_cmp`
            // also gives equal finite values, including signed zero, one stable
            // representative under permutation.
            if value.is_nan() {
                *slot = f64::NAN;
            } else if !slot.is_nan() && value.total_cmp(slot).is_gt() {
                *slot = *value;
            }
        }
    }
    worst
}

#[cfg(test)]
mod iterator_input_tests {

    #[test]
    fn iterator_inputs_match_slice_edge_cases() {
        let cases: &[&[f64]] = &[
            &[],
            &[-f64::INFINITY, -1.0, 0.0],
            &[2.0, -1.0, 0.5],
            &[f64::NAN, -1.0],
            &[f64::INFINITY, -1.0],
            &[f64::MAX, f64::MAX],
        ];

        for values in cases {
            let feasible = super::is_feasible(*values);
            let violation = super::total_violation(*values);

            assert_eq!(super::is_feasible(values.iter()), feasible);
            assert_eq!(super::is_feasible(values.iter().copied()), feasible);
            assert_eq!(super::is_feasible(values.to_vec()), feasible);
            assert_eq!(
                super::total_violation(values.iter()).to_bits(),
                violation.to_bits(),
                "borrowed iterator for {values:?}"
            );
            assert_eq!(
                super::total_violation(values.iter().copied()).to_bits(),
                violation.to_bits(),
                "lazy iterator for {values:?}"
            );
            assert_eq!(
                super::total_violation(values.to_vec()).to_bits(),
                violation.to_bits(),
                "owned vector for {values:?}"
            );
        }
    }
}

#[cfg(test)]
mod arity_tests {
    use crate::error::Error;

    #[test]
    fn a_representable_dimension_count_is_its_own_arity() {
        assert_eq!(super::arity(0).unwrap(), 0);
        assert_eq!(super::arity(3).unwrap(), 3);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn a_dimension_count_past_u32_is_out_of_range() {
        let refused = super::arity(usize::MAX).unwrap_err();
        assert!(
            matches!(&refused, Error::OutOfRange { param, .. } if param == "constraints"),
            "{refused:?}"
        );
        assert!(refused.to_string().contains("u32::MAX"), "{refused}");
    }
}
