//! Typed constraints: the sign convention, the arithmetic, and where a trial's
//! constraint values live.
//!
//! # The recording mechanism
//!
//! A constraint value is **typed state on the trial**, not an extra objective
//! column and not a new [`Storage`](crate::storage::Storage) operation — the
//! trait is frozen, and the design's answer to "somewhere to put structured
//! side-data" is a versioned [`StateBlob`] in a
//! [`Scope`] — "no `system_attrs` junk drawer".
//! Concretely:
//!
//! - an objective calls
//!   [`TrialCtx::record_constraints`](crate::objective::TrialCtx::record_constraints),
//!   which writes a [`TrialConstraints`] blob to [`constraint_scope`] — a
//!   [`Scope::Named`] slot keyed by the trial, exactly like a checkpoint
//!   reference, and deliberately **not** [`Scope::Trial`], whose single blob is
//!   already spoken for by the retry lineage and the replicate fan;
//! - the study loop copies the values onto the finishing trial's
//!   [`FrozenTrial::constraints`](crate::trial::FrozenTrial::constraints) before
//!   [`after_trial`](crate::sampler::Sampler::after_trial), which is how
//!  [`Nsga2`](crate::sampler::Nsga2) sees them (the same channel opened for
//!   the per-seed replicate fan);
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
//! ([`total_violation`]).

use crate::error::Result;
use crate::id::{StudyId, TrialId};
use crate::storage::{Scope, StateBlob};
use serde::{Deserialize, Serialize};

/// The `kind` tag of a trial's constraint-value state blob.
pub const CONSTRAINT_BLOB_KIND: &str = "atune.constraints";

/// The schema version of the [`CONSTRAINT_BLOB_KIND`] payload
/// ([`TrialConstraints`]).
pub const CONSTRAINT_BLOB_VERSION: u32 = 1;

/// The [`Scope`] a trial's constraint values are stored under.
///
/// A [`Scope::Named`] slot keyed by the trial id, kept separate from
/// [`Scope::Trial`] (whose single blob already holds the retry lineage or the
/// replicate fan) and from the checkpoint slot, so the three never overwrite one
/// another.
#[must_use]
pub fn constraint_scope(study: StudyId, trial: TrialId) -> Scope {
    Scope::Named(study, format!("{CONSTRAINT_BLOB_KIND}.{}", trial.get()))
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

    /// The total violation ([`total_violation`]).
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
pub fn is_feasible(constraints: &[f64]) -> bool {
    constraints
        .iter()
        .all(|value| !value.is_nan() && *value <= 0.0)
}

/// The total constraint violation: the sum of the **positive** parts.
///
/// This is what ranks two infeasible solutions against each other under
/// [`constrained_dominates`](crate::pareto::constrained_dominates): the one that
/// is closer to the feasible region wins, which is what drives an infeasible
/// population toward feasibility instead of leaving it to drift.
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
pub fn total_violation(constraints: &[f64]) -> f64 {
    let mut total = 0.0;
    for value in constraints {
        if value.is_nan() {
            return f64::INFINITY;
        }
        if *value > 0.0 {
            total += *value;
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
/// A replicate that recorded **nothing** contributes nothing (an empty vector is
/// a declaration of nothing, not of feasibility — the same rule
/// [`Point::new`](crate::pareto::Point::new) applies). The result therefore has
/// the length of the longest recorded vector, and is empty when no replicate
/// recorded anything at all. A `NaN` wins over any finite value, so an
/// unevaluated constraint cannot be averaged away either — though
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
    let mut worst: Vec<Option<f64>> = vec![None; width];
    for values in replicates {
        for (slot, value) in worst.iter_mut().zip(values.as_ref()) {
            let beats = match slot {
                None => true,
                // `NaN` is maximally violated, so it wins any comparison; the
                // plain `>` would answer `false` both ways and keep the finite
                // value instead.
                Some(current) => value.is_nan() || (!current.is_nan() && *value > *current),
            };
            if beats {
                *slot = Some(*value);
            }
        }
    }
    // Every slot below `width` was written by at least the replicate that made
    // the vector that long, so the fallback is unreachable.
    worst
        .into_iter()
        .map(|value| value.unwrap_or(0.0))
        .collect()
}

/// Encodes constraint values as the versioned state blob
/// [`constraint_scope`] holds.
///
/// One place builds the blob, so the objective's own `record_constraints` and the
/// study loop's fan aggregation cannot drift apart on kind or version.
///
/// # Errors
///
/// [`Error::Storage`](crate::error::Error::Storage) if the values cannot be
/// serialized.
pub(crate) fn constraint_blob(values: Vec<f64>) -> Result<StateBlob> {
    StateBlob::encode(
        CONSTRAINT_BLOB_KIND,
        CONSTRAINT_BLOB_VERSION,
        &TrialConstraints::new(values),
    )
}
