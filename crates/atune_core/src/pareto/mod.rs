//! Multi-objective comparison: dominance, fronts, crowding, constraints and
//! hypervolume.
//!
//! This is the arithmetic multi-objective optimization rests on, kept free of
//! any sampler, study or storage state so every piece can be pinned by an
//! exact golden computed by hand.
//! [`Nsga2`](crate::sampler::Nsga2) is its first consumer;
//! [`StudyView::pareto_front`](crate::study::StudyView::pareto_front) is the
//! second.
//!
//! | Piece | Answers |
//! |---|---|
//! | [`dominates`] | is `a` at least as good in every objective and better in one? |
//! | [`constrained_dominates`] | the same question, **feasibility first** |
//! | [`fast_non_dominated_sort`] | which front does each point belong to? |
//! | [`crowding_distance`] | how isolated is a point inside its front? |
//! | [`hypervolume`] | how much objective space does a front cover? |
//! | [`hypervolume_wfg`] | the same, exactly, in any number of objectives |
//! | [`hssp`] | which `k` points of a front keep the most hypervolume? |
//! | [`worst_constraints`] | what does a multi-seed fan's feasibility collapse to? |
//!
//! # Multi-objective is not a bolt-on
//!
//! The seams were built for this from the start: a trial's
//! [`values`](crate::trial::FrozenTrial::values) is a `Vec<f64>`,
//! [`Scheduler::on_report`](crate::scheduler::Scheduler::on_report) takes a
//! **values slice** so pruning is multi-objective-aware, and
//! [`StudyView::best`](crate::study::StudyView::best) deliberately returns
//! `None` for a multi-objective study because there is no total order on a
//! Pareto front. This module is the answer that replaces it.
//!
//! # Two decisions that run through everything
//!
//! **A `NaN` objective never wins.** A vector that carries a `NaN` — or that has
//! the wrong number of objectives — is *incomparable rubbish*: it dominates
//! nothing and is dominated by every well-formed vector, so it sinks to the last
//! front instead of silently colonising the Pareto set. This matches
//! [`Direction::is_better`](crate::study::Direction::is_better) (where `NaN` is
//! never better than anything) and the multi-seed aggregates (where `NaN`
//! propagates and simply cannot win). `±∞` is an ordinary float here and
//! compares normally.
//!
//! **Constraints are feasibility-first**
//! ([Constraints](https://andrejorsula.github.io/atune/latest/howto/multi-objective-and-constraints/)):
//! a feasible solution beats an infeasible one whatever
//! their objectives say, and two infeasible ones are ranked by total violation.
//! The sign convention is Optuna's — **`≤ 0` is satisfied, `> 0` is violated** —
//! and a constraint value is recorded as typed state on the trial
//! ([`constraint`], [`TrialCtx::record_constraints`](crate::objective::TrialCtx::record_constraints)),
//! never as an extra objective column. A trial that is a **multi-seed fan**
//! records one vector per replicate and carries their componentwise worst
//! ([`worst_constraints`]), because feasibility has to hold on every seed.

mod arithmetic;
pub mod constraint;
mod crowding;
mod dominance;
mod hssp;
mod hypervolume;
mod wfg;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod wfg_hssp_tests;

pub use constraint::{
    CONSTRAINT_BLOB_KIND, CONSTRAINT_BLOB_VERSION, TrialConstraints, constraint_scope, is_feasible,
    total_violation, worst_constraints,
};
pub use crowding::crowding_distance;
pub use dominance::{
    constrained_dominates, dominates, fast_non_dominated_sort, non_domination_ranks,
    pareto_front_indices,
};
pub(crate) use dominance::{constraint_front_indices, quality_cmp};
pub use hssp::hssp;
pub use hypervolume::{MAX_EXACT_HYPERVOLUME_DIM, hypervolume, nadir_point};
pub use wfg::hypervolume_wfg;

/// One solution as the comparison layer sees it: its objectives and, if it
/// declared any, its constraint values.
///
/// A borrowed view rather than an owned struct, so a caller ranking trials
/// borrows straight out of the [`FrozenTrial`](crate::trial::FrozenTrial)s it
/// already holds and copies nothing.
///
/// An **empty** constraint slice means "this solution declared no constraints"
/// and is normalised to `None` by [`Point::new`]: an empty list carries no
/// feasibility information, so treating it as a declaration would make every
/// such point beat every point that genuinely declared none
/// (see [`constrained_dominates`]).
///
/// ```
/// use atune_core::pareto::Point;
///
/// let plain = Point::new(&[1.0, 2.0], &[]);
/// assert_eq!(plain.constraints, None, "an empty list is not a declaration");
///
/// let constrained = Point::new(&[1.0, 2.0], &[-0.5]);
/// assert!(constrained.is_feasible());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point<'a> {
    /// The objective values, one per study
    /// [`Direction`](crate::study::Direction).
    pub values: &'a [f64],
    /// The constraint values, if the solution declared any. `≤ 0` is satisfied.
    pub constraints: Option<&'a [f64]>,
}

impl<'a> Point<'a> {
    /// A point with objectives and constraints; an empty constraint slice
    /// becomes `None`.
    #[must_use]
    pub const fn new(values: &'a [f64], constraints: &'a [f64]) -> Self {
        Self {
            values,
            constraints: if constraints.is_empty() {
                None
            } else {
                Some(constraints)
            },
        }
    }

    /// A point that declares no constraints.
    #[must_use]
    pub const fn unconstrained(values: &'a [f64]) -> Self {
        Self {
            values,
            constraints: None,
        }
    }

    /// `true` if the point declared no constraints, or declared only satisfied
    /// ones.
    ///
    /// A solution that declared nothing is *not* infeasible — it simply said
    /// nothing about feasibility.
    #[must_use]
    pub fn is_feasible(&self) -> bool {
        self.constraints.is_none_or(is_feasible)
    }

    /// The point's total constraint violation; `0` when it declared none.
    #[must_use]
    pub fn violation(&self) -> f64 {
        self.constraints.map_or(0.0, total_violation)
    }
}
