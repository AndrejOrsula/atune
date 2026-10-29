//! Borrowed view of one solution's objectives and constraints.

use super::constraint;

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
/// (see [`constrained_dominates`](super::dominance::constrained_dominates)).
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
pub struct Point<'data> {
    /// The objective values, one per study
    /// [`Direction`](crate::study::Direction).
    pub values: &'data [f64],
    /// The constraint values, if the solution declared any. `≤ 0` is satisfied.
    pub constraints: Option<&'data [f64]>,
}

impl<'data> Point<'data> {
    /// A point with objectives and constraints; an empty constraint slice
    /// becomes `None`.
    #[must_use]
    pub const fn new(values: &'data [f64], constraints: &'data [f64]) -> Self {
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
    pub const fn new_with_unconstrained(values: &'data [f64]) -> Self {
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
        self.constraints.is_none_or(constraint::is_feasible)
    }

    /// The scalar total constraint violation; `0` when it declared none.
    ///
    /// The result may be infinite when a finite positive sum overflows. Use
    /// [`compare_violations`](super::compare_violations) to rank two constraint
    /// vectors without losing their finite ordering.
    #[must_use]
    pub fn violation(&self) -> f64 {
        self.constraints.map_or(0.0, constraint::total_violation)
    }
}
