//! [`Feasibility`], the health verdict a host attaches to each reported member.

/// Whether a reported member satisfies the host's health constraints, for
/// [`Ipbt::report`](super::Ipbt::report) and
/// [`InRunPopulation::report`](super::InRunPopulation::report).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Feasibility {
    /// The member satisfies its constraints; a finite fitness counts.
    Feasible,
    /// The member violates its constraints; its fitness never counts.
    Infeasible,
}

impl Feasibility {
    /// [`Feasible`](Self::Feasible) when `feasible`, else
    /// [`Infeasible`](Self::Infeasible).
    #[must_use]
    pub const fn from_feasible(feasible: bool) -> Self {
        if feasible {
            Self::Feasible
        } else {
            Self::Infeasible
        }
    }
}
