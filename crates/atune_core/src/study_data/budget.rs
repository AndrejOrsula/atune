use serde::{Deserialize, Serialize};

/// What the `step` of an intermediate report counts.
///
/// Declaring the unit is what makes multi-fidelity scheduling explicit instead
/// of "whatever `step` meant to the caller" ([report intermediate
/// values](https://andrejorsula.github.io/atune/latest/howto/prune-and-schedule/)):
/// a budget of 1e6 *steps* and a budget of 1e6 *episodes* are wildly different
/// runs, and a scheduler that rations fidelity has to know which it is.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ResourceUnit {
    /// Environment steps — the RL default.
    #[default]
    Steps,
    /// Completed episodes.
    Episodes,
    /// Milliseconds of wall time.
    Walltime,
    /// A caller-defined unit (`"epochs"`, `"samples"`, …).
    Custom(String),
}

impl ResourceUnit {
    /// A short label, for logs and reports.
    #[must_use]
    pub fn label(&self) -> &str {
        match self {
            Self::Steps => "steps",
            Self::Episodes => "episodes",
            Self::Walltime => "walltime_ms",
            Self::Custom(name) => name,
        }
    }
}

/// What a study is allowed to spend.
///
/// Every field is optional; `None` means unbounded. Budgets are enforced at
/// ask time and exposed to objectives through
/// [`TrialCtx::budget`](crate::objective::TrialCtx::budget), because an RL run
/// legitimately needs to know how many environment steps it may use ([the
/// budget](https://andrejorsula.github.io/atune/latest/concepts/study-and-trial/)).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budget {
    /// Maximum number of trials to create.
    pub max_trials: Option<u64>,
    /// Cooperative maximum total fidelity, in the study's [`ResourceUnit`],
    /// summed over durable trial reports.
    ///
    /// The gate is evaluated from a storage snapshot before new work starts.
    /// Already-running trials may therefore carry the durable total past this
    /// value when multiple handles execute concurrently. Use it as a stop
    /// signal, not as an atomic cross-process reservation.
    ///
    /// The overshoot is bounded, not unknown. Admission stops the instant the
    /// durable total reaches the limit, so everything above it is work that was
    /// already in flight: with at most `P` trials in flight at once, across all
    /// handles and each handle's
    /// [`parallelism`](crate::study::StudyBuilder::parallelism) workers, and a
    /// per-trial charge of at most `F` units, the total can exceed the limit by
    /// at most `P * F`. A handle running one trial at a time, alone, therefore
    /// overshoots by at most the one trial that crossed the line.
    ///
    /// A hard atomic reservation was considered and deliberately not built: it
    /// would need an owning cross-process protocol to reserve and settle units
    /// before every evaluation, and this budget stops a search rather than
    /// metering a paid resource, so the bound above is what the contract owes.
    pub max_fidelity_units: Option<u64>,
    /// Wall-clock deadline, in the study clock's milliseconds. Compared
    /// against a [`Clock`](crate::clock::Clock); never read from the OS here.
    pub deadline_millis: Option<u64>,
}

impl Budget {
    /// An unbounded budget.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_trials: None,
            max_fidelity_units: None,
            deadline_millis: None,
        }
    }

    /// A budget of `max_trials` trials.
    #[must_use]
    pub const fn new_with_trials(max_trials: u64) -> Self {
        Self {
            max_trials: Some(max_trials),
            ..Self::new()
        }
    }

    /// Sets the cooperative fidelity budget.
    ///
    /// This is an ask-time stop signal based on durable reports, not an atomic
    /// reservation. Concurrent in-flight trials can overshoot it.
    #[must_use]
    pub const fn with_fidelity_units(mut self, units: u64) -> Self {
        self.max_fidelity_units = Some(units);
        self
    }

    /// Sets the deadline, in the study clock's milliseconds.
    #[must_use]
    pub const fn with_deadline_millis(mut self, millis: u64) -> Self {
        self.deadline_millis = Some(millis);
        self
    }

    /// `true` if nothing is limited.
    #[must_use]
    pub const fn is_unbounded(&self) -> bool {
        self.max_trials.is_none()
            && self.max_fidelity_units.is_none()
            && self.deadline_millis.is_none()
    }

    /// `true` if the budget is exhausted at `(trials, fidelity_units, now)`.
    ///
    /// `now_millis` comes from the study's [`Clock`](crate::clock::Clock).
    #[must_use]
    pub fn is_exhausted(&self, trials: u64, fidelity_units: u64, now_millis: u64) -> bool {
        self.max_trials.is_some_and(|limit| trials >= limit)
            || self
                .max_fidelity_units
                .is_some_and(|limit| fidelity_units >= limit)
            || self.deadline_millis.is_some_and(|at| now_millis >= at)
    }
}
