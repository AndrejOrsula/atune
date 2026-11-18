use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};

/// How a [`Decision::Restart`](crate::scheduler::Decision::Restart) child begins.
///
/// atune never touches learner state: the mode travels to the objective
/// through [`TrialCtx::restart`](crate::objective::TrialCtx::restart) (and, for a
/// subprocess trial, the `ATUNE_RESTART_*` environment variables), and the
/// objective applies it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RestartMode {
    /// Re-initialize from scratch with the donor's (mutated) configuration and
    /// no checkpoint.
    Fresh,
    /// Load the donor's checkpoint, then shrink its weights toward zero by
    /// `shrink` and add noise of scale `noise` (Ash & Adams' shrink-and-perturb).
    ShrinkPerturb {
        /// The multiplicative factor applied to the inherited weights, in
        /// `(0, 1]`.
        shrink: f64,
        /// The scale of the added noise; finite and non-negative.
        noise: f64,
    },
}

impl RestartMode {
    /// A validated [`RestartMode::ShrinkPerturb`].
    ///
    /// # Errors
    ///
    /// As [`validate`](RestartMode::validate).
    pub fn try_new_with_shrink_perturb(shrink: f64, noise: f64) -> Result<Self> {
        let mode = Self::ShrinkPerturb { shrink, noise };
        mode.validate()?;
        Ok(mode)
    }

    /// Checks the mode's parameters.
    ///
    /// # Errors
    ///
    /// [`Error::Scheduler`] if `shrink` is not in `(0, 1]` or `noise` is not
    /// finite and non-negative.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Fresh => Ok(()),
            Self::ShrinkPerturb { shrink, noise } => {
                if !(shrink > 0.0 && shrink <= 1.0) {
                    return Err(Error::Scheduler(format!(
                        "a shrink-and-perturb restart needs shrink in (0, 1], got {shrink}"
                    )));
                }
                if !(noise.is_finite() && noise >= 0.0) {
                    return Err(Error::Scheduler(format!(
                        "a shrink-and-perturb restart needs finite, non-negative noise, got \
                         {noise}"
                    )));
                }
                Ok(())
            }
        }
    }

    /// `true` for a mode whose child starts from the donor's checkpoint.
    #[must_use]
    pub const fn inherits_checkpoint(&self) -> bool {
        matches!(self, Self::ShrinkPerturb { .. })
    }

    /// The mode's stable name: `"fresh"` or `"shrink_perturb"`.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Fresh => "fresh",
            Self::ShrinkPerturb { .. } => "shrink_perturb",
        }
    }
}
