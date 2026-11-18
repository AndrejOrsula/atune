//! The objective sense, [`Direction`].
//!
//! A crate-private leaf: it imports nothing from this crate, so the seams and
//! the domain modules (`pareto`, `space`, `seed_protocol`, `online`) can name
//! the direction without importing `study`. The public path is
//! unchanged: `study::Direction` re-exports it.

use core::fmt;
use core::fmt::{Display, Formatter};
use serde::{Deserialize, Serialize};

/// Which way is better for one objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Direction {
    /// Smaller is better.
    Minimize,
    /// Larger is better.
    Maximize,
}

impl Direction {
    /// The stable lowercase spelling: `"minimize"` or `"maximize"`.
    ///
    /// Storage text columns, the Python API, and the CLI reports all use this
    /// spelling, so it is written out here rather than derived from `Debug`:
    /// a change to an unrelated derive must not be able to rewrite it.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Minimize => "minimize",
            Self::Maximize => "maximize",
        }
    }

    /// `true` if `candidate` is strictly better than `incumbent`.
    ///
    /// NaN is never better than anything, and nothing is better than NaN —
    /// a NaN objective cannot silently win a comparison.
    #[must_use]
    pub fn is_better(self, candidate: f64, incumbent: f64) -> bool {
        if candidate.is_nan() || incumbent.is_nan() {
            return false;
        }
        match self {
            Self::Minimize => candidate < incumbent,
            Self::Maximize => candidate > incumbent,
        }
    }

    /// The value that any real objective beats.
    #[must_use]
    pub const fn worst_value(self) -> f64 {
        match self {
            Self::Minimize => f64::INFINITY,
            Self::Maximize => f64::NEG_INFINITY,
        }
    }
}

/// Writes [`as_str`](Direction::as_str).
impl Display for Direction {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}
