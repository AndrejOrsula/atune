use serde::{Deserialize, Serialize};

/// The values an objective returns, in study-direction order.
///
/// A single-objective study returns one value. A multi-objective study returns
/// one value for each direction.
///
/// ```
/// use atune_core::objective::Outcome;
///
/// let single: Outcome = 0.25.into();
/// assert_eq!(single.values(), [0.25]);
///
/// let multi: Outcome = vec![0.25, 10.0].into();
/// assert_eq!(multi.len(), 2);
/// ```
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Outcome {
    values: Vec<f64>,
}

impl Outcome {
    /// Wraps objective values.
    #[must_use]
    pub const fn new(values: Vec<f64>) -> Self {
        Self { values }
    }

    /// The values, in the study's direction order.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Consumes the outcome, yielding its values.
    #[must_use]
    pub fn into_values(self) -> Vec<f64> {
        self.values
    }

    /// How many objectives were reported.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// `true` if no value was reported at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

impl From<f64> for Outcome {
    fn from(value: f64) -> Self {
        Self::new(vec![value])
    }
}

impl From<Vec<f64>> for Outcome {
    fn from(values: Vec<f64>) -> Self {
        Self::new(values)
    }
}

impl From<&[f64]> for Outcome {
    fn from(values: &[f64]) -> Self {
        Self::new(values.to_vec())
    }
}
