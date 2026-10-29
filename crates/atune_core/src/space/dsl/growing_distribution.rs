use crate::space::{Distribution, Open};

/// A parsed distribution and its optional growth declaration.
#[must_use]
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GrowingDistribution {
    /// The parsed parameter distribution.
    pub distribution: Distribution,
    /// The optional growth declaration.
    pub open: Option<Open>,
}
