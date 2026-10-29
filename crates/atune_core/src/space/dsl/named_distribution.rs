use crate::space::Distribution;

/// A parameter name and the distribution parsed for it.
#[must_use]
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct NamedDistribution {
    /// The parameter's name.
    pub name: String,
    /// The parsed parameter distribution.
    pub distribution: Distribution,
}
