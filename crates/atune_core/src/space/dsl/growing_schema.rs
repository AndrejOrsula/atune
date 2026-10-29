use crate::space::{SpacePolicy, SpaceSchema};

/// A parsed search-space schema and its growth policy.
#[must_use]
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GrowingSchema {
    /// The ordered parsed search space.
    pub schema: SpaceSchema,
    /// Growth declarations for parameters that declared themselves open.
    pub policy: SpacePolicy,
}
