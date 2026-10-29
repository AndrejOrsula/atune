//! Error construction shared by API-link registry readers.

use crate::error::Error;

/// This generator's name, for fail-closed error messages.
const GENERATOR: &str = "api-links";

/// Wraps a message as this generator's fail-closed error.
pub(super) fn unclassifiable(detail: String) -> Error {
    Error::unclassifiable(GENERATOR, detail)
}
