//! Safe, staged publication for file outputs.
//!
//! An [`OutputPlan`] validates every destination before a caller creates an
//! artifact. A [`StagedOutput`] then writes the complete artifact to an
//! exclusively-created temporary file in the destination directory and
//! publishes it only after source and destination identities are checked
//! again. This keeps generic exporters from replacing a study file or one of
//! its fixed sidecars by accident.
//!
//! Existing-output access retention includes [`std::fs::Permissions`] plus the
//! supported platform access metadata: Unix owner/group and mode, Linux POSIX
//! access ACLs, macOS extended ACLs, and Windows owner/group/DACL protection.
//! On a target that is neither Unix nor Windows only the portable
//! [`std::fs::Permissions`] (the read-only bit) is retained. Arbitrary xattrs,
//! audit SACLs, mandatory labels, alternate streams, and hostile-directory
//! races remain outside this contract.

mod access;
mod output_plan;
mod path;
mod staged_output;
mod types;

pub use types::{OutputPlan, StagedOutput};

#[cfg(test)]
mod tests;
