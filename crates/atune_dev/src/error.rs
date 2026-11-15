//! The tool's error type.
//!
//! Every generator is fail-closed: an input it cannot classify is an `Err`, in
//! *every* mode, so a page can never degrade to a plausible-looking guess. The
//! variants below are the shapes that "cannot classify" actually takes.

use core::result;
use std::io;
use std::path::PathBuf;

/// The tool's result alias.
pub type Result<T> = result::Result<T, Error>;

/// Everything the generators can fail with.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A file could not be read or written.
    #[error("{path}: {source}")]
    Io {
        /// The path, relative to the repository root where possible.
        path: PathBuf,
        /// The underlying filesystem error.
        #[source]
        source: io::Error,
    },

    /// A page is missing one of its auto-generated pragmas, or carries it twice.
    ///
    /// The generator writes only *between* the pragmas, so a page whose framing
    /// does not delimit a region has no place for the output and is an error
    /// rather than an opportunity to append one.
    #[error(
        "{path}: {detail}\n\
         hint: the page must carry exactly one\n\
         hint:   <!-- Begin auto-generated {label} -->\n\
         hint: line and exactly one\n\
         hint:   <!-- End auto-generated {label} -->\n\
         hint: line, each on its own line; everything outside them is yours to write"
    )]
    Pragma {
        /// The page, relative to the repository root.
        path: PathBuf,
        /// The pragma label the generator looked for.
        label: String,
        /// What was wrong.
        detail: String,
    },

    /// A page on disk does not match what the generator would write.
    ///
    /// This is `--mode check`'s only failure, and the message names the file,
    /// the first differing line and both versions of it.
    #[error(
        "{path}: out of date at line {line}\n\
         expected: {expected}\n\
         actual:   {actual}\n\
         hint: run `cargo dev generate-all --mode write` and commit the result"
    )]
    Drift {
        /// The page, relative to the repository root.
        path: PathBuf,
        /// The 1-based line number of the first difference.
        line: usize,
        /// The line the generator would write.
        expected: String,
        /// The line that is on disk.
        actual: String,
    },

    /// A generator could not determine the truth about its input.
    ///
    /// The fail-closed variant: an unparsable manifest, an enum variant whose
    /// message the generator cannot read, a value it has no rule for. It never
    /// degrades to a placeholder.
    #[error("{generator}: {detail}")]
    Unclassifiable {
        /// Which generator refused.
        generator: &'static str,
        /// What it could not classify, and what to do about it.
        detail: String,
    },

    /// `examples/parity.toml` does not describe the examples that exist.
    ///
    /// Every rejection of the grammar lands here: a duplicate `name`, a file that
    /// is named but absent, a `params-only` entry missing its `tolerance` or
    /// `reason`, an `unpaired` entry with no `reason`, and — the rule that makes
    /// silent exclusion impossible — an example file that appears in no entry at
    /// all.
    #[error("{path}: {detail}")]
    Manifest {
        /// The manifest, relative to the repository root.
        path: PathBuf,
        /// What is wrong, and what to write instead.
        detail: String,
    },

    /// One arm of a parity pair could not be run, or printed no parity block.
    ///
    /// Kept separate from [`Error::Parity`] because the two mean different
    /// things: this is "the example did not produce a comparable answer", which
    /// is a broken example (or a missing wheel), while a mismatch is two working
    /// examples that disagree.
    #[error("{origin}: {detail}")]
    Arm {
        /// Which arm, spelled as the command that runs it.
        origin: String,
        /// What went wrong, and what to do about it.
        detail: String,
    },

    /// Two parity blocks disagree on a field.
    ///
    /// Boxed because it is by far the largest variant — seven owned strings — and
    /// an unboxed one makes every `Result` in this crate wide enough to trip
    /// `clippy::result_large_err` on functions that can never return it.
    #[error(transparent)]
    Parity(Box<ParityMismatch>),
}

/// Two parity blocks disagreeing on a field.
///
/// The message carries the pair, the first differing key and **both values with
/// their bits** — a diff that shows two identical-looking decimals and no bits is
/// the failure mode that wastes an afternoon.
#[derive(Debug, thiserror::Error)]
#[error(
    "parity pair `{pair}`: {left_label} and {right_label} disagree on `{key}`\n\
     {left_label}:  {left}\n\
     {right_label}:  {right}\n\
     hint: {hint}"
)]
pub struct ParityMismatch {
    /// The pair's `name` in `examples/parity.toml`.
    pub pair: String,
    /// The first key the two blocks disagree on, in printed order.
    pub key: String,
    /// What the left-hand side is, e.g. `the Rust arm`.
    pub left_label: String,
    /// The left-hand value, rendered with its bits when it is a float.
    pub left: String,
    /// What the right-hand side is, e.g. `the Python arm`.
    pub right_label: String,
    /// The right-hand value, rendered with its bits when it is a float.
    pub right: String,
    /// What to do about it.
    pub hint: String,
}

impl Error {
    /// Wraps a filesystem error with the path it happened on.
    pub fn io(path: impl Into<PathBuf>, source: io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }

    /// Reports an input a generator has no rule for.
    pub fn unclassifiable(generator: &'static str, detail: impl Into<String>) -> Self {
        Self::Unclassifiable {
            generator,
            detail: detail.into(),
        }
    }

    /// Reports a manifest that does not describe the examples on disk.
    pub fn manifest(path: impl Into<PathBuf>, detail: impl Into<String>) -> Self {
        Self::Manifest {
            path: path.into(),
            detail: detail.into(),
        }
    }

    /// Reports an arm that did not produce a comparable answer.
    pub fn arm(origin: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::Arm {
            origin: origin.into(),
            detail: detail.into(),
        }
    }
}
