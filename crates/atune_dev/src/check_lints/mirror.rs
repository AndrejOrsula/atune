use super::{ratchet, unsafe_inventory};
use crate::error::{Error, Result};
use crate::generated_doc;
use core::result;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use toml_edit::DocumentMut;

/// The crate whose lint table is a hand-written mirror.
const MIRROR_CRATE: &str = "crates/atune_py/Cargo.toml";

/// The two lint tables, in the order they are reported.
pub(super) const TABLES: [&str; 2] = ["rust", "clippy"];

/// The lints the mirror is *allowed* to state differently, and why.
///
/// Each entry is `(table, lint, workspace value, mirror value)` with both values
/// spelled exactly as they must render. A relaxation that is absent from the
/// mirror, or present with any other value, is as much a failure as an
/// undeclared difference: the point is that every divergence is written down
/// here, where a reviewer sees it.
pub(super) const RELAXATIONS: [Relaxation; 1] = [Relaxation {
    table: "rust",
    lint: "unsafe_code",
    workspace: "\"forbid\"",
    mirror: "\"deny\"",
    reason: "the `PyO3` bridge's documented lifetime and pointer operations (enumerated in \
             `OPERATIONS`), and pyo3's own proc-macro expansion, which a crate-level `forbid` \
             rejects",
}];

/// The source tree the [`OPERATIONS`] inventory covers.
pub(super) const MIRROR_SRC: &str = "crates/atune_py/src";

/// Every hand-written `unsafe` operation the relaxation is there to permit.
///
/// One entry per operation, each carrying the argument that admits it. The
/// inventory is compared by stable AST identity and local `// SAFETY:` text,
/// not by line number, so formatting and movement within a file are free while
/// replacing an operation is not.
///
/// The `Send`/`Sync` impls are on this list for the same reason as the blocks:
/// each is a hand-written promise the compiler is taking on trust, and a promise
/// about a raw pointer shared across threads is not a smaller one than a
/// dereference of it.
pub(super) const OPERATIONS: [Operation; 4] = [
    Operation {
        file: "ownership/borrowed_ctx.rs",
        kind: Kind::Impl,
        what: "unsafe impl Send for BorrowedCtx",
        identity: "impl Send for BorrowedCtx",
        reason: "Python may drop its last reference on another thread; moving the wrapper \
                 neither moves nor reads the referent, and its only cross-thread action is an \
                 atomic liveness flip",
        safety: "the pointer is never dereferenced unless `owner_thread` matches the \
                 current thread. Cross-thread destruction only updates `active` atomically.",
    },
    Operation {
        file: "ownership/borrowed_ctx.rs",
        kind: Kind::Impl,
        what: "unsafe impl Sync for BorrowedCtx",
        identity: "impl Sync for BorrowedCtx",
        reason: "sharing the wrapper cannot create two mutable accesses: the owner-thread check \
                 excludes a second thread and the `entered` guard excludes a second frame",
        safety: "sharing the wrapper cannot create two mutable accesses. Only the unique creating \
                 thread passes the owner check and dereferences the pointer; every other thread \
                 can only observe or clear the atomic liveness flag. That alone bounds it to one \
                 thread but not to one *frame*, so `entered` bounds it to one frame as well — see \
                 the field, and `with_ctx`.",
    },
    Operation {
        file: "ownership/borrowed_ctx.rs",
        kind: Kind::Block,
        what: "BorrowedCtx::with_ctx — `&mut *self.ptr.as_ptr()`",
        identity: "impl BorrowedCtx::with_ctx: &mut *self.ptr.as_ptr()",
        reason: "the owner-thread check, the entry guard and the `active` flag together give the \
                 `&mut` its exclusivity and its lifetime",
        safety: "three conditions hold at this point and together give the `&mut` its \
                 exclusivity. The owner-thread check rejects every other thread, so no second \
                 *thread* can be here. The entry guard rejects this thread re-entering itself, so \
                 no second *frame* can be here. `active` is cleared before the core returns or \
                 drops the stack context this points at, so the referent outlives the borrow. The \
                 pointer came from a live `&mut TrialCtx`, so it is aligned and non-null.",
    },
    Operation {
        file: "ownership/borrowed_ctx.rs",
        kind: Kind::Block,
        what: "erase_ctx_lifetime — `transmute::<TrialCtx<'_>, TrialCtx<'static>>`",
        identity: "erase_ctx_lifetime: mem::transmute::<TrialCtx<'_>, TrialCtx<'static>>(ctx)",
        reason: "`ParkedTrial` in `ownership/parked.rs` stores the context in `slot` before the \
                 `finalizer` `Arc` owning the core study it borrows, so the slot is dropped first",
        safety: "`ParkedTrial::try_new` stores the returned context in a field that is dropped \
                 before `OwnerFinalizer::study`, which owns the core study \
                 borrowed by this context. The owner state is itself held by every live `Trial` and \
                 by the `Study`'s parked slot, so neither can outlive the borrowed core.",
    },
];

/// The kinds of hand-written `unsafe` the inventory distinguishes.
///
/// Separate kinds rather than one total, because the failure message is the
/// point: "a new `unsafe impl` appeared in `ownership/borrowed_ctx.rs`" sends a reviewer
/// to a different question than "a new `unsafe` block appeared" does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Kind {
    /// An `unsafe { … }` expression.
    Block,
    /// An `unsafe impl` of an unsafe trait.
    Impl,
    /// An `unsafe fn` declaration.
    Fn,
    /// An `unsafe trait` declaration.
    Trait,
    /// An `unsafe extern` block.
    Extern,
}

impl Kind {
    /// The phrase used in every message about this kind.
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Block => "`unsafe` block",
            Self::Impl => "`unsafe impl`",
            Self::Fn => "`unsafe fn`",
            Self::Trait => "`unsafe trait`",
            Self::Extern => "`unsafe extern` block",
        }
    }
}

/// One recorded, hand-written `unsafe` operation.
pub(super) struct Operation {
    /// The source file, relative to [`MIRROR_SRC`].
    pub(super) file: &'static str,
    /// What kind of operation it is.
    pub(super) kind: Kind,
    /// The item or expression, for the failure message.
    pub(super) what: &'static str,
    /// Stable AST-derived identity, independent of line numbers and spacing.
    pub(super) identity: &'static str,
    /// Why it is admitted.
    pub(super) reason: &'static str,
    /// The local `// SAFETY:` rationale, normalized before comparison.
    pub(super) safety: &'static str,
}

/// One recorded, deliberate difference between the workspace table and the
/// mirror.
pub(super) struct Relaxation {
    /// Which of [`TABLES`] the lint lives in.
    table: &'static str,
    /// The lint's key.
    lint: &'static str,
    /// The value the workspace must state, rendered.
    workspace: &'static str,
    /// The value the mirror must state, rendered.
    mirror: &'static str,
    /// Why the divergence exists, printed in every failure that touches it.
    reason: &'static str,
}

/// Runs the check.
///
/// # Errors
///
/// One [`Error::Unclassifiable`] per drifted lint, plus [`Error::Io`] if either
/// manifest cannot be read and [`Error::Unclassifiable`] if either cannot be
/// parsed or is missing a table this check is about.
pub(crate) fn run() -> result::Result<(), Vec<Error>> {
    let root = generated_doc::repo_root();
    let workspace_path = root.join("Cargo.toml");
    let mirror_path = root.join(MIRROR_CRATE);

    let workspace = match document(&workspace_path) {
        Ok(document) => document,
        Err(error) => return Err(vec![error]),
    };
    let mirror = match document(&mirror_path) {
        Ok(document) => document,
        Err(error) => return Err(vec![error]),
    };

    let mut failures: Vec<Error> = Vec::new();
    let mirrored = compare_tables(
        &workspace,
        &mirror,
        &workspace_path,
        &mirror_path,
        &mut failures,
    );

    // The second half. Run even when the table has drifted: the two answer
    // different questions, and a reviewer looking at one wants the other.
    check_inventory(root, &mut failures);

    if failures.is_empty() {
        // Printed, like every other command's summary, because a check that says
        // nothing on success is indistinguishable from one that found no table
        // to look at.
        println!(
            "{mirrored} workspace lint(s) mirrored by {MIRROR_CRATE}, \
             {} recorded relaxation(s), {} recorded `unsafe` operation(s) in {MIRROR_SRC}",
            RELAXATIONS.len(),
            OPERATIONS.len()
        );
        Ok(())
    } else {
        Err(failures)
    }
}

fn compare_tables(
    workspace: &DocumentMut,
    mirror: &DocumentMut,
    workspace_path: &Path,
    mirror_path: &Path,
    failures: &mut Vec<Error>,
) -> usize {
    let mut mirrored = 0_usize;
    for table in TABLES {
        // The workspace side is nested one level deeper (`[workspace.lints.x]`
        // against the crate's `[lints.x]`), which is the whole reason the two
        // cannot simply be the same table.
        let expected = match lints(workspace, &["workspace", "lints", table], workspace_path) {
            Ok(lints) => lints,
            Err(error) => {
                failures.push(error);
                continue;
            }
        };
        let actual = match lints(mirror, &["lints", table], mirror_path) {
            Ok(lints) => lints,
            Err(error) => {
                failures.push(error);
                continue;
            }
        };
        mirrored += expected.len();
        failures.extend(compare(table, &expected, &actual));
    }
    mirrored
}

fn check_inventory(root: &Path, failures: &mut Vec<Error>) {
    match unsafe_inventory::inventory(&root.join(MIRROR_SRC)) {
        Ok(found) => failures.extend(unsafe_inventory::compare_operations(&found)),
        Err(error) => failures.push(error),
    }

    match ratchet::check_tree(&root.join("crates")) {
        Ok(Some(note)) => println!("{note}"),
        Ok(None) => {}
        Err(errors) => failures.extend(errors),
    }
}

/// Reads and parses a manifest.
fn document(path: &Path) -> Result<DocumentMut> {
    let text = fs::read_to_string(path).map_err(|source| Error::io(path, source))?;
    text.parse::<DocumentMut>().map_err(|err| {
        Error::unclassifiable(
            "check-lints",
            format!("{}: not valid TOML: {err}", display(path)),
        )
    })
}

/// Extracts one lint table as `lint -> rendered value`.
pub(super) fn lints(
    document: &DocumentMut,
    path: &[&str],
    manifest: &Path,
) -> Result<BTreeMap<String, String>> {
    let mut item = document.as_item();
    for segment in path {
        item = item.get(segment).ok_or_else(|| {
            Error::unclassifiable(
                "check-lints",
                format!(
                    "{}: no `[{}]` table\n\
                     hint: this check exists because that table is mirrored by hand; a \
                     rename has to be made in both manifests at once",
                    display(manifest),
                    path.join(".")
                ),
            )
        })?;
    }
    let table = item.as_table_like().ok_or_else(|| {
        Error::unclassifiable(
            "check-lints",
            format!(
                "{}: `[{}]` is not a table",
                display(manifest),
                path.join(".")
            ),
        )
    })?;
    Ok(table
        .iter()
        // `Item`'s `Display` renders a value with its original decoration
        // (spaces, and the comments a manifest of this repository is full of).
        // Trimming is what makes `unsafe_code = "forbid"` and a commented
        // `unsafe_code = "forbid"` compare equal, which they should: a comment
        // is not a lint level.
        .map(|(lint, value)| (lint.to_owned(), value.to_string().trim().to_owned()))
        .collect())
}

/// Compares one table, returning a failure per drifted lint.
pub(super) fn compare(
    table: &str,
    expected: &BTreeMap<String, String>,
    actual: &BTreeMap<String, String>,
) -> Vec<Error> {
    let mut failures = Vec::new();
    for (lint, want) in expected {
        let relaxation = RELAXATIONS
            .iter()
            .find(|entry| entry.table == table && entry.lint == lint);
        let Some(have) = actual.get(lint) else {
            // A *relaxed* lint that is absent needs its own message. The general
            // one ends "copy the line across", and for the one lint that must
            // not be copied verbatim that is precisely the wrong instruction.
            failures
                .push(relaxation.map_or_else(|| missing(table, lint, want), missing_relaxation));
            continue;
        };
        match relaxation {
            None if have == want => {}
            None => failures.push(diverged(table, lint, want, have)),
            Some(entry) => failures.extend(check_relaxation(entry, want, have)),
        }
    }
    for lint in actual.keys() {
        if !expected.contains_key(lint) {
            failures.push(Error::unclassifiable(
                "check-lints",
                format!(
                    "`{MIRROR_CRATE}` states `[lints.{table}] {lint}`, which \
                     `[workspace.lints.{table}]` does not\n\
                     hint: the table is a mirror, so an extra lint here is invisible to every \
                     other crate\n\
                     hint: add it to the workspace table, or move it to a `#![…]` attribute in \
                     the crate if it is meant to be local"
                ),
            ));
        }
    }
    failures
}

/// The failure for a workspace lint the mirror never gained.
fn missing(table: &str, lint: &str, want: &str) -> Error {
    Error::unclassifiable(
        "check-lints",
        format!(
            "`{MIRROR_CRATE}` is missing `[lints.{table}] {lint} = {want}`\n\
             hint: `atune_py` cannot write `[lints] workspace = true` (it would re-impose \
             `unsafe_code = \"forbid\"`), so every workspace lint has to be copied into it \
             by hand\n\
             hint: copy the line across, and this check goes green"
        ),
    )
}

/// The failure for a *relaxed* lint that the mirror does not state at all.
///
/// Absent is not the same as relaxed. A mirror with no `unsafe_code` line
/// inherits nothing — there is no table to inherit from — so the crate would
/// build with the lint simply off, which is looser than either side intended.
fn missing_relaxation(entry: &Relaxation) -> Error {
    Error::unclassifiable(
        "check-lints",
        format!(
            "`{MIRROR_CRATE}` does not state `[lints.{}] {}` at all\n\
             expected: {} (the workspace states {})\n\
             the relaxation exists for: {}\n\
             hint: do NOT copy the workspace value here — this is the one lint that must \
             differ, and omitting it turns the lint off rather than relaxing it",
            entry.table, entry.lint, entry.mirror, entry.workspace, entry.reason
        ),
    )
}

/// The failure for two tables that state the same lint differently.
fn diverged(table: &str, lint: &str, want: &str, have: &str) -> Error {
    Error::unclassifiable(
        "check-lints",
        format!(
            "`[lints.{table}] {lint}` has drifted\n\
             workspace: {want}\n\
             {MIRROR_CRATE}: {have}\n\
             hint: make them match, or — if the difference is deliberate — add it to \
             `RELAXATIONS` in `crates/atune_dev/src/check_lints/mirror.rs` with the reason"
        ),
    )
}

/// The failures for a recorded relaxation that is no longer what was recorded.
fn check_relaxation(entry: &Relaxation, want: &str, have: &str) -> Vec<Error> {
    let mut failures = Vec::new();
    if want != entry.workspace {
        failures.push(Error::unclassifiable(
            "check-lints",
            format!(
                "`[workspace.lints.{}] {}` is {want}, but the recorded relaxation expects \
                 {}\n\
                 the relaxation exists for: {}\n\
                 hint: the workspace side of a recorded divergence changed; update \
                 `RELAXATIONS` in `crates/atune_dev/src/check_lints/mirror.rs` and re-read whether \
                 the relaxation still says what it meant",
                entry.table, entry.lint, entry.workspace, entry.reason
            ),
        ));
    }
    if have != entry.mirror {
        failures.push(Error::unclassifiable(
            "check-lints",
            format!(
                "`{MIRROR_CRATE}` states `[lints.{}] {} = {have}`, but the recorded \
                 relaxation is {}\n\
                 the relaxation exists for: {}\n\
                 hint: this is the one lint the mirror may state differently, and it may \
                 only state it *this* way",
                entry.table, entry.lint, entry.mirror, entry.reason
            ),
        ));
    }
    failures
}

/// Renders a path relative to the repository root where possible.
pub(super) fn display(path: &Path) -> String {
    path.strip_prefix(generated_doc::repo_root())
        .unwrap_or(path)
        .display()
        .to_string()
}
