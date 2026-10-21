//! `cargo dev check-lints` — the one crate that cannot inherit the workspace
//! lints still enforces every one of them.
//!
//! # Why this command exists
//!
//! The workspace forbids `unsafe` everywhere, and `atune_py` is the single
//! documented relaxation: its `PyO3` bridge needs the hand-written lifetime and
//! pointer operations enumerated in [`OPERATIONS`], and pyo3's own proc-macros
//! expand to `unsafe` that a crate-level `forbid`
//! rejects. `[lints] workspace = true` would re-impose `forbid` and cannot be
//! relaxed afterwards, so `atune_py` cannot inherit the table at all. It
//! therefore *copies* it, with the single change `unsafe_code = "forbid" →
//! "deny"`.
//!
//! A copy holds only until somebody edits the original. Add a lint to
//! `[workspace.lints]` and nine crates gain it while the tenth silently does
//! not — and the tenth is the one crate in the workspace that writes `unsafe`.
//! That is exactly the failure this repository gates everywhere else: a
//! generated page that drifts from its source is a red build (`generate-all
//! --mode check`), and a hand-copied lint table is the same shape of claim with
//! none of the same protection.
//!
//! # What is checked
//!
//! For each of `[lints.rust]` and `[lints.clippy]`, the mirror must carry
//! **exactly** the workspace's keys, with the same values, except for the keys
//! named in [`RELAXATIONS`] — each of which must be present, must differ, and
//! must differ in the recorded direction. So all four ways the mirror can rot
//! are failures:
//!
//! - a workspace lint the mirror never gained,
//! - a mirror lint the workspace does not have (a private tightening is fine to
//!   want, but it belongs in the crate's own `#![…]` attributes rather than in a
//!   table that claims to be a mirror),
//! - a level or priority that has drifted apart,
//! - a relaxation that was quietly widened, narrowed, or removed.
//!
//! Values are compared by their rendered TOML, so `"warn"` and
//! `{ level = "warn", priority = -1 }` are correctly *different*: a priority is
//! load-bearing for a lint group and copying one without the other is precisely
//! the drift worth catching.
//!
//! # The second half: what the relaxation actually bought
//!
//! Mirroring the table correctly still leaves the relaxation itself unbounded,
//! because `deny` is not `forbid`. `forbid` cannot be overridden from inside the
//! crate; `deny` can, by an `#[allow(unsafe_code)]` on any item — which is
//! exactly how `atune_py`'s existing operations are written. So the manifest
//! says "this crate may contain `unsafe`" and nothing at all says *how much*.
//! The design's claim is much narrower than that: a small, enumerated set of
//! operations, each with an argument attached to it.
//!
//! [`OPERATIONS`] is that enumeration, and the second half of this command
//! holds the tree to it. Every hand-written `unsafe` in `crates/atune_py/src` is
//! found by parsing the sources — `unsafe` blocks, `unsafe impl`s, `unsafe fn`s,
//! `unsafe trait`s and `unsafe extern` blocks — and its stable AST identity must
//! match the record. The four admitted operations also need their local
//! `// SAFETY:` rationale; neither check depends on line numbers. A new
//! `unsafe` block is then a red gate that names the changed operation, not a
//! line in a diff nobody was looking at.
//!
//! An inner `#![allow(unsafe_code)]` is rejected outright wherever it appears.
//! Its whole effect is to turn the `deny` off for a *whole module or crate*
//! rather than for one reviewed operation, which is the one shape of override
//! that has no legitimate use here.
//!
//! # What it does not check
//!
//! That the relaxation is *sound* — that stays a matter for review and for the
//! comments in `crates/atune_py/Cargo.toml` and `ownership.rs`. This command
//! checks that each local rationale is the one recorded for its AST identity;
//! it does not attempt to prove the argument. The mirror is likewise the
//! workspace table plus the relaxations written down, so a new relaxation is a
//! deliberate edit to [`RELAXATIONS`] and shows up in a diff as one.
//!
//! Nor does it see `unsafe` produced by a *macro expansion*: the source parse
//! stops at the macro invocation, so `pyo3::append_to_inittab!`'s own `unsafe`
//! block is invisible here — correctly, since the point of the inventory is the
//! `unsafe` this repository writes and has to justify, not the `unsafe` a
//! dependency's macro expands to. The consequence is that hiding an operation
//! inside a `macro_rules!` would evade the count; that is a reviewable edit of a
//! different and more visible kind.

//! The source tree also has a suppression ratchet: the counts of `#[expect]`
//! attributes, wherever they sit (on items, statements, expressions, fields or
//! parameters), and of `#[expect(clippy::too_many_lines)]` among them, overall
//! and outside tests, cannot exceed their recorded ceilings. Those ceilings
//! only go down; when a count drops, lower the corresponding constant.

mod ratchet;
mod unsafe_inventory;

use crate::error::{Error, Result};
use crate::generated_doc::repo_root;
use std::collections::BTreeMap;
use std::path::Path;
use toml_edit::DocumentMut;
use unsafe_inventory::{compare_operations, inventory};

/// The crate whose lint table is a hand-written mirror.
const MIRROR_CRATE: &str = "crates/atune_py/Cargo.toml";

/// The two lint tables, in the order they are reported.
const TABLES: [&str; 2] = ["rust", "clippy"];

/// The lints the mirror is *allowed* to state differently, and why.
///
/// Each entry is `(table, lint, workspace value, mirror value)` with both values
/// spelled exactly as they must render. A relaxation that is absent from the
/// mirror, or present with any other value, is as much a failure as an
/// undeclared difference: the point is that every divergence is written down
/// here, where a reviewer sees it.
const RELAXATIONS: [Relaxation; 1] = [Relaxation {
    table: "rust",
    lint: "unsafe_code",
    workspace: "\"forbid\"",
    mirror: "\"deny\"",
    reason: "the `PyO3` bridge's documented lifetime and pointer operations (enumerated in \
             `OPERATIONS`), and pyo3's own proc-macro expansion, which a crate-level `forbid` \
             rejects",
}];

/// The source tree the [`OPERATIONS`] inventory covers.
const MIRROR_SRC: &str = "crates/atune_py/src";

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
const OPERATIONS: [Operation; 4] = [
    Operation {
        file: "ownership.rs",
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
        file: "ownership.rs",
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
        file: "ownership.rs",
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
        file: "ownership.rs",
        kind: Kind::Block,
        what: "erase_ctx_lifetime — `transmute::<TrialCtx<'_>, TrialCtx<'static>>`",
        identity: "erase_ctx_lifetime: core::mem::transmute::<TrialCtx<'_>, TrialCtx<'static>>(ctx)",
        reason: "`ParkedTrial` declares the context before the `Arc` owning the core study it \
                 borrows, so the borrow is destroyed first (field drop order)",
        safety: "`ParkedTrial::new` stores the returned context in a field that is dropped before \
                 `OwnerFinalizer::study`, which owns the core study borrowed by this context. The \
                 owner state is itself held by every live `Trial` and by the `Study`'s parked slot, \
                 so neither can outlive the borrowed core.",
    },
];

/// The kinds of hand-written `unsafe` the inventory distinguishes.
///
/// Separate kinds rather than one total, because the failure message is the
/// point: "a new `unsafe impl` appeared in `ownership.rs`" sends a reviewer to a
/// different question than "a new `unsafe` block appeared" does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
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
    fn label(self) -> &'static str {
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
struct Operation {
    /// The source file, relative to [`MIRROR_SRC`].
    file: &'static str,
    /// What kind of operation it is.
    kind: Kind,
    /// The item or expression, for the failure message.
    what: &'static str,
    /// Stable AST-derived identity, independent of line numbers and spacing.
    identity: &'static str,
    /// Why it is admitted.
    reason: &'static str,
    /// The local `// SAFETY:` rationale, normalized before comparison.
    safety: &'static str,
}

/// One recorded, deliberate difference between the workspace table and the
/// mirror.
struct Relaxation {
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
pub fn run() -> core::result::Result<(), Vec<Error>> {
    let root = repo_root();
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
    let mut mirrored = 0_usize;
    for table in TABLES {
        // The workspace side is nested one level deeper (`[workspace.lints.x]`
        // against the crate's `[lints.x]`), which is the whole reason the two
        // cannot simply be the same table.
        let expected = match lints(&workspace, &["workspace", "lints", table], &workspace_path) {
            Ok(lints) => lints,
            Err(error) => {
                failures.push(error);
                continue;
            }
        };
        let actual = match lints(&mirror, &["lints", table], &mirror_path) {
            Ok(lints) => lints,
            Err(error) => {
                failures.push(error);
                continue;
            }
        };
        mirrored += expected.len();
        failures.extend(compare(table, &expected, &actual));
    }

    // The second half. Run even when the table has drifted: the two answer
    // different questions, and a reviewer looking at one wants the other.
    match inventory(&root.join(MIRROR_SRC)) {
        Ok(found) => failures.extend(compare_operations(&found)),
        Err(error) => failures.push(error),
    }

    match ratchet::check_tree(&root.join("crates")) {
        Ok(Some(note)) => println!("{note}"),
        Ok(None) => {}
        Err(errors) => failures.extend(errors),
    }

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

/// Reads and parses a manifest.
fn document(path: &Path) -> Result<DocumentMut> {
    let text = std::fs::read_to_string(path).map_err(|source| Error::io(path, source))?;
    text.parse::<DocumentMut>().map_err(|err| {
        Error::unclassifiable(
            "check-lints",
            format!("{}: not valid TOML: {err}", display(path)),
        )
    })
}

/// Extracts one lint table as `lint -> rendered value`.
fn lints(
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
fn compare(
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
             `RELAXATIONS` in `crates/atune_dev/src/check_lints.rs` with the reason"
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
                 `RELAXATIONS` in `crates/atune_dev/src/check_lints.rs` and re-read whether \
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
fn display(path: &Path) -> String {
    path.strip_prefix(repo_root())
        .unwrap_or(path)
        .display()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::{TABLES, compare, lints};
    use std::collections::BTreeMap;
    use toml_edit::DocumentMut;

    fn table(toml: &str, path: &[&str]) -> BTreeMap<String, String> {
        let document: DocumentMut = toml.parse().unwrap();
        lints(&document, path, std::path::Path::new("test")).unwrap()
    }

    #[test]
    fn the_repository_itself_passes() {
        // The check's own subject, so a failure here is the real gate firing
        // rather than a fixture problem.
        super::run().expect("the workspace and the mirror agree");
    }

    #[test]
    fn a_lint_added_only_to_the_workspace_is_reported() {
        let expected = table(
            "[workspace.lints.clippy]\npedantic = \"warn\"\ndbg_macro = \"warn\"\n",
            &["workspace", "lints", "clippy"],
        );
        let actual = table(
            "[lints.clippy]\npedantic = \"warn\"\n",
            &["lints", "clippy"],
        );
        let failures = compare("clippy", &expected, &actual);
        assert_eq!(failures.len(), 1, "one lint is missing, so one failure");
        assert!(
            failures[0].to_string().contains("dbg_macro"),
            "the failure names the lint that was not copied: {}",
            failures[0]
        );
    }

    #[test]
    fn a_lint_present_only_in_the_mirror_is_reported() {
        let expected = table(
            "[workspace.lints.clippy]\npedantic = \"warn\"\n",
            &["workspace", "lints", "clippy"],
        );
        let actual = table(
            "[lints.clippy]\npedantic = \"warn\"\ndbg_macro = \"warn\"\n",
            &["lints", "clippy"],
        );
        let failures = compare("clippy", &expected, &actual);
        assert_eq!(failures.len(), 1, "one extra lint, so one failure");
        assert!(
            failures[0].to_string().contains("which `[workspace.lints"),
            "the failure says the workspace does not have it: {}",
            failures[0]
        );
    }

    #[test]
    fn a_dropped_priority_is_a_divergence_rather_than_a_match() {
        // The case a naive level-only comparison would miss: a lint group
        // without its negative priority stops yielding to the specific lints
        // that follow it.
        let expected = table(
            "[workspace.lints.clippy]\npedantic = { level = \"warn\", priority = -1 }\n",
            &["workspace", "lints", "clippy"],
        );
        let actual = table(
            "[lints.clippy]\npedantic = \"warn\"\n",
            &["lints", "clippy"],
        );
        let failures = compare("clippy", &expected, &actual);
        assert_eq!(failures.len(), 1, "the value differs, so one failure");
        assert!(
            failures[0].to_string().contains("has drifted"),
            "reported as drift: {}",
            failures[0]
        );
    }

    #[test]
    fn a_comment_on_a_lint_is_not_a_difference() {
        // Both manifests carry comments on these keys. A renderer that kept
        // them would make every commented lint look drifted.
        let expected = table(
            "[workspace.lints.rust]\n# why\nmissing_docs = \"warn\"\n",
            &["workspace", "lints", "rust"],
        );
        let actual = table(
            "[lints.rust]\nmissing_docs = \"warn\"\n",
            &["lints", "rust"],
        );
        assert!(
            compare("rust", &expected, &actual).is_empty(),
            "a comment is not a lint level"
        );
    }

    #[test]
    fn a_relaxed_lint_that_is_absent_is_not_told_to_copy_the_workspace_value() {
        // The general "missing" message ends "copy the line across". For
        // `unsafe_code` that instruction would re-impose `forbid` on the one
        // crate that cannot build under it — a message that turns a red gate
        // into a wasted afternoon.
        let expected = table(
            "[workspace.lints.rust]\nunsafe_code = \"forbid\"\n",
            &["workspace", "lints", "rust"],
        );
        let actual = table(
            "[lints.rust]\nmissing_docs = \"warn\"\n",
            &["lints", "rust"],
        );
        let failures = compare("rust", &expected, &actual);
        let absent = failures
            .iter()
            .map(ToString::to_string)
            .find(|text| text.contains("unsafe_code"))
            .expect("the absent relaxation is reported");
        assert!(
            absent.contains("do NOT copy the workspace value here"),
            "and it says the opposite of the general hint: {absent}"
        );
        assert!(
            !absent.contains("copy the line across"),
            "the general hint must not also appear: {absent}"
        );
    }

    #[test]
    fn the_recorded_relaxation_must_still_be_a_relaxation() {
        // `unsafe_code` is the one lint allowed to differ — but only in the
        // recorded direction. Mirroring `forbid` back is as much a failure as
        // widening it to `allow`, because either way the record has stopped
        // describing the tree.
        let expected = table(
            "[workspace.lints.rust]\nunsafe_code = \"forbid\"\n",
            &["workspace", "lints", "rust"],
        );
        for wrong in ["\"forbid\"", "\"allow\"", "\"warn\""] {
            let actual = table(
                &format!("[lints.rust]\nunsafe_code = {wrong}\n"),
                &["lints", "rust"],
            );
            let failures = compare("rust", &expected, &actual);
            assert_eq!(
                failures.len(),
                1,
                "`{wrong}` is not the recorded relaxation"
            );
            assert!(
                failures[0]
                    .to_string()
                    .contains("the recorded relaxation is"),
                "the failure quotes the record: {}",
                failures[0]
            );
        }
        let right = table("[lints.rust]\nunsafe_code = \"deny\"\n", &["lints", "rust"]);
        assert!(
            compare("rust", &expected, &right).is_empty(),
            "the recorded direction is the one that passes"
        );
    }

    #[test]
    fn both_tables_are_checked() {
        assert_eq!(TABLES, ["rust", "clippy"], "a third table needs a decision");
    }
}
