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

use crate::error::{Error, Result};
use crate::generated_doc::repo_root;
use proc_macro2::TokenTree;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use syn::visit::Visit;
use toml_edit::{DocumentMut, Item};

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

/// Every `.rs` file under `dir`, in a stable order.
fn sources(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        let entries = std::fs::read_dir(&current).map_err(|source| Error::io(&current, source))?;
        for entry in entries {
            let entry = entry.map_err(|source| Error::io(&current, source))?;
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                found.push(path);
            }
        }
    }
    found.sort();
    Ok(found)
}

/// Finds the hand-written `unsafe` operations under `dir`, and reports an inner
/// `#![allow(unsafe_code)]` as an operation of its own so it cannot pass by
/// being merely uncounted. Each AST operation is paired, in source order, with
/// one local `// SAFETY:` comment block.
fn inventory(dir: &Path) -> Result<Counts> {
    let mut counts = Counts::default();
    for path in sources(dir)? {
        let text = std::fs::read_to_string(&path).map_err(|source| Error::io(&path, source))?;
        let file = syn::parse_file(&text).map_err(|err| {
            Error::unclassifiable(
                "check-lints",
                format!("{}: cannot be parsed as Rust: {err}", display(&path)),
            )
        })?;
        let name = path.file_name().map_or_else(
            || display(&path),
            |name| name.to_string_lossy().into_owned(),
        );
        let safety = {
            let mut scan = Scan::new(name.clone(), &text, &mut counts);
            scan.visit_file(&file);
            std::mem::take(&mut scan.safety_comments)
        };
        counts.safety_by_file.insert(name, safety);
    }
    Ok(counts)
}

/// The hand-written operations found in the source tree, plus the blanket
/// overrides and local safety comments.
#[derive(Debug, Default)]
struct Counts {
    /// `(file, kind) -> how many`.
    per_file: BTreeMap<(String, Kind), usize>,
    /// Operations in source order, with their AST identity and rationale.
    operations: Vec<ObservedOperation>,
    /// `// SAFETY:` blocks in source order, keyed by file.
    safety_by_file: BTreeMap<String, Vec<String>>,
    /// Files carrying an inner `#![allow(unsafe_code)]` / `#![expect(…)]`.
    blanket: Vec<String>,
}

/// One operation observed in the parsed source tree.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ObservedOperation {
    file: String,
    kind: Kind,
    /// A stable AST-derived identity, never a source line or byte offset.
    identity: String,
    /// The paired local safety rationale, if the source supplied one.
    safety: Option<String>,
}

/// The syn walk that fills a [`Counts`].
struct Scan<'a> {
    file: String,
    safety_comments: Vec<String>,
    next_safety: usize,
    scope: Vec<String>,
    counts: &'a mut Counts,
}

impl Scan<'_> {
    fn new<'a>(file: String, source: &str, counts: &'a mut Counts) -> Scan<'a> {
        Scan {
            file,
            safety_comments: safety_comments(source),
            next_safety: 0,
            scope: Vec::new(),
            counts,
        }
    }

    fn record(&mut self, kind: Kind, identity: String) {
        *self
            .counts
            .per_file
            .entry((self.file.clone(), kind))
            .or_default() += 1;
        let safety = self.safety_comments.get(self.next_safety).cloned();
        self.next_safety += 1;
        self.counts.operations.push(ObservedOperation {
            file: self.file.clone(),
            kind,
            identity,
            safety,
        });
    }

    fn scope_name(&self) -> String {
        if self.scope.is_empty() {
            "<module>".to_owned()
        } else {
            self.scope.join("::")
        }
    }
}

impl<'ast> Visit<'ast> for Scan<'_> {
    fn visit_expr_unsafe(&mut self, node: &'ast syn::ExprUnsafe) {
        self.record(
            Kind::Block,
            format!("{}: {}", self.scope_name(), block_identity(node)),
        );
        syn::visit::visit_expr_unsafe(self, node);
    }

    fn visit_item_impl(&mut self, node: &'ast syn::ItemImpl) {
        if node.unsafety.is_some() {
            self.record(Kind::Impl, impl_identity(node));
        }
        self.scope
            .push(format!("impl {}", type_identity(&node.self_ty)));
        syn::visit::visit_item_impl(self, node);
        self.scope.pop();
    }

    fn visit_item_trait(&mut self, node: &'ast syn::ItemTrait) {
        if node.unsafety.is_some() {
            self.record(Kind::Trait, format!("trait {}", node.ident));
        }
        syn::visit::visit_item_trait(self, node);
    }

    fn visit_item_foreign_mod(&mut self, node: &'ast syn::ItemForeignMod) {
        if node.unsafety.is_some() {
            self.record(Kind::Extern, "extern block".to_owned());
        }
        syn::visit::visit_item_foreign_mod(self, node);
    }

    fn visit_item_fn(&mut self, node: &'ast syn::ItemFn) {
        self.scope.push(node.sig.ident.to_string());
        syn::visit::visit_item_fn(self, node);
        self.scope.pop();
    }

    fn visit_impl_item_fn(&mut self, node: &'ast syn::ImplItemFn) {
        self.scope.push(node.sig.ident.to_string());
        syn::visit::visit_impl_item_fn(self, node);
        self.scope.pop();
    }

    fn visit_trait_item_fn(&mut self, node: &'ast syn::TraitItemFn) {
        self.scope.push(node.sig.ident.to_string());
        syn::visit::visit_trait_item_fn(self, node);
        self.scope.pop();
    }

    // One hook for every `fn` shape — free, inherent, trait and foreign all
    // carry the same `Signature`.
    fn visit_signature(&mut self, node: &'ast syn::Signature) {
        if matches!(node.safety, syn::Safety::Unsafe(_)) {
            self.record(Kind::Fn, format!("fn {}", node.ident));
        }
        syn::visit::visit_signature(self, node);
    }

    fn visit_attribute(&mut self, node: &'ast syn::Attribute) {
        let relaxes = matches!(node.style, syn::AttrStyle::Inner(_)) && relaxes_unsafe_code(node);
        if relaxes && !self.counts.blanket.contains(&self.file) {
            self.counts.blanket.push(self.file.clone());
        }
        syn::visit::visit_attribute(self, node);
    }
}

/// Collects contiguous `// SAFETY:` comment blocks in source order.
///
/// Comments are not part of Syn's AST, so they are paired with AST operations
/// by the visitor's source order. This deliberately stores the rationale text,
/// rather than a line number: moving or rewrapping a reviewed operation does
/// not change its identity, while removing or silently replacing its proof does.
fn safety_comments(source: &str) -> Vec<String> {
    let mut comments = Vec::new();
    let mut current: Option<String> = None;
    for line in source.lines() {
        let line = line.trim_start();
        if let Some(first) = line.strip_prefix("// SAFETY:") {
            if let Some(previous) = current.take() {
                comments.push(normalize_text(&previous));
            }
            current = Some(first.trim().to_owned());
        } else if let Some(rest) = line.strip_prefix("//") {
            if let Some(current) = current.as_mut() {
                current.push(' ');
                current.push_str(rest.trim());
            }
        } else if let Some(previous) = current.take() {
            comments.push(normalize_text(&previous));
        }
    }
    if let Some(last) = current {
        comments.push(normalize_text(&last));
    }
    comments
}

/// Whitespace is presentation, not part of a safety rationale's identity.
fn normalize_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Stable identity for an `unsafe impl`, retaining both sides of the promise.
fn impl_identity(node: &syn::ItemImpl) -> String {
    let trait_name = node
        .trait_
        .as_ref()
        .map_or_else(|| "<inherent>".to_owned(), |(path, _)| path_identity(path));
    format!("impl {trait_name} for {}", type_identity(&node.self_ty))
}

/// Stable identity for a path, including the type/lifetime arguments that are
/// meaningful to the four recorded operations.
fn path_identity(path: &syn::Path) -> String {
    path.segments
        .iter()
        .map(|segment| {
            let arguments = path_arguments_identity(&segment.arguments);
            if arguments.is_empty() {
                segment.ident.to_string()
            } else {
                let turbofish = matches!(
                    &segment.arguments,
                    syn::PathArguments::AngleBracketed(arguments)
                        if arguments.colon2_token.is_some()
                );
                format!(
                    "{}{}{}",
                    segment.ident,
                    if turbofish { "::" } else { "" },
                    arguments
                )
            }
        })
        .collect::<Vec<_>>()
        .join("::")
}

fn path_arguments_identity(arguments: &syn::PathArguments) -> String {
    match arguments {
        syn::PathArguments::None => String::new(),
        syn::PathArguments::AngleBracketed(arguments) => format!(
            "<{}>",
            arguments
                .args
                .iter()
                .map(generic_argument_identity)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        // No recorded operation uses a parenthesized path. Keep the marker
        // explicit so an unexpected replacement cannot collide with `None`.
        syn::PathArguments::Parenthesized(_) => "(…)".to_owned(),
    }
}

fn generic_argument_identity(argument: &syn::GenericArgument) -> String {
    match argument {
        syn::GenericArgument::Lifetime(lifetime) => format!("'{}", lifetime.ident),
        syn::GenericArgument::Type(ty) => type_identity(ty),
        // A const expression is not used by the recorded operations. Its kind
        // is enough to make it distinct from a type or lifetime argument.
        syn::GenericArgument::Const(_) => "<const>".to_owned(),
        syn::GenericArgument::AssocType(binding) => {
            format!("{}={}", binding.ident, type_identity(&binding.ty))
        }
        syn::GenericArgument::AssocConst(binding) => {
            format!("{}=<const>", binding.ident)
        }
        syn::GenericArgument::Constraint(binding) => format!("{}:<constraint>", binding.ident),
        _ => "<other-argument>".to_owned(),
    }
}

fn type_identity(ty: &syn::Type) -> String {
    match ty {
        syn::Type::Path(path) => path_identity(&path.path),
        syn::Type::Reference(reference) => {
            let lifetime = reference
                .lifetime
                .as_ref()
                .map_or_else(String::new, |lifetime| format!("'{} ", lifetime.ident));
            let mutability = reference.mutability.as_ref().map_or("", |_| "mut ");
            format!("&{lifetime}{mutability}{}", type_identity(&reference.elem))
        }
        syn::Type::Tuple(tuple) => format!(
            "({})",
            tuple
                .elems
                .iter()
                .map(type_identity)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        syn::Type::Paren(paren) => type_identity(&paren.elem),
        syn::Type::Infer(_) => "_".to_owned(),
        syn::Type::Never(_) => "!".to_owned(),
        syn::Type::Slice(slice) => format!("[{}]", type_identity(&slice.elem)),
        // These variants are not part of the recorded operation identities.
        // A stable kind marker still prevents them from matching a path.
        syn::Type::Array(_) => "<array>".to_owned(),
        syn::Type::FnPtr(_) => "<fn>".to_owned(),
        syn::Type::Group(group) => type_identity(&group.elem),
        syn::Type::ImplTrait(_) => "<impl-trait>".to_owned(),
        syn::Type::Macro(_) => "<macro-type>".to_owned(),
        syn::Type::TraitObject(_) => "<trait-object>".to_owned(),
        syn::Type::Verbatim(_) => "<verbatim-type>".to_owned(),
        _ => "<other-type>".to_owned(),
    }
}

/// Stable identity for the body of an unsafe block. The expression tree keeps
/// the operation's semantic shape while discarding formatting and spans.
fn block_identity(node: &syn::ExprUnsafe) -> String {
    node.block
        .stmts
        .iter()
        .map(statement_identity)
        .collect::<Vec<_>>()
        .join("; ")
}

fn statement_identity(statement: &syn::Stmt) -> String {
    match statement {
        syn::Stmt::Expr(expr, _) => expression_identity(expr),
        syn::Stmt::Local(_) => "<local>".to_owned(),
        syn::Stmt::Item(_) => "<item>".to_owned(),
        syn::Stmt::Macro(_) => "<macro-statement>".to_owned(),
    }
}

fn expression_identity(expression: &syn::Expr) -> String {
    match expression {
        syn::Expr::Path(path) => path_identity(&path.path),
        syn::Expr::Reference(reference) => {
            let mut identity = "&".to_owned();
            if reference.mutability.is_some() {
                identity.push_str("mut ");
            }
            identity.push_str(&expression_identity(&reference.expr));
            identity
        }
        syn::Expr::Unary(unary) => match &unary.op {
            syn::UnOp::Deref(_) => format!("*{}", expression_identity(&unary.expr)),
            syn::UnOp::Not(_) => format!("!{}", expression_identity(&unary.expr)),
            syn::UnOp::Neg(_) => format!("-{}", expression_identity(&unary.expr)),
            _ => "<unary>".to_owned(),
        },
        syn::Expr::Field(field) => format!(
            "{}.{}",
            expression_identity(&field.base),
            match &field.member {
                syn::Member::Named(name) => name.to_string(),
                syn::Member::Unnamed(index) => index.index.to_string(),
            }
        ),
        syn::Expr::MethodCall(call) => format!(
            "{}.{}{}({})",
            expression_identity(&call.receiver),
            call.method,
            call.turbofish
                .as_ref()
                .map_or_else(String::new, |arguments| {
                    format!(
                        "::<{}>",
                        arguments
                            .args
                            .iter()
                            .map(generic_argument_identity)
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                }),
            call.args
                .iter()
                .map(expression_identity)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        syn::Expr::Call(call) => format!(
            "{}({})",
            expression_identity(&call.func),
            call.args
                .iter()
                .map(expression_identity)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        syn::Expr::Paren(paren) => expression_identity(&paren.expr),
        syn::Expr::Group(group) => expression_identity(&group.expr),
        syn::Expr::Lit(_) => "<literal>".to_owned(),
        syn::Expr::Unsafe(unsafe_block) => block_identity(unsafe_block),
        syn::Expr::Verbatim(_) => "<verbatim-expression>".to_owned(),
        _ => "<other-expression>".to_owned(),
    }
}

/// Whether an attribute *loosens* `unsafe_code`.
///
/// Directly, when the attribute itself is `allow`/`expect`; or through a
/// wrapper, when it is a `cfg_attr` carrying one. The wrapper case is walked
/// rather than assumed, so a `#![cfg_attr(…, deny(unsafe_code))]` — which
/// tightens — is correctly not a match.
fn relaxes_unsafe_code(attr: &syn::Attribute) -> bool {
    let syn::Meta::List(list) = &attr.meta else {
        return false;
    };
    if attr.path().is_ident("allow") || attr.path().is_ident("expect") {
        return names_unsafe_code(list.tokens.clone());
    }
    wraps_a_relaxation(list.tokens.clone())
}

/// Whether `unsafe_code` appears anywhere in a token stream.
fn names_unsafe_code(tokens: proc_macro2::TokenStream) -> bool {
    tokens.into_iter().any(|tree| match tree {
        TokenTree::Ident(ident) => ident == "unsafe_code",
        TokenTree::Group(group) => names_unsafe_code(group.stream()),
        TokenTree::Punct(_) | TokenTree::Literal(_) => false,
    })
}

/// Whether a token stream contains `allow(… unsafe_code …)` or the `expect`
/// spelling of it, at any depth.
fn wraps_a_relaxation(tokens: proc_macro2::TokenStream) -> bool {
    let mut after_relaxer = false;
    for tree in tokens {
        match tree {
            TokenTree::Ident(ident) => after_relaxer = ident == "allow" || ident == "expect",
            TokenTree::Group(group) => {
                if after_relaxer && names_unsafe_code(group.stream()) {
                    return true;
                }
                if wraps_a_relaxation(group.stream()) {
                    return true;
                }
                after_relaxer = false;
            }
            TokenTree::Punct(_) | TokenTree::Literal(_) => after_relaxer = false,
        }
    }
    false
}

/// Compares the tree against [`OPERATIONS`], returning a failure per surprise.
fn compare_operations(found: &Counts) -> Vec<Error> {
    let mut failures = blanket_failures(&found.blanket);
    let recorded = recorded_operations();
    compare_operation_counts(found, &recorded, &mut failures);
    compare_operation_identities(found, &recorded, &mut failures);
    compare_safety_comments(found, &mut failures);
    failures
}

fn blanket_failures(blanket: &[String]) -> Vec<Error> {
    blanket
        .iter()
        .map(|file| {
            Error::unclassifiable(
                "check-lints",
                format!(
                    "`{MIRROR_SRC}/{file}` carries an inner `#![allow(unsafe_code)]`\n\
					 hint: that turns the crate's `deny` off for a whole module rather than for \
					 one reviewed operation, which is the one override with no legitimate use \
					 here\n\
					 hint: put the `#[allow(unsafe_code)]` on the item instead, and add the \
					 operation to `OPERATIONS` in `crates/atune_dev/src/check_lints.rs`"
                ),
            )
        })
        .collect()
}

fn recorded_operations() -> BTreeMap<(String, Kind), Vec<&'static Operation>> {
    let mut recorded: BTreeMap<(String, Kind), Vec<&'static Operation>> = BTreeMap::new();
    for entry in &OPERATIONS {
        recorded
            .entry((entry.file.to_owned(), entry.kind))
            .or_default()
            .push(entry);
    }
    recorded
}

fn compare_operation_counts(
    found: &Counts,
    recorded: &BTreeMap<(String, Kind), Vec<&Operation>>,
    failures: &mut Vec<Error>,
) {
    for (key, have) in &found.per_file {
        let want = recorded.get(key).map_or(0, Vec::len);
        if *have != want {
            failures.push(unsafe_drift(key, want, *have, recorded.get(key)));
        }
    }
    // A recorded operation the tree no longer has is also drift: the record is
    // meant to describe the tree, and one that over-claims is the kind that
    // quietly makes room for a replacement.
    for (key, entries) in recorded {
        if !found.per_file.contains_key(key) {
            failures.push(unsafe_drift(key, entries.len(), 0, Some(entries)));
        }
    }
}

fn compare_operation_identities(
    found: &Counts,
    recorded: &BTreeMap<(String, Kind), Vec<&Operation>>,
    failures: &mut Vec<Error>,
) {
    // Counts catch additions and removals, but a replacement can preserve both
    // the file and the kind. Compare the AST identity and its local safety
    // rationale as an unordered per-file/kind set as well, so moving an
    // operation is free while `unsafe impl Send for BorrowedCtx` cannot be
    // silently exchanged for another `unsafe impl` in the same file.
    let mut found_by_kind: BTreeMap<(String, Kind), Vec<&ObservedOperation>> = BTreeMap::new();
    for operation in &found.operations {
        found_by_kind
            .entry((operation.file.clone(), operation.kind))
            .or_default()
            .push(operation);
    }
    let mut kind_keys = BTreeSet::new();
    kind_keys.extend(recorded.keys().cloned());
    kind_keys.extend(found_by_kind.keys().cloned());
    for key in kind_keys {
        let expected_entries = recorded.get(&key).map_or(&[][..], Vec::as_slice);
        let actual_entries = found_by_kind.get(&key).map_or(&[][..], Vec::as_slice);
        let mut used = vec![false; actual_entries.len()];
        for (index, expected) in expected_entries.iter().enumerate() {
            if let Some((actual_index, actual)) =
                actual_entries
                    .iter()
                    .enumerate()
                    .find(|(actual_index, actual)| {
                        !used[*actual_index] && actual.identity == expected.identity
                    })
            {
                used[actual_index] = true;
                if normalize_text(expected.safety) != actual.safety.as_deref().unwrap_or("") {
                    failures.push(operation_drift(index, expected, Some(actual)));
                }
            } else if let Some((actual_index, actual)) = actual_entries
                .iter()
                .enumerate()
                .find(|(actual_index, _)| !used[*actual_index])
            {
                used[actual_index] = true;
                failures.push(operation_drift(index, expected, Some(actual)));
            } else {
                failures.push(operation_drift(index, expected, None));
            }
        }
        for (index, actual) in actual_entries.iter().enumerate() {
            if !used[index] {
                failures.push(unexpected_operation(&key, index, actual));
            }
        }
    }
}

fn compare_safety_comments(found: &Counts, failures: &mut Vec<Error>) {
    let mut expected_safety = BTreeMap::<&str, usize>::new();
    for operation in OPERATIONS {
        *expected_safety.entry(operation.file).or_default() += 1;
    }
    for (file, comments) in &found.safety_by_file {
        let want = expected_safety.get(file.as_str()).copied().unwrap_or(0);
        if comments.len() != want {
            failures.push(Error::unclassifiable(
                "check-lints",
                format!(
                    "`{MIRROR_SRC}/{file}` carries {} local `// SAFETY:` rationale(s), and {want} \
					 are recorded\n\
					 hint: every hand-written `unsafe` operation needs exactly one local \
					 rationale; update the source proof and `OPERATIONS` together",
                    comments.len()
                ),
            ));
        }
    }
    for (file, want) in expected_safety {
        if !found.safety_by_file.contains_key(file) {
            failures.push(Error::unclassifiable(
                "check-lints",
                format!(
                    "`{MIRROR_SRC}/{file}` has no local `// SAFETY:` rationale(s), and {want} \
					 are recorded\n\
					 hint: add one rationale for every recorded hand-written `unsafe` operation"
                ),
            ));
        }
    }
}

/// The failure for a changed or missing operation identity or rationale.
fn operation_drift(
    index: usize,
    expected: &Operation,
    actual: Option<&ObservedOperation>,
) -> Error {
    let found = actual.map_or_else(
        || "    (no operation found)".to_owned(),
        |actual| {
            format!(
                "    {} / {} / SAFETY: {}",
                actual.file,
                actual.identity,
                actual.safety.as_deref().unwrap_or("(missing)")
            )
        },
    );
    Error::unclassifiable(
        "check-lints",
        format!(
            "hand-written `unsafe` operation #{index} does not match its recorded AST identity \
             or local `SAFETY` rationale\n\
             recorded: {}/{}/{} / SAFETY: {}\n\
             found:\n{found}\n\
             reason: {}\n\
             hint: update the source operation and its local proof deliberately, then update \
             `OPERATIONS` if the change is authorized",
            expected.file,
            expected.kind.label(),
            expected.identity,
            normalize_text(expected.safety),
            expected.reason
        ),
    )
}

/// The failure for an operation in a file/kind group with no recorded twin.
fn unexpected_operation(key: &(String, Kind), index: usize, actual: &ObservedOperation) -> Error {
    Error::unclassifiable(
        "check-lints",
        format!(
            "`{MIRROR_SRC}/{}` holds an unrecorded {} at group slot {index}: {} / SAFETY: {}\n\
             hint: a new hand-written `unsafe` operation is a widening of the single documented \
             relaxation; add its stable AST identity, local proof, and reason to `OPERATIONS` \
             only after review",
            key.0,
            key.1.label(),
            actual.identity,
            actual.safety.as_deref().unwrap_or("(missing)")
        ),
    )
}

/// The failure for a file whose count of one `unsafe` kind is not the recorded
/// one, quoting the record so a reviewer sees what was supposed to be there.
fn unsafe_drift(
    key: &(String, Kind),
    want: usize,
    have: usize,
    entries: Option<&Vec<&Operation>>,
) -> Error {
    let (file, kind) = key;
    let record = entries.map_or_else(
        || "    (nothing recorded for this file and kind)".to_owned(),
        |entries| {
            entries
                .iter()
                .map(|entry| format!("    {} — {}", entry.what, entry.reason))
                .collect::<Vec<_>>()
                .join("\n")
        },
    );
    let hint = if have > want {
        "hint: a new one is a widening of the single documented `unsafe` relaxation, so it \
         needs the argument that admits it written into `OPERATIONS` in \
         `crates/atune_dev/src/check_lints.rs` — and a reviewer who read it"
    } else {
        "hint: one fewer is good news, and the record still has to say so: delete the entry \
         from `OPERATIONS` in `crates/atune_dev/src/check_lints.rs`"
    };
    Error::unclassifiable(
        "check-lints",
        format!(
            "`{MIRROR_SRC}/{file}` holds {have} {}(s), and {want} are recorded\n\
             recorded:\n{record}\n\
             {hint}",
            kind.label()
        ),
    )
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
    let mut item: &Item = document.as_item();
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
#[allow(clippy::unwrap_used, clippy::expect_used, reason = "tests may panic")]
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

    // ------------------------------------------------- the `unsafe` inventory

    use super::{Counts, Kind, OPERATIONS, Scan, compare_operations, safety_comments};
    use syn::visit::Visit as _;

    /// The counts one synthetic source file yields.
    fn scan(name: &str, text: &str) -> Counts {
        let parsed = syn::parse_file(text).expect("the fixture is valid Rust");
        let mut counts = Counts::default();
        let safety = {
            let mut scan = Scan::new(name.to_owned(), text, &mut counts);
            scan.visit_file(&parsed);
            std::mem::take(&mut scan.safety_comments)
        };
        counts.safety_by_file.insert(name.to_owned(), safety);
        counts
    }

    /// The live inventory, as the gate sees it.
    fn repository_counts() -> Counts {
        super::inventory(&super::repo_root().join(super::MIRROR_SRC))
            .expect("the mirror crate's sources parse")
    }

    #[test]
    fn every_kind_of_hand_written_unsafe_is_counted() {
        // One of each, so a kind that stops being detected is a failure here
        // rather than a silent hole in the gate.
        let counts = scan(
            "fixture.rs",
            "unsafe impl Send for T {}\n\
             unsafe trait U {}\n\
             unsafe fn f() {}\n\
             unsafe extern \"C\" { fn g(); }\n\
             fn h() { unsafe { f() } }\n",
        );
        for kind in [Kind::Impl, Kind::Trait, Kind::Fn, Kind::Extern, Kind::Block] {
            assert_eq!(
                counts.per_file.get(&("fixture.rs".to_owned(), kind)),
                Some(&1),
                "{} was not counted",
                kind.label()
            );
        }
    }

    #[test]
    fn an_unrecorded_unsafe_operation_is_reported() {
        // The gate's reason for existing: `deny` is overridable per item, so a
        // sixth operation would otherwise land with nothing to catch it.
        let mut counts = repository_counts();
        *counts
            .per_file
            .entry(("ownership.rs".to_owned(), Kind::Block))
            .or_default() += 1;

        let failures = compare_operations(&counts);
        assert_eq!(failures.len(), 1, "one surprise, one failure");
        let text = failures[0].to_string();
        assert!(
            text.contains("ownership.rs") && text.contains("`unsafe` block"),
            "the failure names the file and the kind: {text}"
        );
        assert!(
            text.contains("widening of the single documented `unsafe` relaxation"),
            "and says what adding one means: {text}"
        );
        // The record is quoted, so a reviewer sees what was supposed to be there
        // without opening another file.
        assert!(
            text.contains("erase_ctx_lifetime"),
            "the recorded operations are printed: {text}"
        );
    }

    #[test]
    fn an_operation_that_disappears_is_reported_too() {
        // A record that over-claims is the kind that quietly makes room for a
        // replacement: delete the block, add a different one, and a count-only
        // check that ignored the shortfall would stay green across both edits.
        let mut counts = repository_counts();
        counts
            .per_file
            .remove(&("ownership.rs".to_owned(), Kind::Impl));

        let failures = compare_operations(&counts);
        assert_eq!(failures.len(), 1, "the shortfall is a failure, not a pass");
        assert!(
            failures[0].to_string().contains("one fewer is good news"),
            "and it says what to do about it: {}",
            failures[0]
        );
    }

    #[test]
    fn replacing_an_operation_with_the_same_file_and_kind_is_reported() {
        // A count-only inventory would accept this replacement: both entries
        // are `unsafe` blocks in `ownership.rs`. The AST identity must still
        // reject it.
        let source = std::fs::read_to_string(
            super::repo_root()
                .join(super::MIRROR_SRC)
                .join("ownership.rs"),
        )
        .expect("the ownership source is readable");
        let replaced = source.replacen("as_ptr()", "as_ref()", 1);
        assert_ne!(
            source, replaced,
            "the fixture replacement must be observable"
        );
        let counts = scan("ownership.rs", &replaced);

        let failures = compare_operations(&counts);
        assert!(
            failures.iter().any(|failure| failure
                .to_string()
                .contains("does not match its recorded AST identity")),
            "same-file/same-kind replacement must be red: {failures:?}"
        );
    }

    #[test]
    fn changing_a_local_safety_rationale_is_reported() {
        let source = std::fs::read_to_string(
            super::repo_root()
                .join(super::MIRROR_SRC)
                .join("ownership.rs"),
        )
        .expect("the ownership source is readable");
        let replaced = source.replacen("the pointer is never dereferenced", "a different proof", 1);
        assert_ne!(
            source, replaced,
            "the fixture replacement must be observable"
        );
        let counts = scan("ownership.rs", &replaced);

        let failures = compare_operations(&counts);
        assert!(
            failures
                .iter()
                .any(|failure| failure.to_string().contains("local `SAFETY` rationale")),
            "changed local proof must be red: {failures:?}"
        );
    }

    #[test]
    fn moving_an_operation_does_not_change_its_identity() {
        let mut counts = repository_counts();
        counts.operations.swap(2, 3);
        assert!(
            compare_operations(&counts).is_empty(),
            "identity is not a source line or visitor-order contract"
        );
    }

    #[test]
    fn safety_comments_are_collected_without_line_identity() {
        let comments = safety_comments(
            "// SAFETY: first rationale\n// continued.\nunsafe { value }\n\n\
             // SAFETY: second rationale\nunsafe { value }\n",
        );
        assert_eq!(comments, ["first rationale continued.", "second rationale"]);
    }

    #[test]
    fn an_inner_allow_of_unsafe_code_is_refused_wherever_it_appears() {
        // `#![allow(unsafe_code)]` turns the crate's `deny` off for a whole
        // module. Nothing in this crate needs that, and an operation admitted by
        // one would not even reach the count above.
        for source in [
            "#![allow(unsafe_code)]\n",
            "#![expect(unsafe_code, reason = \"…\")]\n",
            "mod inner { #![allow(unsafe_code, clippy::pedantic)] }\n",
            // Through a `cfg_attr`, whose arguments are a nested group.
            "#![cfg_attr(test, allow(unsafe_code))]\n",
        ] {
            let counts = scan("fixture.rs", source);
            assert_eq!(
                counts.blanket,
                vec!["fixture.rs".to_owned()],
                "not detected in: {source}"
            );
            let failures = compare_operations(&counts);
            assert!(
                failures.iter().any(|failure| failure
                    .to_string()
                    .contains("inner `#![allow(unsafe_code)]`")),
                "not reported for: {source}"
            );
        }
        // An `#[allow(unsafe_code)]` on an *item* is how every recorded
        // operation is written, and must stay allowed.
        let counts = scan(
            "fixture.rs",
            "#[allow(unsafe_code)]\nunsafe impl Send for T {}\n",
        );
        assert!(
            counts.blanket.is_empty(),
            "an item attribute is not blanket"
        );

        // And a wrapper is walked rather than assumed: an inner `cfg_attr` that
        // *tightens* names `unsafe_code` too, and refusing it would be a gate
        // that fires on the direction it wants.
        for tightening in [
            "#![cfg_attr(test, deny(unsafe_code))]\n",
            "#![deny(unsafe_code)]\n",
            "#![forbid(unsafe_code)]\n",
        ] {
            assert!(
                scan("fixture.rs", tightening).blanket.is_empty(),
                "a tightening must not be refused: {tightening}"
            );
        }
    }

    #[test]
    fn the_recorded_operations_are_the_ones_in_the_tree() {
        // The live half of the gate, stated as a count so the failure reads as a
        // number rather than as a diff of two lists.
        let counts = repository_counts();
        let total: usize = counts.per_file.values().sum();
        assert_eq!(
            total,
            OPERATIONS.len(),
            "the tree holds {total} hand-written `unsafe` operation(s) and {} are recorded",
            OPERATIONS.len()
        );
        assert!(
            compare_operations(&counts).is_empty(),
            "and they agree file by file and kind by kind"
        );
    }
}
