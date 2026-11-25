//! The `unsafe` inventory: every hand-written `unsafe` operation under
//! [`MIRROR_SRC`], found by parsing the sources and held to [`OPERATIONS`].

use super::mirror::{Kind, MIRROR_SRC, OPERATIONS, Operation};
use crate::error::{Error, Result};
use proc_macro2::TokenTree;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::{fs, mem};
use syn::visit;
use syn::visit::Visit;

/// Every `.rs` file under `dir`, in a stable order.
fn sources(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        let entries = fs::read_dir(&current).map_err(|source| Error::io(&current, source))?;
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
pub(super) fn inventory(dir: &Path) -> Result<Counts> {
    let mut counts = Counts::default();
    for path in sources(dir)? {
        let text = fs::read_to_string(&path).map_err(|source| Error::io(&path, source))?;
        let file = syn::parse_file(&text).map_err(|err| {
            Error::unclassifiable(
                "check-lints",
                format!(
                    "{}: cannot be parsed as Rust: {err}",
                    super::mirror::display(&path)
                ),
            )
        })?;
        let name = path
            .strip_prefix(dir)
            .map_err(|_| {
                Error::unclassifiable(
                    "check-lints",
                    format!(
                        "{}: source path is outside `{}`",
                        super::mirror::display(&path),
                        super::mirror::display(dir)
                    ),
                )
            })?
            .to_string_lossy()
            .replace('\\', "/");
        let safety = {
            let mut scan = Scan::new(name.clone(), &text, &mut counts);
            scan.visit_file(&file);
            mem::take(&mut scan.safety_comments)
        };
        counts.safety_by_file.insert(name, safety);
    }
    Ok(counts)
}

/// The hand-written operations found in the source tree, plus the blanket
/// overrides and local safety comments.
#[derive(Debug, Default)]
pub(super) struct Counts {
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
struct Scan<'counts> {
    file: String,
    safety_comments: Vec<String>,
    next_safety: usize,
    scope: Vec<String>,
    counts: &'counts mut Counts,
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
        visit::visit_expr_unsafe(self, node);
    }

    fn visit_item_impl(&mut self, node: &'ast syn::ItemImpl) {
        if node.unsafety.is_some() {
            self.record(Kind::Impl, impl_identity(node));
        }
        self.scope
            .push(format!("impl {}", type_identity(&node.self_ty)));
        visit::visit_item_impl(self, node);
        self.scope.pop();
    }

    fn visit_item_trait(&mut self, node: &'ast syn::ItemTrait) {
        if node.unsafety.is_some() {
            self.record(Kind::Trait, format!("trait {}", node.ident));
        }
        visit::visit_item_trait(self, node);
    }

    fn visit_item_foreign_mod(&mut self, node: &'ast syn::ItemForeignMod) {
        if node.unsafety.is_some() {
            self.record(Kind::Extern, "extern block".to_owned());
        }
        visit::visit_item_foreign_mod(self, node);
    }

    fn visit_item_fn(&mut self, node: &'ast syn::ItemFn) {
        self.scope.push(node.sig.ident.to_string());
        visit::visit_item_fn(self, node);
        self.scope.pop();
    }

    fn visit_impl_item_fn(&mut self, node: &'ast syn::ImplItemFn) {
        self.scope.push(node.sig.ident.to_string());
        visit::visit_impl_item_fn(self, node);
        self.scope.pop();
    }

    fn visit_trait_item_fn(&mut self, node: &'ast syn::TraitItemFn) {
        self.scope.push(node.sig.ident.to_string());
        visit::visit_trait_item_fn(self, node);
        self.scope.pop();
    }

    // One hook for every `fn` shape — free, inherent, trait and foreign all
    // carry the same `Signature`.
    fn visit_signature(&mut self, node: &'ast syn::Signature) {
        if matches!(node.safety, syn::Safety::Unsafe(_)) {
            self.record(Kind::Fn, format!("fn {}", node.ident));
        }
        visit::visit_signature(self, node);
    }

    fn visit_attribute(&mut self, node: &'ast syn::Attribute) {
        let relaxes = matches!(node.style, syn::AttrStyle::Inner(_)) && relaxes_unsafe_code(node);
        if relaxes && !self.counts.blanket.contains(&self.file) {
            self.counts.blanket.push(self.file.clone());
        }
        visit::visit_attribute(self, node);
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
        syn::Type::Reference(reference) => reference_identity(reference),
        syn::Type::Tuple(tuple) => tuple_identity(tuple),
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

fn reference_identity(reference: &syn::TypeReference) -> String {
    let lifetime = reference
        .lifetime
        .as_ref()
        .map_or_else(String::new, |lifetime| format!("'{} ", lifetime.ident));
    let mutability = reference.mutability.as_ref().map_or("", |_| "mut ");
    format!("&{lifetime}{mutability}{}", type_identity(&reference.elem))
}

fn tuple_identity(tuple: &syn::TypeTuple) -> String {
    format!(
        "({})",
        tuple
            .elems
            .iter()
            .map(type_identity)
            .collect::<Vec<_>>()
            .join(", ")
    )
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
        syn::Expr::Reference(reference) => reference_expr_identity(reference),
        syn::Expr::Unary(unary) => unary_identity(unary),
        syn::Expr::Field(field) => field_identity(field),
        syn::Expr::MethodCall(call) => method_call_identity(call),
        syn::Expr::Call(call) => call_identity(call),
        syn::Expr::Paren(paren) => expression_identity(&paren.expr),
        syn::Expr::Group(group) => expression_identity(&group.expr),
        syn::Expr::Lit(_) => "<literal>".to_owned(),
        syn::Expr::Unsafe(unsafe_block) => block_identity(unsafe_block),
        syn::Expr::Verbatim(_) => "<verbatim-expression>".to_owned(),
        _ => "<other-expression>".to_owned(),
    }
}

fn reference_expr_identity(reference: &syn::ExprReference) -> String {
    let mut identity = "&".to_owned();
    if reference.mutability.is_some() {
        identity.push_str("mut ");
    }
    identity.push_str(&expression_identity(&reference.expr));
    identity
}

fn unary_identity(unary: &syn::ExprUnary) -> String {
    match &unary.op {
        syn::UnOp::Deref(_) => format!("*{}", expression_identity(&unary.expr)),
        syn::UnOp::Not(_) => format!("!{}", expression_identity(&unary.expr)),
        syn::UnOp::Neg(_) => format!("-{}", expression_identity(&unary.expr)),
        _ => "<unary>".to_owned(),
    }
}

fn field_identity(field: &syn::ExprField) -> String {
    let base = expression_identity(&field.base);
    let member = match &field.member {
        syn::Member::Named(name) => name.to_string(),
        syn::Member::Unnamed(index) => index.index.to_string(),
    };
    format!("{base}.{member}")
}

fn method_call_identity(call: &syn::ExprMethodCall) -> String {
    let receiver = expression_identity(&call.receiver);
    let turbofish = call
        .turbofish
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
        });
    let arguments = call
        .args
        .iter()
        .map(expression_identity)
        .collect::<Vec<_>>()
        .join(", ");
    format!("{}.{}{}({arguments})", receiver, call.method, turbofish)
}

fn call_identity(call: &syn::ExprCall) -> String {
    let function = expression_identity(&call.func);
    let arguments = call
        .args
        .iter()
        .map(expression_identity)
        .collect::<Vec<_>>()
        .join(", ");
    format!("{function}({arguments})")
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
pub(super) fn compare_operations(found: &Counts) -> Vec<Error> {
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
					 operation to `OPERATIONS` in `crates/atune_dev/src/check_lints/mirror.rs`"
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
            failures.push(unsafe_drift(
                key,
                want,
                *have,
                recorded.get(key).map(Vec::as_slice),
            ));
        }
    }
    // A recorded operation the tree no longer has is also drift: the record is
    // meant to describe the tree, and one that over-claims is the kind that
    // quietly makes room for a replacement.
    for (key, entries) in recorded {
        if !found.per_file.contains_key(key) {
            failures.push(unsafe_drift(
                key,
                entries.len(),
                0,
                Some(entries.as_slice()),
            ));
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
        compare_operation_group(&key, expected_entries, actual_entries, failures);
    }
}

fn compare_operation_group(
    key: &(String, Kind),
    expected: &[&Operation],
    actual: &[&ObservedOperation],
    failures: &mut Vec<Error>,
) {
    let mut used = vec![false; actual.len()];
    for (index, expected) in expected.iter().enumerate() {
        let matched = matching_operation(expected, actual, &used);
        if let Some((actual_index, operation)) = matched {
            used[actual_index] = true;
            if normalize_text(expected.safety) != operation.safety.as_deref().unwrap_or("") {
                failures.push(operation_drift(index, expected, Some(operation)));
            }
        } else if let Some((actual_index, operation)) = first_unused_operation(actual, &used) {
            used[actual_index] = true;
            failures.push(operation_drift(index, expected, Some(operation)));
        } else {
            failures.push(operation_drift(index, expected, None));
        }
    }
    for (index, operation) in actual.iter().enumerate() {
        if !used[index] {
            failures.push(unexpected_operation(key, index, operation));
        }
    }
}

fn matching_operation<'a>(
    expected: &Operation,
    actual: &[&'a ObservedOperation],
    used: &[bool],
) -> Option<(usize, &'a ObservedOperation)> {
    actual
        .iter()
        .enumerate()
        .find(|(index, operation)| !used[*index] && operation.identity == expected.identity)
        .map(|(index, operation)| (index, *operation))
}

fn first_unused_operation<'a>(
    actual: &[&'a ObservedOperation],
    used: &[bool],
) -> Option<(usize, &'a ObservedOperation)> {
    actual
        .iter()
        .enumerate()
        .find(|(index, _)| !used[*index])
        .map(|(index, operation)| (index, *operation))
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
    entries: Option<&[&Operation]>,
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
         `crates/atune_dev/src/check_lints/mirror.rs` — and a reviewer who read it"
    } else {
        "hint: one fewer is good news, and the record still has to say so: delete the entry \
         from `OPERATIONS` in `crates/atune_dev/src/check_lints/mirror.rs`"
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

#[cfg(test)]
mod tests {
    // ------------------------------------------------- the `unsafe` inventory

    use super::{Counts, Kind, OPERATIONS, Scan};
    use crate::generated_doc;
    use std::{env, fs, mem, process};
    use syn::visit::Visit as _;

    /// The counts one synthetic source file yields.
    fn scan(name: &str, text: &str) -> Counts {
        let parsed = syn::parse_file(text).expect("the fixture is valid Rust");
        let mut counts = Counts::default();
        let safety = {
            let mut scan = Scan::new(name.to_owned(), text, &mut counts);
            scan.visit_file(&parsed);
            mem::take(&mut scan.safety_comments)
        };
        counts.safety_by_file.insert(name.to_owned(), safety);
        counts
    }

    #[test]
    fn type_identity_preserves_supported_shapes_and_marks_unrecorded_types() {
        let type_identity = |source: &str| {
            let ty = syn::parse_str::<syn::Type>(source).expect("the type fixture parses");
            super::type_identity(&ty)
        };

        assert_eq!(
            type_identity("&'a mut crate::Thing"),
            "&'a mut crate::Thing"
        );
        assert_eq!(type_identity("(u8, &str)"), "(u8, &str)");
        assert_eq!(type_identity("((u8))"), "u8");
        assert_eq!(type_identity("_"), "_");
        assert_eq!(type_identity("!"), "!");
        assert_eq!(type_identity("[u16]"), "[u16]");
        assert_eq!(type_identity("[u8; 4]"), "<array>");
        assert_eq!(type_identity("fn(u8) -> bool"), "<fn>");
        assert_eq!(type_identity("impl Send"), "<impl-trait>");
        assert_eq!(type_identity("module::Type!()"), "<macro-type>");
        assert_eq!(type_identity("dyn Send + Sync"), "<trait-object>");

        let inner = "u32".parse().expect("the inner type tokens parse");
        let group = proc_macro2::Group::new(proc_macro2::Delimiter::None, inner);
        let group_tokens = proc_macro2::TokenStream::from(proc_macro2::TokenTree::Group(group));
        let grouped = syn::parse2::<syn::Type>(group_tokens).expect("the grouped type parses");
        assert_eq!(super::type_identity(&grouped), "u32");

        assert_eq!(
            super::type_identity(&syn::Type::Verbatim(proc_macro2::TokenStream::new())),
            "<verbatim-type>"
        );
        assert_eq!(
            super::type_identity(&syn::Type::Verbatim("u8".parse().expect("tokens parse"))),
            "<verbatim-type>"
        );
    }

    #[test]
    fn expression_identity_preserves_wrappers_and_marks_unrecorded_expressions() {
        let expression_identity = |source: &str| {
            let expression =
                syn::parse_str::<syn::Expr>(source).expect("the expression fixture parses");
            super::expression_identity(&expression)
        };

        assert_eq!(expression_identity("((crate::value))"), "crate::value");
        assert_eq!(expression_identity("42"), "<literal>");
        assert_eq!(expression_identity("unsafe { *ptr }"), "*ptr");
        assert_eq!(
            expression_identity("if ready { run() } else { wait() }"),
            "<other-expression>"
        );

        let inner = "crate::value"
            .parse()
            .expect("the inner expression tokens parse");
        let group = proc_macro2::Group::new(proc_macro2::Delimiter::None, inner);
        let group_tokens = proc_macro2::TokenStream::from(proc_macro2::TokenTree::Group(group));
        let grouped =
            syn::parse2::<syn::Expr>(group_tokens).expect("the grouped expression parses");
        assert_eq!(super::expression_identity(&grouped), "crate::value");

        assert_eq!(
            super::expression_identity(&syn::Expr::Verbatim(proc_macro2::TokenStream::new())),
            "<verbatim-expression>"
        );
        assert_eq!(
            super::expression_identity(&syn::Expr::Verbatim(
                "value".parse().expect("tokens parse")
            )),
            "<verbatim-expression>"
        );
    }

    /// The live inventory, as the gate sees it.
    fn repository_counts() -> Counts {
        super::inventory(&generated_doc::repo_root().join(super::MIRROR_SRC))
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
            .entry(("ownership/borrowed_ctx.rs".to_owned(), Kind::Block))
            .or_default() += 1;

        let failures = super::compare_operations(&counts);
        let [failure] = failures.as_slice() else {
            panic!("one surprise, one failure: {failures:?}");
        };
        let text = failure.to_string();
        assert!(
            text.contains("ownership/borrowed_ctx.rs") && text.contains("`unsafe` block"),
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
            .remove(&("ownership/borrowed_ctx.rs".to_owned(), Kind::Impl));

        let failures = super::compare_operations(&counts);
        let [failure] = failures.as_slice() else {
            panic!("the shortfall is a failure, not a pass: {failures:?}");
        };
        assert!(
            failure.to_string().contains("one fewer is good news"),
            "and it says what to do about it: {failure}"
        );
    }

    #[test]
    fn replacing_an_operation_with_the_same_file_and_kind_is_reported() {
        // A count-only inventory would accept this replacement: both entries
        // are `unsafe` blocks in `ownership/borrowed_ctx.rs`. The AST identity
        // must still reject it.
        let source = fs::read_to_string(
            generated_doc::repo_root()
                .join(super::MIRROR_SRC)
                .join("ownership/borrowed_ctx.rs"),
        )
        .expect("the ownership source is readable");
        let replaced = source.replacen("as_ptr()", "as_ref()", 1);
        assert_ne!(
            source, replaced,
            "the fixture replacement must be observable"
        );
        let counts = scan("ownership/borrowed_ctx.rs", &replaced);

        let failures = super::compare_operations(&counts);
        assert!(
            failures.iter().any(|failure| failure
                .to_string()
                .contains("does not match its recorded AST identity")),
            "same-file/same-kind replacement must be red: {failures:?}"
        );
    }

    #[test]
    fn changing_a_local_safety_rationale_is_reported() {
        let source = fs::read_to_string(
            generated_doc::repo_root()
                .join(super::MIRROR_SRC)
                .join("ownership/borrowed_ctx.rs"),
        )
        .expect("the ownership source is readable");
        let replaced = source.replacen("the pointer is never dereferenced", "a different proof", 1);
        assert_ne!(
            source, replaced,
            "the fixture replacement must be observable"
        );
        let counts = scan("ownership/borrowed_ctx.rs", &replaced);

        let failures = super::compare_operations(&counts);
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
            super::compare_operations(&counts).is_empty(),
            "identity is not a source line or visitor-order contract"
        );
    }

    #[test]
    fn safety_comments_are_collected_without_line_identity() {
        let comments = super::safety_comments(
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
            let failures = super::compare_operations(&counts);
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
            super::compare_operations(&counts).is_empty(),
            "and they agree file by file and kind by kind"
        );
    }

    #[test]
    fn source_identity_includes_directories() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = env::temp_dir().join(format!(
            "atune-unsafe-inventory-{}-{}",
            process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let ownership = root.join("ownership");
        let elsewhere = root.join("elsewhere");
        fs::create_dir_all(&ownership).expect("create ownership fixture directory");
        fs::create_dir_all(&elsewhere).expect("create duplicate-basename fixture directory");
        let source = "// SAFETY: fixture proof.\nunsafe impl Send for BorrowedCtx {}\n";
        fs::write(ownership.join("borrowed_ctx.rs"), source).expect("write recorded-path fixture");
        fs::write(elsewhere.join("borrowed_ctx.rs"), source)
            .expect("write duplicate-basename fixture");

        let counts = super::inventory(&root).expect("fixture sources parse");
        let expected = ("ownership/borrowed_ctx.rs".to_owned(), Kind::Impl);
        let misplaced = ("elsewhere/borrowed_ctx.rs".to_owned(), Kind::Impl);
        assert_eq!(counts.per_file.get(&expected), Some(&1));
        assert_eq!(counts.per_file.get(&misplaced), Some(&1));

        let failures = super::compare_operations(&counts);
        assert!(
            failures.iter().any(|failure| {
                let message = failure.to_string();
                message.contains("elsewhere/borrowed_ctx.rs") && message.contains("unrecorded")
            }),
            "a same-basename operation outside its recorded directory must fail: {failures:?}"
        );

        fs::remove_dir_all(root).expect("remove inventory fixture");
    }

    #[test]
    fn fallback_replacement_is_not_reported_as_unexpected_too() {
        let key = ("fixture.rs".to_owned(), Kind::Block);
        let exact = super::Operation {
            file: "fixture.rs",
            kind: Kind::Block,
            what: "first block",
            identity: "first()",
            reason: "fixture record",
            safety: "first proof",
        };
        let changed = super::Operation {
            file: "fixture.rs",
            kind: Kind::Block,
            what: "second block",
            identity: "recorded()",
            reason: "fixture record",
            safety: "second proof",
        };
        let found_first = super::ObservedOperation {
            file: "fixture.rs".to_owned(),
            kind: Kind::Block,
            identity: "first()".to_owned(),
            safety: Some("first proof".to_owned()),
        };
        let found_changed = super::ObservedOperation {
            file: "fixture.rs".to_owned(),
            kind: Kind::Block,
            identity: "replacement()".to_owned(),
            safety: Some("second proof".to_owned()),
        };
        let expected = [&exact, &changed];
        let actual = [&found_first, &found_changed];
        let mut failures = Vec::new();

        super::compare_operation_group(&key, &expected, &actual, &mut failures);

        let [failure] = failures.as_slice() else {
            panic!("the replacement is one drift, not an extra operation: {failures:?}");
        };
        assert!(
            failure
                .to_string()
                .contains("does not match its recorded AST identity"),
            "the changed record is reported: {failure}"
        );
    }

    #[test]
    fn fallback_search_skips_consumed_operations() {
        let first = super::ObservedOperation {
            file: "fixture.rs".to_owned(),
            kind: Kind::Block,
            identity: "first()".to_owned(),
            safety: Some("first proof".to_owned()),
        };
        let second = super::ObservedOperation {
            file: "fixture.rs".to_owned(),
            kind: Kind::Block,
            identity: "second()".to_owned(),
            safety: Some("second proof".to_owned()),
        };
        let actual = [&first, &second];

        let unused = super::first_unused_operation(&actual, &[true, false]);

        assert_eq!(unused, Some((1, &second)));
    }
}
