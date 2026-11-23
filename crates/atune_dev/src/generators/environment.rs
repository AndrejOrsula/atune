//! The `environment` generator: `docs/reference/environment.md` from the
//! `env::var` call sites, filtered through an explicit allow-list.
//!
//! **Why an allow-list at all.** The workspace contains both public process
//! contracts and internal test-harness switches: `ATUNE_BLESS_JOURNAL_GOLDEN`
//! regenerates a byte golden, `ATUNE_NFS_*` and `ATUNE_CONC_*` drive multi-process
//! journal tests. Publishing every call site would expose golden-blessing switches,
//! and one that published a curated list would drift the first time a variable was
//! added. The answer is both halves at once, and it is **fail-closed in both
//! directions**:
//!
//! - a variable the code touches and `env_public.toml` does not classify is an
//!   error naming the file and line — it can be neither silently published nor
//!   silently omitted;
//! - a variable `env_public.toml` classifies and the code no longer touches is
//!   *also* an error, so the list cannot outlive what it describes.
//!
//! **Three registries, not one.** "`env::var` call sites" turns out to be the
//! smaller half of the surface. The most user-facing variables of all —
//! `ATUNE_STUDY`, `ATUNE_SEED`, `ATUNE_CHECKPOINT`, `ATUNE_PARAM_<name>` — are the
//! handshake atune *writes* for a trial's child process, and atune never reads
//! them: the user's own script does. They are declared as `pub const ENV_*` in
//! `atune_core::exec`, which is a registry with a doc comment on every entry, so
//! this generator collects
//!
//! 1. `const … : &str = "SHOUTY_NAME"` declarations (the names atune publishes as
//!    API, and the description prose that already sits next to them),
//! 2. `env::var`/`env::var_os` reads,
//! 3. `Command::env` writes,
//!
//! and requires every name from all three to be classified. A read whose variable
//! cannot be determined statically — a helper that takes the key as an argument —
//! is not silently skipped either: its file must be listed as `[[opaque]]` with a
//! reason.
//!
//! **Macro bodies are walked too**, which `syn::visit` does not do on its own: a
//! macro carries a token stream rather than parsed syntax, so a read inside
//! `assert!(…)` or `println!(…)` was invisible to all three registries and to the
//! fail-closed rule that is the point of them. A body that parses as an
//! expression list is visited; one that does not is scanned as text and makes the
//! file opaque if it names `env::var` at all.

use crate::error::{Error, Result};
use crate::generated_doc::GeneratedDoc;
use crate::rust_source::SourceFile;
use crate::{generated_doc, rust_source};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use syn::punctuated::Punctuated;
use syn::visit::Visit;
use syn::{Attribute, Expr, ExprCall, ExprLit, ExprMethodCall, Item, Lit, Macro, Token, visit};
use toml_edit::{DocumentMut, Value};

/// This generator's name, for fail-closed error messages.
const GENERATOR: &str = "environment";

/// The allow-list every read must appear in.
const ALLOW_LIST: &str = "crates/atune_dev/env_public.toml";

/// The directories scanned for call sites: every crate and every example.
///
/// Tests included, deliberately. The harness switches live there, and a variable
/// this generator cannot see is a variable the allow-list cannot classify.
const SCANNED: &[&str] = &["crates", "examples"];

/// Generates the environment-variable reference page.
#[derive(Debug)]
pub struct Environment;

impl GeneratedDoc for Environment {
    fn path(&self) -> &'static str {
        "docs/reference/environment.md"
    }

    fn label(&self) -> &'static str {
        "environment"
    }

    fn render(&self) -> Result<String> {
        let surface = Surface::collect()?;
        let allow_list = AllowList::read()?;
        allow_list.check(&surface)?;
        render_page(&surface, &allow_list)
    }
}

/// One variable, and everything the code says about it.
///
/// Every provenance set is a set of **file paths**, not of line numbers: reporting
/// a line would mean turning on `proc-macro2`'s `span-locations` feature for the
/// whole workspace, and a repository-relative path is enough to walk to — a grep
/// for the variable's own name finds the line, and the path is what a page may
/// cite anyway.
#[derive(Debug, Default)]
struct Variable {
    /// Where a `const` declares its name, with the constant's own identifier.
    declared: BTreeSet<(String, String)>,
    /// The doc comment on that constant, as paragraphs.
    documentation: Vec<String>,
    /// The files that read it.
    read: BTreeSet<String>,
    /// The files that set it on a child process.
    written: BTreeSet<String>,
}

/// Everything the workspace says about environment variables.
#[derive(Debug, Default)]
struct Surface {
    /// Every variable, by name.
    variables: BTreeMap<String, Variable>,
    /// The files with a read whose variable is decided at run time.
    opaque: BTreeSet<String>,
}

impl Surface {
    /// Scans the workspace.
    fn collect() -> Result<Self> {
        let mut surface = Self::default();
        let mut files = Vec::new();
        for directory in SCANNED {
            files.extend(rust_source::walk_all(GENERATOR, directory)?);
        }

        // Two passes: a `const` may be used in a file other than the one that
        // declares it, so every declaration has to be known before the call
        // sites are resolved.
        let constants = collect_constants(&files, &mut surface)?;
        collect_usages(&files, &constants, &mut surface);
        Ok(surface)
    }
}

fn collect_constants(
    files: &[SourceFile],
    surface: &mut Surface,
) -> Result<BTreeMap<String, BTreeSet<String>>> {
    let mut constants: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for file in files {
        for (identifier, value, attrs) in string_constants(&file.file) {
            if !is_env_name(&value) {
                continue;
            }
            constants
                .entry(identifier.clone())
                .or_default()
                .insert(value.clone());
            let variable = surface.variables.entry(value).or_default();
            variable.declared.insert((file.path.clone(), identifier));
            if variable.documentation.is_empty() {
                variable.documentation = rust_source::doc_paragraphs(GENERATOR, &attrs)?;
            }
        }
    }
    Ok(constants)
}

fn collect_usages(
    files: &[SourceFile],
    constants: &BTreeMap<String, BTreeSet<String>>,
    surface: &mut Surface,
) {
    for file in files {
        let mut scan = Scan {
            constants,
            reads: BTreeSet::new(),
            writes: BTreeSet::new(),
            opaque: false,
        };
        scan.visit_file(&file.file);
        for name in scan.reads {
            surface
                .variables
                .entry(name)
                .or_default()
                .read
                .insert(file.path.clone());
        }
        for name in scan.writes {
            surface
                .variables
                .entry(name)
                .or_default()
                .written
                .insert(file.path.clone());
        }
        if scan.opaque {
            surface.opaque.insert(file.path.clone());
        }
    }
}

/// Does this string literal look like an environment variable's name?
///
/// Shouty snake case, and `ATUNE_PARAM_` — a *prefix* — is deliberately allowed to
/// end with its separator. Restricting the shape is what keeps the scan from
/// treating every string constant in the workspace as a variable; nothing else in
/// the tree is spelled this way (measured: 12 matches, all of them real).
fn is_env_name(value: &str) -> bool {
    !value.is_empty()
        && value.starts_with(|first: char| first.is_ascii_uppercase())
        && value
            .chars()
            .all(|character| character.is_ascii_uppercase() || matches!(character, '0'..='9' | '_'))
}

/// Every `const`/`static` of type `&str` in a file, with its documentation.
fn string_constants(file: &syn::File) -> Vec<(String, String, Vec<Attribute>)> {
    rust_source::items_including_tests(file)
        .into_iter()
        .filter_map(|item| {
            let (identifier, expression, attrs) = match item {
                Item::Const(declaration) => (
                    declaration.ident.to_string(),
                    declaration.expr.as_ref(),
                    declaration.attrs.clone(),
                ),
                Item::Static(declaration) => (
                    declaration.ident.to_string(),
                    declaration.expr.as_ref(),
                    declaration.attrs.clone(),
                ),
                _ => return None,
            };
            let Expr::Lit(ExprLit {
                lit: Lit::Str(value),
                ..
            }) = expression
            else {
                return None;
            };
            Some((identifier, value.value(), attrs))
        })
        .collect()
}

/// One file's call sites.
struct Scan<'constants> {
    /// Every `&str` constant in the workspace, by identifier.
    constants: &'constants BTreeMap<String, BTreeSet<String>>,
    /// `env::var` reads whose variable is known.
    reads: BTreeSet<String>,
    /// `Command::env` writes whose variable is known.
    writes: BTreeSet<String>,
    /// Whether the file holds a read whose variable is not known statically.
    opaque: bool,
}

impl Scan<'_> {
    /// The variable an argument names, if it can be known without running.
    fn resolve(&self, argument: &Expr) -> Option<String> {
        match argument {
            Expr::Lit(ExprLit {
                lit: Lit::Str(value),
                ..
            }) => Some(value.value()),
            Expr::Reference(reference) => self.resolve(&reference.expr),
            Expr::Path(path) => {
                let identifier = path.path.segments.last()?.ident.to_string();
                let values = self.constants.get(&identifier)?;
                // Two constants of the same name with different values: the
                // generator cannot tell which one this call means.
                match values.iter().next() {
                    Some(only) if values.len() == 1 => Some(only.clone()),
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

impl Visit<'_> for Scan<'_> {
    fn visit_expr_call(&mut self, call: &ExprCall) {
        if let Expr::Path(function) = call.func.as_ref() {
            let segments: Vec<String> = function
                .path
                .segments
                .iter()
                .map(|segment| segment.ident.to_string())
                .collect();
            let reads = matches!(segments.last().map(String::as_str), Some("var" | "var_os"))
                && segments.len() >= 2
                && segments[segments.len() - 2] == "env";
            if reads {
                match call.args.first().and_then(|first| self.resolve(first)) {
                    Some(name) => {
                        self.reads.insert(name);
                    }
                    None => self.opaque = true,
                }
            }
        }
        visit::visit_expr_call(self, call);
    }

    fn visit_expr_method_call(&mut self, call: &ExprMethodCall) {
        // `Command::env(key, value)` and the executor's `CommandTemplate::env`,
        // which forwards to it. Two arguments, so `envs(…)` and `env_clear()` are
        // not mistaken for it. A write whose name is built at run time —
        // `format!("{prefix}{name}")` for the exported parameters — is *not*
        // opaque in the fail-closed sense: the prefix it is built from is a
        // documented constant, and setting a variable cannot introduce an input
        // the reader has to be warned about the way reading one can.
        if call.method == "env"
            && call.args.len() == 2
            && let Some(name) = call.args.first().and_then(|first| self.resolve(first))
            && is_env_name(&name)
        {
            self.writes.insert(name);
        }
        visit::visit_expr_method_call(self, call);
    }

    fn visit_macro(&mut self, mac: &Macro) {
        // **A macro body is a token stream, and `syn::visit` does not walk into
        // one.** Every read inside `assert!(env::var("X").is_ok())`,
        // `println!("{}", env::var("Y")?)` or a `matches!` arm was therefore
        // invisible to all three registries: the rule "an unclassified variable is an
        // error" held only for the syntax the walk happens to reach, so the
        // generator's own bite test passed or failed depending on where the call
        // was written.
        //
        // Most macro bodies are comma-separated expressions, which parse. Those are
        // visited exactly as though they had been written outside the macro, so a
        // read in one is resolved rather than merely noticed.
        if let Ok(arguments) = mac.parse_body_with(Punctuated::<Expr, Token![,]>::parse_terminated)
        {
            for argument in &arguments {
                visit::visit_expr(self, argument);
            }
            return;
        }
        // The rest — `matches!(x, Some(_))`, `vec![a; n]`, a `macro_rules!`
        // definition — are not expression lists. Fail closed on the text instead:
        // a body that names `env::var` at all makes the file opaque, which the allow-list
        // already requires an `[[opaque]]` entry and a reason for. `env!` is the
        // compile-time macro and is a different thing entirely, so the match is on
        // the two-segment path rather than on the word.
        let tokens = mac.tokens.to_string();
        if tokens.contains("env :: var") || tokens.contains("env::var") {
            self.opaque = true;
        }
    }
}

/// `env_public.toml`, parsed.
#[derive(Debug)]
struct AllowList {
    /// The published variables, in the order the file lists them — which is the
    /// order of the page, so the file is also the page's outline.
    public: Vec<PublicEntry>,
    /// Names the code touches that are deliberately not published.
    internal: Vec<String>,
    /// Files whose reads are dynamic, with the reason each is allowed to be.
    opaque: Vec<(String, String)>,
}

/// One published variable.
#[derive(Debug)]
struct PublicEntry {
    /// The variable's name.
    name: String,
    /// Its description, for a variable no documented constant declares.
    summary: Option<String>,
}

impl AllowList {
    /// Reads and validates the shape of `env_public.toml`.
    fn read() -> Result<Self> {
        let source = fs::read_to_string(generated_doc::repo_root().join(ALLOW_LIST))
            .map_err(|io| Error::io(Path::new(ALLOW_LIST), io))?;
        let document: DocumentMut = source.parse().map_err(|error| {
            Error::unclassifiable(
                GENERATOR,
                format!("{ALLOW_LIST} is not valid TOML: {error}"),
            )
        })?;

        let internal = string_array(&document, "internal")?;
        let public = read_public_entries(&document)?;
        let opaque = read_opaque_entries(&document)?;
        Ok(Self {
            public,
            internal,
            opaque,
        })
    }

    /// Every name it classifies.
    fn classified(&self) -> BTreeSet<&str> {
        self.public
            .iter()
            .map(|entry| entry.name.as_str())
            .chain(self.internal.iter().map(String::as_str))
            .collect()
    }

    /// The allow-list rule, both ways round.
    ///
    /// # Errors
    ///
    /// [`Error::Unclassifiable`] for a variable the code touches and this file does
    /// not classify, for an entry naming a variable the code no longer touches, for
    /// a dynamic read in a file that is not listed as `[[opaque]]`, and for an
    /// `[[opaque]]` entry that matches no dynamic read.
    fn check(&self, surface: &Surface) -> Result<()> {
        let classified = self.classified();
        for (name, variable) in &surface.variables {
            if classified.contains(name.as_str()) {
                continue;
            }
            let where_ = variable
                .read
                .iter()
                .chain(&variable.written)
                .chain(variable.declared.iter().map(|(path, _)| path))
                .next()
                .cloned()
                .unwrap_or_else(|| "the workspace".to_owned());
            return Err(Error::unclassifiable(
                GENERATOR,
                format!(
                    "`{name}` ({where_}) is in neither the `[[public]]` entries nor the `internal` \
                     list of {ALLOW_LIST}, so this page can neither publish it nor leave it out; \
                     add it to one of them"
                ),
            ));
        }
        for name in classified {
            if !surface.variables.contains_key(name) {
                return Err(Error::unclassifiable(
                    GENERATOR,
                    format!(
                        "{ALLOW_LIST} classifies `{name}`, which nothing in the workspace declares, \
                         reads or sets; remove the entry rather than documenting a variable that no \
                         longer exists"
                    ),
                ));
            }
        }
        for path in &surface.opaque {
            if !self.opaque.iter().any(|(listed, _)| listed == path) {
                return Err(Error::unclassifiable(
                    GENERATOR,
                    format!(
                        "{path} reads an environment variable whose name is decided at run time, so \
                         this generator cannot classify it; add an `[[opaque]]` entry for the file \
                         to {ALLOW_LIST} with the reason it has to be dynamic"
                    ),
                ));
            }
        }
        for (path, _) in &self.opaque {
            if !surface.opaque.contains(path) {
                return Err(Error::unclassifiable(
                    GENERATOR,
                    format!(
                        "{ALLOW_LIST} excuses `{path}` from static classification, but every read \
                         in it is now resolvable; drop the `[[opaque]]` entry"
                    ),
                ));
            }
        }
        Ok(())
    }
}

fn read_public_entries(document: &DocumentMut) -> Result<Vec<PublicEntry>> {
    let mut public = Vec::new();
    for entry in array_of_tables(document, "public")? {
        let name = required_string(&entry, "public", "name")?;
        let summary = match entry.get("summary") {
            Some(item) => Some(as_string(item, "public", "summary")?),
            None => None,
        };
        public.push(PublicEntry { name, summary });
    }
    Ok(public)
}

fn read_opaque_entries(document: &DocumentMut) -> Result<Vec<(String, String)>> {
    let mut opaque = Vec::new();
    for entry in array_of_tables(document, "opaque")? {
        opaque.push((
            required_string(&entry, "opaque", "path")?,
            required_string(&entry, "opaque", "reason")?,
        ));
    }
    Ok(opaque)
}

/// Writes the page.
fn render_page(surface: &Surface, allow_list: &AllowList) -> Result<String> {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "atune publishes **{}** environment variables. The other {} the code touches are \
         test-harness switches — golden-blessing flags and multi-process test fixtures — and are \
         deliberately absent: `{ALLOW_LIST}` classifies every one of them, and a variable in \
         neither list fails the build rather than guessing.\n",
        allow_list.public.len(),
        allow_list.internal.len()
    );
    let _ = writeln!(
        out,
        "Most of these are the **handshake**: the values atune sets on a trial's child process, for \
         the program being tuned to read. A script that reads them needs no atune library at all.\n"
    );

    for entry in &allow_list.public {
        let variable = surface.variables.get(&entry.name).ok_or_else(|| {
            Error::unclassifiable(
                GENERATOR,
                format!("`{}` is not in the scanned surface", entry.name),
            )
        })?;
        // A name that ends in its separator is a prefix, not a variable:
        // `ATUNE_PARAM_lr` is what a child actually sees.
        let prefix = if entry.name.ends_with('_') {
            " (a prefix)"
        } else {
            ""
        };
        let _ = writeln!(out, "### `{}`{prefix}\n", entry.name);
        if let Some(provenance) = provenance(variable) {
            let _ = writeln!(out, "{provenance}\n");
        }
        for paragraph in description(entry, variable)? {
            let _ = writeln!(out, "{paragraph}\n");
        }
    }
    Ok(out)
}

/// The sentence saying who sets a variable and who reads it.
///
/// Only `src/` paths: a test that sets `ATUNE_TRIAL` to check the handshake is not
/// something a reader of the reference needs, and citing the test file would make
/// the page look like it documents the test suite.
fn provenance(variable: &Variable) -> Option<String> {
    let declaring: BTreeSet<&String> = variable
        .declared
        .iter()
        .map(|(path, _)| path)
        .filter(|path| path.contains("/src/"))
        .collect();
    // A path already cited as the declaration is not cited again: every one of
    // the handshake variables is declared and set in the same file, and naming it
    // twice in one sentence reads like a mistake.
    let shipped = |paths: &BTreeSet<String>| -> String {
        paths
            .iter()
            .filter(|path| path.contains("/src/") && !declaring.contains(path))
            .map(|path| format!("`{path}`"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let touched = |paths: &BTreeSet<String>| paths.iter().any(|path| path.contains("/src/"));

    let mut clauses: Vec<String> = Vec::new();
    let declared: Vec<String> = variable
        .declared
        .iter()
        .filter(|(path, _)| path.contains("/src/"))
        .map(|(path, identifier)| format!("`{identifier}` in `{path}`"))
        .collect();
    if !declared.is_empty() {
        clauses.push(format!("declared as {}", declared.join(", ")));
    }
    let written = shipped(&variable.written);
    if !written.is_empty() {
        clauses.push(format!("set by atune in {written}"));
    } else if touched(&variable.written) {
        clauses.push("set by atune on a trial's child process".to_owned());
    }
    let read = shipped(&variable.read);
    if !read.is_empty() {
        clauses.push(format!("read by atune in {read}"));
    } else if touched(&variable.read) {
        clauses.push("read by atune in the same file".to_owned());
    }
    if clauses.is_empty() {
        return None;
    }
    let mut sentence = clauses.join("; ");
    if let Some(first) = sentence.get_mut(0..1) {
        first.make_ascii_uppercase();
    }
    sentence.push('.');
    Some(sentence)
}

/// A variable's description, from the code where the code has one.
///
/// # Errors
///
/// [`Error::Unclassifiable`] when there is no description, and — the other half of
/// the same rule — when there are two. A `summary` in the allow-list beside a
/// documented constant is exactly the second copy that goes stale, so it is refused
/// rather than preferred.
fn description(entry: &PublicEntry, variable: &Variable) -> Result<Vec<String>> {
    match (&entry.summary, variable.documentation.is_empty()) {
        (Some(_), false) => Err(Error::unclassifiable(
            GENERATOR,
            format!(
                "`{}` has a `summary` in {ALLOW_LIST} *and* a doc comment on the constant that \
                 declares it; delete the `summary` — the description belongs next to the code that \
                 uses the variable",
                entry.name
            ),
        )),
        (_, false) => Ok(variable.documentation.clone()),
        (Some(summary), true) => Ok(vec![summary.clone()]),
        (None, true) => Err(Error::unclassifiable(
            GENERATOR,
            format!(
                "`{}` has no description: no documented constant declares it, and its `[[public]]` \
                 entry in {ALLOW_LIST} carries no `summary`",
                entry.name
            ),
        )),
    }
}

/// A top-level array of strings.
fn string_array(document: &DocumentMut, key: &str) -> Result<Vec<String>> {
    let Some(item) = document.get(key) else {
        return Ok(Vec::new());
    };
    let array = item.as_array().ok_or_else(|| {
        Error::unclassifiable(
            GENERATOR,
            format!("`{key}` in {ALLOW_LIST} is not an array of strings"),
        )
    })?;
    let mut values = Vec::with_capacity(array.len());
    for value in array {
        values.push(
            value
                .as_str()
                .ok_or_else(|| {
                    Error::unclassifiable(
                        GENERATOR,
                        format!("`{key}` in {ALLOW_LIST} holds a non-string value"),
                    )
                })?
                .to_owned(),
        );
    }
    Ok(values)
}

/// A top-level `[[key]]` array of tables, as key/value maps.
fn array_of_tables(document: &DocumentMut, key: &str) -> Result<Vec<BTreeMap<String, Value>>> {
    let Some(item) = document.get(key) else {
        return Ok(Vec::new());
    };
    let tables = item.as_array_of_tables().ok_or_else(|| {
        Error::unclassifiable(
            GENERATOR,
            format!("`{key}` in {ALLOW_LIST} is not a `[[{key}]]` array of tables"),
        )
    })?;
    Ok(tables
        .iter()
        .map(|table| {
            table
                .iter()
                .filter_map(|(name, item)| {
                    item.as_value()
                        .map(|value| (name.to_owned(), value.clone()))
                })
                .collect()
        })
        .collect())
}

/// One required string field of an entry.
fn required_string(entry: &BTreeMap<String, Value>, table: &str, field: &str) -> Result<String> {
    let value = entry.get(field).ok_or_else(|| {
        Error::unclassifiable(
            GENERATOR,
            format!("a `[[{table}]]` entry in {ALLOW_LIST} has no `{field}`"),
        )
    })?;
    as_string(value, table, field)
}

/// A TOML value as a string, or a fail-closed error.
fn as_string(value: &Value, table: &str, field: &str) -> Result<String> {
    value.as_str().map(ToOwned::to_owned).ok_or_else(|| {
        Error::unclassifiable(
            GENERATOR,
            format!("`{field}` of a `[[{table}]]` entry in {ALLOW_LIST} is not a string"),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::{AllowList, Environment, Scan, Surface};
    use crate::generated_doc::GeneratedDoc;
    use std::collections::{BTreeMap, BTreeSet};
    use syn::visit::Visit;

    /// One synthetic source's call sites, as the real scan would see them.
    fn scan(source: &str) -> (BTreeSet<String>, BTreeSet<String>, bool) {
        let file = syn::parse_file(source).unwrap();
        let constants = BTreeMap::new();
        let mut scan = Scan {
            constants: &constants,
            reads: BTreeSet::new(),
            writes: BTreeSet::new(),
            opaque: false,
        };
        scan.visit_file(&file);
        (scan.reads, scan.writes, scan.opaque)
    }

    #[test]
    fn a_read_inside_a_macro_is_seen_rather_than_walked_past() {
        // `syn::visit` does not descend into a macro's token stream, so every one of
        // these was invisible to the rule "an unclassified variable is an error" — the
        // rule held only for the syntax the walk happens to reach, which nothing
        // states and no reader would guess. Nothing in the tree writes one
        // today, which is exactly why this needs a synthetic source: the fix is
        // unexercised and would otherwise be untested.
        let (reads, _, opaque) = scan(
            r#"
            fn f() {
                assert!(std::env::var("ATUNE_ONE").is_ok());
                println!("{}", std::env::var("ATUNE_TWO").unwrap());
            }
            "#,
        );
        assert!(reads.contains("ATUNE_ONE"), "{reads:?}");
        assert!(reads.contains("ATUNE_TWO"), "{reads:?}");
        assert!(!opaque, "both are resolvable, so neither is opaque");
    }

    #[test]
    fn a_read_in_a_macro_body_that_is_not_an_expression_list_fails_closed() {
        // `vec![expr; n]` is separated by `;`, so it is not a `Punctuated<Expr,
        // Comma>` and the resolvable path is unavailable. The file is marked opaque
        // instead — which the allow-list already requires an `[[opaque]]` entry and a reason
        // for. Fail-closed beats a read silently absent from a page claiming to
        // list them all. (A `matches!` arm, by contrast, *does* parse as an
        // expression list — `Ok(_)` is an expression to syn — so its read is
        // resolved outright.)
        let (reads, _, opaque) = scan(
            r#"
            fn f() -> Vec<bool> {
                vec![std::env::var("ATUNE_THREE").is_ok(); 3]
            }
            "#,
        );
        assert!(reads.is_empty(), "{reads:?}");
        assert!(opaque, "an unparsable body naming `env::var` is opaque");
    }

    #[test]
    fn the_compile_time_env_macro_is_not_mistaken_for_a_read() {
        // `env!("CARGO_PKG_VERSION")` is resolved by the compiler and is not a
        // runtime input, so the text fallback matches the two-segment path rather
        // than the word.
        let (reads, _, opaque) = scan(
            r#"
            fn f() -> &'static str {
                concat!("v", env!("CARGO_PKG_VERSION"))
            }
            "#,
        );
        assert!(reads.is_empty(), "{reads:?}");
        assert!(!opaque, "a compile-time `env!` makes nothing opaque");
    }

    #[test]
    fn the_scan_finds_both_directions_of_the_handshake() {
        let surface = Surface::collect().unwrap();
        let study = &surface.variables["ATUNE_STUDY"];
        assert!(!study.declared.is_empty(), "declared as a `pub const`");
        assert!(
            study
                .written
                .contains("crates/atune_core/src/exec/environment.rs"),
            "set on the child: {:?}",
            study.written
        );
        let journal = &surface.variables["ATUNE_JOURNAL"];
        assert!(
            journal.read.contains("crates/atune_cli/src/common.rs"),
            "read by the CLI: {:?}",
            journal.read
        );
    }

    #[test]
    fn every_variable_the_tree_touches_is_classified() {
        let surface = Surface::collect().unwrap();
        AllowList::read().unwrap().check(&surface).unwrap();
    }

    #[test]
    fn the_harness_switches_are_seen_but_not_published() {
        let surface = Surface::collect().unwrap();
        let allow_list = AllowList::read().unwrap();
        for switch in [
            "ATUNE_BLESS_JOURNAL_GOLDEN",
            "ATUNE_BENCH_BLESS",
            "ATUNE_NFS_ROLE",
            "ATUNE_CONC_ROLE",
        ] {
            assert!(surface.variables.contains_key(switch), "{switch} unseen");
            assert!(
                allow_list.internal.iter().any(|name| name == switch),
                "{switch} not marked internal"
            );
        }
        let rendered = Environment.render().unwrap();
        for family in ["_BLESS", "_NFS_", "_CONC_"] {
            assert!(!rendered.contains(family), "{family} reached the page");
        }
    }

    #[test]
    fn a_name_shape_is_what_keeps_the_scan_honest() {
        assert!(super::is_env_name("ATUNE_STUDY"));
        assert!(super::is_env_name("ATUNE_PARAM_"));
        assert!(!super::is_env_name("atune.tpe.v1"));
        assert!(!super::is_env_name("0.0.0-GOLDEN"));
        assert!(!super::is_env_name(""));
    }
}
