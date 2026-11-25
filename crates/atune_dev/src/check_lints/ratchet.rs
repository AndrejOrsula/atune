//! Source suppression ceilings. They only go down as suppressions are removed.

use crate::error::Error;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};
use std::{fs, io};
use syn::parse::Parser;
use syn::punctuated::Punctuated;
use syn::visit::{self, Visit};
use syn::{Attribute, Item, Meta, Token};

/// Maximum number of `#[expect(...)]` attributes.
const EXPECT_CEILING: usize = 415;
/// Maximum number of `too_many_lines` expectations.
const TOO_MANY_LINES_CEILING: usize = 50;
/// Maximum production `too_many_lines` expectations.
const PRODUCTION_TOO_MANY_LINES_CEILING: usize = 21;

/// A ceiling's constant name, the count it bounds, and its value.
type Ceiling = (&'static str, fn(&Counts) -> usize, usize);

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Counts {
    expects: usize,
    too_many: usize,
    production_too_many: usize,
}

pub(super) fn check_tree(root: &Path) -> Result<Option<String>, Vec<Error>> {
    let mut paths = Vec::new();
    if let Err(error) = walk(root, &mut paths) {
        return Err(vec![Error::io(root, error)]);
    }
    paths.sort();
    let mut sources = Vec::new();
    for path in paths {
        match fs::read_to_string(&path) {
            Ok(text) => {
                sources.push((path.strip_prefix(root).unwrap_or(&path).to_path_buf(), text));
            }
            Err(error) => return Err(vec![Error::io(&path, error)]),
        }
    }
    check_sources(sources)
}

fn walk(path: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(path)? {
        let path = entry?.path();
        if path.is_dir() {
            walk(&path, out)?;
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
    Ok(())
}

fn check_sources(sources: Vec<(PathBuf, String)>) -> Result<Option<String>, Vec<Error>> {
    let files = count_sources(sources)?;
    let total = files.values().fold(Counts::default(), |mut sum, c| {
        sum.expects += c.expects;
        sum.too_many += c.too_many;
        sum.production_too_many += c.production_too_many;
        sum
    });
    let checks: [Ceiling; 3] = [
        ("EXPECT_CEILING", |c| c.expects, EXPECT_CEILING),
        (
            "TOO_MANY_LINES_CEILING",
            |c| c.too_many,
            TOO_MANY_LINES_CEILING,
        ),
        (
            "PRODUCTION_TOO_MANY_LINES_CEILING",
            |c| c.production_too_many,
            PRODUCTION_TOO_MANY_LINES_CEILING,
        ),
    ];
    let mut errors = Vec::new();
    let mut notes = Vec::new();
    for (name, field, ceiling) in checks {
        let count = field(&total);
        if count > ceiling {
            let per_file = files
                .iter()
                .filter_map(|(path, c)| {
                    let n = field(c);
                    (n > 0).then(|| format!("{}={n}", path.display()))
                })
                .collect::<Vec<_>>()
                .join(", ");
            errors.push(Error::unclassifiable(
                "check-lints",
                format!("{name} ceiling {ceiling}, count {count}; per-file counts: {per_file}"),
            ));
        } else if count < ceiling {
            notes.push(format!("{name} is {count}; lower ceiling {ceiling}"));
        }
    }
    if errors.is_empty() {
        Ok((!notes.is_empty()).then(|| format!("suppression ratchet: {}", notes.join("; "))))
    } else {
        Err(errors)
    }
}

/// Counts each file's expectations, classifying a file as test code by
/// [`test_files`].
fn count_sources(sources: Vec<(PathBuf, String)>) -> Result<BTreeMap<PathBuf, Counts>, Vec<Error>> {
    let mut parsed = BTreeMap::new();
    let mut errors = Vec::new();
    for (path, text) in sources {
        match syn::parse_file(&text) {
            Ok(file) => {
                parsed.insert(path, file);
            }
            Err(error) => errors.push(Error::unclassifiable(
                "check-lints",
                format!("{}: Rust file did not parse: {error}", path.display()),
            )),
        }
    }
    if !errors.is_empty() {
        return Err(errors);
    }
    let tests = test_files(&parsed);
    let mut files = BTreeMap::new();
    for (path, file) in parsed {
        match count_file(&file, tests.contains(&path)) {
            Ok(counts) => {
                files.insert(path, counts);
            }
            Err(error) => errors.push(Error::unclassifiable(
                "check-lints",
                format!("{}: {error}", path.display()),
            )),
        }
    }
    if errors.is_empty() {
        Ok(files)
    } else {
        Err(errors)
    }
}

/// The files counted as test code: test paths (see [`test_path`]: test, bench
/// and example targets, `tests.rs` and `*_tests.rs`), `#![cfg(test)]` files,
/// and every file that an out-of-line `mod` declared in test code loads,
/// transitively. A declaration is test code when it or an enclosing inline
/// module is `#[cfg(test)]`, or when its file is test code.
fn test_files(files: &BTreeMap<PathBuf, syn::File>) -> BTreeSet<PathBuf> {
    let children = module_children(files);
    let mut tests = initial_test_files(files);
    let mut queue: Vec<PathBuf> = tests.iter().cloned().collect();
    add_test_declared_children(files, &children, &mut tests, &mut queue);
    expand_test_children(files, &children, &mut tests, &mut queue);
    tests
}

fn initial_test_files(files: &BTreeMap<PathBuf, syn::File>) -> BTreeSet<PathBuf> {
    files
        .iter()
        .filter(|(path, file)| test_path(path) || cfg_test(&file.attrs))
        .map(|(path, _)| path.clone())
        .collect()
}

fn add_test_declared_children(
    files: &BTreeMap<PathBuf, syn::File>,
    children: &BTreeMap<&PathBuf, Vec<(PathBuf, bool)>>,
    tests: &mut BTreeSet<PathBuf>,
    queue: &mut Vec<PathBuf>,
) {
    for (child, declared_in_test) in children.values().flatten() {
        if *declared_in_test && files.contains_key(child) && tests.insert(child.clone()) {
            queue.push(child.clone());
        }
    }
}

fn expand_test_children(
    files: &BTreeMap<PathBuf, syn::File>,
    children: &BTreeMap<&PathBuf, Vec<(PathBuf, bool)>>,
    tests: &mut BTreeSet<PathBuf>,
    queue: &mut Vec<PathBuf>,
) {
    while let Some(path) = queue.pop() {
        for (child, _) in children.get(&path).into_iter().flatten() {
            if files.contains_key(child) && tests.insert(child.clone()) {
                queue.push(child.clone());
            }
        }
    }
}

fn module_children(
    files: &BTreeMap<PathBuf, syn::File>,
) -> BTreeMap<&PathBuf, Vec<(PathBuf, bool)>> {
    files
        .iter()
        .map(|(path, file)| {
            let mut out = Vec::new();
            module_files(path, &[], &file.items, false, &mut out);
            (path, out)
        })
        .collect()
}

/// Collects the candidate files of each out-of-line `mod` in `items`, with
/// whether the declaration is under `#[cfg(test)]`. `inline` names the inline
/// modules enclosing `items`. Paths follow the reference's module-path rules:
/// a `#[path]` outside inline modules is relative to the file's directory, and
/// otherwise a module lives under the directory of a `mod.rs`-style file
/// (`lib.rs`, `main.rs`, `mod.rs`, `build.rs`, or a crate root under `bin`,
/// `tests`, `benches` or `examples`), or under one named after any other file.
fn module_files(
    path: &Path,
    inline: &[String],
    items: &[Item],
    in_test: bool,
    out: &mut Vec<(PathBuf, bool)>,
) {
    let dir = path.parent().unwrap_or_else(|| Path::new(""));
    let mod_rs = path.file_name().is_some_and(|name| {
        matches!(
            name.to_str(),
            Some("lib.rs" | "main.rs" | "mod.rs" | "build.rs")
        )
    }) || dir.file_name().is_some_and(|name| {
        matches!(
            name.to_str(),
            Some("bin" | "tests" | "benches" | "examples")
        )
    });
    let mut base = dir.to_path_buf();
    if !mod_rs && let Some(stem) = path.file_stem() {
        base.push(stem);
    }
    base.extend(inline);
    for item in items {
        let Item::Mod(module) = item else { continue };
        module_candidates(path, inline, &base, dir, in_test, module, out);
    }
}

fn module_candidates(
    path: &Path,
    inline: &[String],
    base: &Path,
    dir: &Path,
    in_test: bool,
    module: &syn::ItemMod,
    out: &mut Vec<(PathBuf, bool)>,
) {
    let test = in_test || cfg_test(&module.attrs);
    let name = module.ident.to_string();
    if let Some((_, content)) = &module.content {
        let mut nested = inline.to_vec();
        nested.push(name);
        module_files(path, &nested, content, test, out);
        return;
    }
    let explicit = module_path(module);
    if let Some(explicit) = explicit {
        let from = if inline.is_empty() { dir } else { base };
        out.push((normalize(&from.join(explicit)), test));
    } else {
        out.push((base.join(format!("{name}.rs")), test));
        out.push((base.join(&name).join("mod.rs"), test));
    }
}

fn module_path(module: &syn::ItemMod) -> Option<String> {
    module.attrs.iter().find_map(|attr| match &attr.meta {
        Meta::NameValue(value) if attr.path().is_ident("path") => match &value.value {
            syn::Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(literal),
                ..
            }) => Some(literal.value()),
            _ => None,
        },
        _ => None,
    })
}

/// Resolves `.` and `..` components lexically.
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir
                if matches!(out.components().next_back(), Some(Component::Normal(_))) =>
            {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

fn test_path(path: &Path) -> bool {
    path.file_name().is_some_and(|n| {
        let n = n.to_string_lossy();
        n == "tests.rs" || n.ends_with("_tests.rs")
    }) || path.components().any(|c| {
        matches!(
            c.as_os_str().to_str(),
            Some("tests" | "benches" | "examples")
        )
    })
}
fn cfg_test(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| {
        a.path().is_ident("cfg")
            && matches!(&a.meta, Meta::List(m) if m.tokens.to_string() == "test")
    })
}

/// Whether `path` is exactly `clippy::too_many_lines`.
fn is_too_many_lines(path: &syn::Path) -> bool {
    let mut segments = path.segments.iter().map(|segment| &segment.ident);
    matches!(
        (segments.next(), segments.next(), segments.next()),
        (Some(tool), Some(lint), None) if tool == "clippy" && lint == "too_many_lines"
    )
}

/// Counts every `#[expect]` in a file: on items, and equally on statements,
/// expressions, fields, variants and parameters, which `syn`'s visitor reaches
/// through [`Visit::visit_attribute`]. An expectation inside a macro invocation's
/// tokens is not parsed and so not counted.
///
/// An expectation is production code unless its file is test code by
/// [`test_files`], or it sits on or inside an item marked `#[cfg(test)]`.
struct Counter {
    counts: Counts,
    test_file: bool,
    nested_test: bool,
    errors: Vec<String>,
}
impl Counter {
    fn attr(&mut self, attr: &Attribute) {
        if !attr.path().is_ident("expect") {
            return;
        }
        let metas = match expect_metas(attr) {
            Ok(metas) => metas,
            Err(error) => {
                self.errors.push(error);
                return;
            }
        };
        if !valid_expect_metas(&metas) {
            self.errors
                .push("`expect` arguments are not a lint list".into());
            return;
        }
        self.counts.expects += 1;
        let too_many = metas
            .iter()
            .any(|meta| matches!(meta, Meta::Path(path) if is_too_many_lines(path)));
        if too_many {
            self.counts.too_many += 1;
            if !(self.test_file || self.nested_test) {
                self.counts.production_too_many += 1;
            }
        }
    }
    /// Visits an item with `nested_test` set if the item is `#[cfg(test)]`, so
    /// its own attributes and everything inside it are classified as tests.
    fn with_attrs(&mut self, attrs: &[Attribute], f: impl FnOnce(&mut Self)) {
        let old = self.nested_test;
        self.nested_test |= cfg_test(attrs);
        f(self);
        self.nested_test = old;
    }
}

fn expect_metas(attr: &Attribute) -> Result<Punctuated<Meta, Token![,]>, String> {
    let Meta::List(list) = &attr.meta else {
        return Err("`expect` arguments are not a lint list".into());
    };
    let parser = Punctuated::<Meta, Token![,]>::parse_terminated;
    parser
        .parse2(list.tokens.clone())
        .map_err(|error| format!("`expect` arguments are not a lint list: {error}"))
}

fn valid_expect_metas(metas: &Punctuated<Meta, Token![,]>) -> bool {
    metas.iter().any(|meta| matches!(meta, Meta::Path(_)))
        && metas.iter().all(|meta| match meta {
            Meta::Path(_) => true,
            Meta::NameValue(value) => {
                value.path.is_ident("reason")
                    && matches!(
                        &value.value,
                        syn::Expr::Lit(expression)
                            if matches!(&expression.lit, syn::Lit::Str(_))
                    )
            }
            Meta::List(_) => false,
        })
}
impl<'ast> Visit<'ast> for Counter {
    fn visit_attribute(&mut self, attr: &'ast Attribute) {
        self.attr(attr);
    }
    fn visit_item(&mut self, item: &'ast Item) {
        self.with_attrs(item_attrs(item), |this| visit::visit_item(this, item));
    }
    fn visit_impl_item(&mut self, item: &'ast syn::ImplItem) {
        let attrs: &[Attribute] = match item {
            syn::ImplItem::Const(x) => &x.attrs,
            syn::ImplItem::Fn(x) => &x.attrs,
            syn::ImplItem::Type(x) => &x.attrs,
            syn::ImplItem::Macro(x) => &x.attrs,
            _ => &[],
        };
        self.with_attrs(attrs, |this| visit::visit_impl_item(this, item));
    }
    fn visit_trait_item(&mut self, item: &'ast syn::TraitItem) {
        let attrs: &[Attribute] = match item {
            syn::TraitItem::Const(x) => &x.attrs,
            syn::TraitItem::Fn(x) => &x.attrs,
            syn::TraitItem::Type(x) => &x.attrs,
            syn::TraitItem::Macro(x) => &x.attrs,
            _ => &[],
        };
        self.with_attrs(attrs, |this| visit::visit_trait_item(this, item));
    }
    fn visit_foreign_item(&mut self, item: &'ast syn::ForeignItem) {
        let attrs: &[Attribute] = match item {
            syn::ForeignItem::Fn(x) => &x.attrs,
            syn::ForeignItem::Static(x) => &x.attrs,
            syn::ForeignItem::Type(x) => &x.attrs,
            syn::ForeignItem::Macro(x) => &x.attrs,
            _ => &[],
        };
        self.with_attrs(attrs, |this| visit::visit_foreign_item(this, item));
    }
}

fn item_attrs(item: &Item) -> &[Attribute] {
    match item {
        Item::Const(x) => &x.attrs,
        Item::Enum(x) => &x.attrs,
        Item::ExternCrate(x) => &x.attrs,
        Item::Fn(x) => &x.attrs,
        Item::ForeignMod(x) => &x.attrs,
        Item::Impl(x) => &x.attrs,
        Item::Macro(x) => &x.attrs,
        Item::Mod(x) => &x.attrs,
        Item::Static(x) => &x.attrs,
        Item::Struct(x) => &x.attrs,
        Item::Trait(x) => &x.attrs,
        Item::TraitAlias(x) => &x.attrs,
        Item::Type(x) => &x.attrs,
        Item::Union(x) => &x.attrs,
        Item::Use(x) => &x.attrs,
        _ => &[],
    }
}
fn count_file(file: &syn::File, test_file: bool) -> Result<Counts, String> {
    let mut counter = Counter {
        counts: Counts::default(),
        test_file,
        nested_test: false,
        errors: Vec::new(),
    };
    counter.visit_file(file);
    if counter.errors.is_empty() {
        Ok(counter.counts)
    } else {
        Err(counter.errors.join("; "))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Counts, EXPECT_CEILING, PRODUCTION_TOO_MANY_LINES_CEILING, TOO_MANY_LINES_CEILING,
    };
    use std::path::{Path, PathBuf};
    fn pair(path: &str, text: &str) -> (PathBuf, String) {
        (PathBuf::from(path), text.to_owned())
    }
    /// Counts one file on its own.
    fn count_source(path: &Path, source: &str) -> Result<Counts, String> {
        let mut files = super::count_sources(vec![(path.to_path_buf(), source.to_owned())])
            .map_err(|errors| {
                errors
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join("; ")
            })?;
        Ok(files.remove(path).expect("the file was counted"))
    }
    #[test]
    fn baseline_at_ceiling_passes() {
        let production = "#[expect(clippy::too_many_lines)] fn a() {}\n"
            .repeat(PRODUCTION_TOO_MANY_LINES_CEILING);
        let tests = "#[expect(clippy::too_many_lines)] fn a() {}\n"
            .repeat(TOO_MANY_LINES_CEILING - PRODUCTION_TOO_MANY_LINES_CEILING)
            + &"#[expect(unused)] fn b() {}\n".repeat(EXPECT_CEILING - TOO_MANY_LINES_CEILING);
        assert!(
            super::check_sources(vec![
                pair("src/lib.rs", &production),
                pair("src/tests.rs", &tests)
            ])
            .expect("all three ceilings pass")
            .is_none()
        );
    }
    #[test]
    fn added_suppression_fails() {
        let text = "#[expect(unused)] fn a() {}\n".repeat(EXPECT_CEILING + 1);
        assert!(
            super::check_sources(vec![pair("src/lib.rs", &text)]).unwrap_err()[0]
                .to_string()
                .contains("EXPECT_CEILING")
        );
    }
    #[test]
    fn path_and_cfg_classify_tests() {
        let c=count_source(Path::new("src/lib.rs"),"#[cfg(test)] #[expect(clippy::too_many_lines)] fn a() {} #[expect(clippy::too_many_lines)] fn b() {}").unwrap();
        assert_eq!(
            c,
            Counts {
                expects: 2,
                too_many: 2,
                production_too_many: 1
            }
        );
        assert_eq!(
            count_source(
                Path::new("src/tests.rs"),
                "#[expect(clippy::too_many_lines)] fn a() {}"
            )
            .unwrap()
            .production_too_many,
            0
        );
        let inner = count_source(
            Path::new("src/lib.rs"),
            "mod m { #![expect(unused)] fn f() {} }",
        )
        .unwrap();
        assert_eq!(inner.expects, 1, "inner module expectations count too");
    }
    #[test]
    fn expectations_below_items_count_too() {
        let source = "fn f() {
            #[expect(unused_variables, reason = \"a let\")]
            let x = 1;
            let _ = #[expect(clippy::identity_op, reason = \"an expression\")] (1 * 1);
        }
        struct S {
            #[expect(dead_code, reason = \"a field\")]
            field: u8,
        }
        #[cfg(test)]
        mod tests {
            fn g() {
                #[expect(clippy::too_many_lines, reason = \"nested in a test module\")]
                let _ = || {};
            }
        }";
        let counts = count_source(Path::new("src/lib.rs"), source).unwrap();
        assert_eq!(
            counts,
            Counts {
                expects: 4,
                too_many: 1,
                production_too_many: 0
            }
        );
    }
    #[test]
    fn expectation_attributes_on_less_common_items_count() {
        let source = "#[expect(unused)] extern crate core;\n\
            #[expect(unused)] extern \"C\" {}\n\
            #[expect(unused)] trait Alias = Send;\n\
            #[expect(unused)] union U { field: u8 }";
        let counts = count_source(Path::new("src/lib.rs"), source).unwrap();
        assert_eq!(counts.expects, 4);

        let opaque = syn::File {
            shebang: None,
            frontmatter: None,
            attrs: Vec::new(),
            items: vec![syn::Item::Verbatim("#[expect(unused)]".parse().unwrap())],
        };
        assert_eq!(super::count_file(&opaque, false).unwrap().expects, 0);
    }
    #[test]
    fn files_behind_a_test_module_declaration_are_test_code() {
        let tma = "#[expect(clippy::too_many_lines)] fn a() {}";
        let files = super::count_sources(vec![
            pair(
                "src/lib.rs",
                "#[cfg(test)] mod checks; mod live; #[cfg(test)] #[path = \"../support/help.rs\"] mod help; \
                 mod outer { #[cfg(test)] #[path = \"nested.rs\"] mod n; }",
            ),
            pair("src/checks.rs", &format!("mod deeper; {tma}")),
            pair("src/checks/deeper/mod.rs", tma),
            pair("src/live.rs", &format!("#[cfg(test)] mod inner {{ mod leaf; }} {tma}")),
            pair("src/live/inner/leaf.rs", tma),
            pair("support/help.rs", tma),
            pair("src/outer/nested.rs", tma),
            pair("src/other.rs", tma),
        ])
        .unwrap();
        let production: Vec<_> = files
            .iter()
            .filter(|(_, counts)| counts.production_too_many > 0)
            .map(|(path, _)| path.to_str().unwrap())
            .collect();
        assert_eq!(production, ["src/live.rs", "src/other.rs"]);
        assert_eq!(files.values().map(|c| c.too_many).sum::<usize>(), 7);
    }
    #[test]
    fn malformed_expect_fails_closed() {
        assert!(
            count_source(Path::new("src/lib.rs"), "#[expect(,)] fn a() {}")
                .unwrap_err()
                .contains("not a lint list")
        );
    }
    #[test]
    fn expect_arguments_require_a_lint_and_only_accept_string_reason() {
        assert_eq!(
            count_source(
                Path::new("src/lib.rs"),
                "#[expect(unused, reason = \"documented\")] fn valid() {}",
            )
            .unwrap()
            .expects,
            1
        );

        for source in [
            "#[expect(reason = \"missing lint\")] fn invalid() {}",
            "#[expect(unused, note = \"unknown argument\")] fn invalid() {}",
            "#[expect(unused, reason = 7)] fn invalid() {}",
            "#[expect(unused, reason(\"nested\"))] fn invalid() {}",
        ] {
            assert!(
                count_source(Path::new("src/lib.rs"), source)
                    .unwrap_err()
                    .contains("not a lint list"),
                "expected invalid expect arguments to fail: {source}"
            );
        }
    }
}
