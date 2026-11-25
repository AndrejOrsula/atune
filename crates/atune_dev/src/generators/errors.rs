//! The `errors` generator: `docs/reference/errors.md` from the `Error` enum.
//!
//! The source of truth is `crates/atune_core/src/error.rs` — the enum itself,
//! its `thiserror` messages and its doc comments. It is `atune_core::Error`,
//! and `atune::Error` is a re-export of it, so the published surface has exactly
//! one error type and this page documents it. `atune_cli`'s `CliError` is
//! deliberately absent: it is `pub(crate)`, not API, and the user-visible half of
//! it is the exit code, which belongs to the CLI reference.
//!
//! **Why a source parse and not reflection.** A `#[error("…")]` message is a
//! compile-time template. At runtime only its *rendered* form exists, and only for
//! a variant somebody constructed — `Display` can show the message for one
//! concrete unknown parameter, but nothing can recover the template with its
//! placeholder still in it, which is what a catalog must print. `syn` reads the
//! registry the code already keeps, the same way `atune_derive` reads a struct.
//!
//! Fail-closed, like every generator: a variant whose message is not a literal template, or
//! that is gated by a `#[cfg]` this generator has no rule for, stops the run.

use crate::error::{Error, Result};
use crate::generated_doc::GeneratedDoc;
use crate::{generated_doc, markdown};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use syn::punctuated::Punctuated;
use syn::{Attribute, Expr, ExprLit, Fields, Item, ItemEnum, Lit, Meta, Token, Variant};

/// This generator's name, for fail-closed error messages.
const GENERATOR: &str = "errors";

/// The file that owns the error registry.
const SOURCE: &str = "crates/atune_core/src/error.rs";

/// The enum documented by the page.
const ENUM: &str = "Error";

/// Generates the error catalog page.
#[derive(Debug)]
pub struct ErrorCatalog;

impl GeneratedDoc for ErrorCatalog {
    fn path(&self) -> &'static str {
        "docs/reference/errors.md"
    }

    fn label(&self) -> &'static str {
        "errors"
    }

    fn render(&self) -> Result<String> {
        let source = fs::read_to_string(generated_doc::repo_root().join(SOURCE))
            .map_err(|io| Error::io(Path::new(SOURCE), io))?;
        let parsed = syn::parse_file(&source).map_err(|error| {
            Error::unclassifiable(GENERATOR, format!("{SOURCE} does not parse: {error}"))
        })?;
        let declaration = parsed
            .items
            .iter()
            .find_map(|item| match item {
                Item::Enum(declaration) if declaration.ident == ENUM => Some(declaration),
                _ => None,
            })
            .ok_or_else(|| {
                Error::unclassifiable(
                    GENERATOR,
                    format!("{SOURCE} declares no `enum {ENUM}`; the catalog has no source"),
                )
            })?;

        render_enum(declaration)
    }
}

/// Writes the whole catalog.
fn render_enum(declaration: &ItemEnum) -> Result<String> {
    let mut out = String::new();
    let exhaustive = declaration
        .attrs
        .iter()
        .any(|attr| attr.path().is_ident("non_exhaustive"));

    let _ = writeln!(
        out,
        "`atune_core::Error` — re-exported as `atune::Error` — has {} variants, \
         declared in `{SOURCE}`.{}\n",
        declaration.variants.len(),
        if exhaustive {
            " The enum is `#[non_exhaustive]`: matching on it needs a wildcard arm, and a new \
             variant is not a breaking change."
        } else {
            ""
        }
    );

    for variant in &declaration.variants {
        render_variant(&mut out, variant)?;
    }
    Ok(out)
}

/// Writes one variant: its message template, its documentation, its payload.
fn render_variant(out: &mut String, variant: &Variant) -> Result<()> {
    reject_conditional(variant)?;
    let name = variant.ident.to_string();

    let _ = writeln!(out, "### `Error::{name}`\n");
    match message(variant)? {
        Message::Template(template) => {
            let _ = writeln!(out, "**Message:** {}\n", markdown::code_span(&template));
        }
        Message::Transparent => {
            let _ = writeln!(
                out,
                "**Message:** the wrapped error's own, forwarded unchanged \
                 (`#[error(transparent)]`).\n"
            );
        }
    }
    for paragraph in documentation(&variant.attrs)? {
        let _ = writeln!(out, "{paragraph}\n");
    }
    render_payload(out, &variant.fields)?;
    Ok(())
}

/// Writes the variant's fields, when they carry information a reader needs.
fn render_payload(out: &mut String, fields: &Fields) -> Result<()> {
    let named = matches!(fields, Fields::Named(_));
    let documented: Vec<(String, Vec<String>)> = fields
        .iter()
        .enumerate()
        .map(|(index, field)| {
            Ok((
                field
                    .ident
                    .as_ref()
                    .map_or_else(|| format!("{index}"), ToString::to_string),
                documentation(&field.attrs)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;

    if omit_payload_docs(named, &documented) {
        render_source(out, fields);
        return Ok(());
    }

    render_documented_fields(out, &documented);
    render_source(out, fields);
    Ok(())
}

fn omit_payload_docs(named: bool, documented: &[(String, Vec<String>)]) -> bool {
    // An undocumented tuple payload adds nothing the message template did not
    // already show as `{0}`; a named one is still worth listing.
    (!named && documented.iter().all(|(_, docs)| docs.is_empty())) || documented.is_empty()
}

fn render_documented_fields(out: &mut String, documented: &[(String, Vec<String>)]) {
    let _ = writeln!(out, "**Fields**\n");
    for (name, docs) in documented {
        match docs.first() {
            Some(summary) => {
                let _ = writeln!(out, "- `{name}` — {summary}");
            }
            None => {
                let _ = writeln!(out, "- `{name}`");
            }
        }
        for extra in docs.iter().skip(1) {
            let _ = writeln!(out, "\n    {extra}");
        }
    }
    out.push('\n');
}

/// Notes that the variant keeps the error that caused it.
fn render_source(out: &mut String, fields: &Fields) {
    let wraps = fields.iter().any(|field| {
        field
            .attrs
            .iter()
            .any(|attr| attr.path().is_ident("source") || attr.path().is_ident("from"))
    });
    if wraps {
        let _ = writeln!(
            out,
            "Keeps the underlying error as its `source`, so the whole cause chain survives.\n"
        );
    }
}

/// A variant's `thiserror` message.
enum Message {
    /// A literal template, `{0}`/`{field}` placeholders included.
    Template(String),
    /// `#[error(transparent)]`: the source's message, forwarded.
    Transparent,
}

/// Reads the `#[error(…)]` attribute of one variant.
fn message(variant: &Variant) -> Result<Message> {
    let attribute = variant
        .attrs
        .iter()
        .find(|attr| attr.path().is_ident("error"))
        .ok_or_else(|| {
            Error::unclassifiable(
                GENERATOR,
                format!(
                    "`{}::{}` has no `#[error(…)]` attribute, so it has no message to document",
                    ENUM, variant.ident
                ),
            )
        })?;

    let arguments = attribute
        .parse_args_with(Punctuated::<Expr, Token![,]>::parse_terminated)
        .map_err(|error| {
            Error::unclassifiable(
                GENERATOR,
                format!(
                    "`{}::{}`'s `#[error(…)]` does not parse: {error}",
                    ENUM, variant.ident
                ),
            )
        })?;

    match arguments.first() {
        Some(Expr::Lit(ExprLit {
            lit: Lit::Str(template),
            ..
        })) => Ok(Message::Template(template.value())),
        Some(Expr::Path(path)) if path.path.is_ident("transparent") => Ok(Message::Transparent),
        _ => Err(Error::unclassifiable(
            GENERATOR,
            format!(
                "`{}::{}`'s message is neither a string literal nor `transparent`; the catalog \
                 will not guess at it",
                ENUM, variant.ident
            ),
        )),
    }
}

/// Refuses a variant whose presence depends on a `cfg`.
///
/// No variant is conditional today. When one is, its gate belongs on the page —
/// and deciding how to say it is a documentation decision, not something this
/// generator should improvise by dropping the gate and publishing the variant as
/// though it were always there.
fn reject_conditional(variant: &Variant) -> Result<()> {
    if variant.attrs.iter().any(|attr| attr.path().is_ident("cfg")) {
        return Err(Error::unclassifiable(
            GENERATOR,
            format!(
                "`{}::{}` is behind a `#[cfg]`; teach the `errors` generator how to show a gated \
                 variant before adding one",
                ENUM, variant.ident
            ),
        ));
    }
    Ok(())
}

/// The doc comment on an item, as Markdown paragraphs.
///
/// Reference definitions are resolved before the intra-doc rewrite, the way
/// `space_dsl` and `journal` do it and this generator did not. A variant that
/// wrote `` [`Space`] `` in its prose and put `` [`Space`]: https://docs.rs/atune ``
/// on a line of its own — rustdoc's ordinary spelling, and the only one that keeps
/// a long URL out of the sentence — had the definition published as a stray
/// paragraph and the shortcut stripped to a bare code span by
/// [`markdown::strip_intra_doc_links`]: the link silently became text, on a page
/// nothing else validates. No variant writes one today, which is why the
/// gap was invisible; the next one to would have found out on the published page.
fn documentation(attrs: &[Attribute]) -> Result<Vec<String>> {
    let mut lines: Vec<String> = Vec::new();
    let doc_attrs = attrs.iter().filter(|attr| attr.path().is_ident("doc"));
    for attr in doc_attrs {
        let Meta::NameValue(pair) = &attr.meta else {
            continue;
        };
        let Expr::Lit(ExprLit {
            lit: Lit::Str(line),
            ..
        }) = &pair.value
        else {
            continue;
        };
        let line = line.value();
        lines.push(line.strip_prefix(' ').unwrap_or(&line).to_owned());
    }
    let resolved = markdown::resolve_reference_links(&lines.join("\n"));
    let text = markdown::strip_intra_doc_links(GENERATOR, &resolved)?;
    Ok(markdown::paragraphs(&text))
}

#[cfg(test)]
mod tests {
    use super::ErrorCatalog;
    use crate::generated_doc::GeneratedDoc;
    use syn::{ItemEnum, ItemStruct};

    /// One synthetic item's doc comment, as the page would carry it.
    fn docs_of(source: &str) -> Vec<String> {
        let item: ItemStruct = syn::parse_str(source).unwrap();
        super::documentation(&item.attrs).unwrap()
    }

    /// One variant's payload, as the page would render it.
    fn payload_of(source: &str) -> String {
        let declaration: ItemEnum = syn::parse_str(source).unwrap();
        let variant = declaration.variants.first().unwrap();
        let mut output = String::new();
        super::render_payload(&mut output, &variant.fields).unwrap();
        output
    }

    #[test]
    fn undocumented_tuple_payload_does_not_add_a_fields_section() {
        let payload = payload_of("enum Payload { Tuple(i32) }");
        assert_eq!(payload, "");
    }

    #[test]
    fn undocumented_named_payload_keeps_its_field_name() {
        let payload = payload_of("enum Payload { Named { value: i32 } }");
        assert_eq!(payload, "**Fields**\n\n- `value`\n\n");
    }

    #[test]
    fn empty_named_payload_does_not_add_an_empty_fields_section() {
        let payload = payload_of("enum Payload { Empty {} }");
        assert_eq!(payload, "");
    }

    #[test]
    fn a_reference_style_link_is_resolved_rather_than_published_as_a_stray_line() {
        // The one doc-comment generator that did not resolve them. A variant using
        // rustdoc's ordinary spelling — the shortcut in the prose, the definition on
        // its own line — had the definition published as a paragraph of its own and
        // the shortcut stripped to a bare code span, so the link silently became
        // text on a page nothing else validates.
        let paragraphs = docs_of(
            "/// The store rejected it; see [`Storage`] for what a backend promises.\n\
             ///\n\
             /// [`Storage`]: https://docs.rs/atune/latest/atune/trait.Storage.html\n\
             struct X;",
        );
        let [paragraph] = paragraphs.as_slice() else {
            panic!("expected one paragraph, got: {paragraphs:?}");
        };
        assert!(
            paragraph
                .contains("[`Storage`](https://docs.rs/atune/latest/atune/trait.Storage.html)"),
            "{paragraphs:?}"
        );
        assert!(
            !paragraphs
                .iter()
                .any(|text| text.starts_with("[`Storage`]:")),
            "the definition line must not survive as prose: {paragraphs:?}"
        );
    }

    #[test]
    fn the_page_still_renders_from_the_real_enum() {
        // The resolve step runs before the intra-doc rewrite, which is fail-closed;
        // ordering them the other way round would turn every existing doc comment
        // into a new error, so the whole page is rendered here rather than trusted.
        let page = ErrorCatalog.render().unwrap();
        assert!(page.contains("### `Error::"), "{page}");
    }
}
