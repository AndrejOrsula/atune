//! The `journal` generator: `docs/reference/journal-format.md` from the record
//! types and the committed byte golden.
//!
//! The on-disk format has two registries, and this page is both of them:
//!
//! - **the types.** `crates/atune_core/src/storage/journal/record.rs` declares
//!   `Header`, `OpRecord` and the `Op` enum, one variant per mutating `Storage`
//!   method plus compaction's `base`. Their serde attributes *are* the wire names — `#[serde(tag = "kind",
//!   rename_all = "kebab-case")]` is why a report line says
//!   `"kind":"report"` — so the generator reads the attributes rather than a table
//!   of names somebody kept in step by hand. A `syn` parse for the same reason the
//!   `errors` generator needs one: a serde attribute is compile-time, and nothing
//!   at run time can hand back the *rule* rather than one instance of its result.
//! - **the bytes.** `crates/atune_core/tests/goldens/journal_full_study_v{N}.jsonl`
//!   is a whole study's journal, byte-pinned by a test that replays it back to the
//!   study that produced it. It is the worked example, quoted verbatim: a
//!   hand-written sample would be a fourth copy of the format, and the one thing a
//!   reader wants from a format reference is a file they can trust byte for byte.
//!
//! Two fail-closed checks tie the two together. The golden's own header must carry
//! the `DEFAULT_FORMAT_VERSION` the code writes without pruned values — a page cannot show a v1 file as an
//! example of a v2 format — and every `kind` in the golden must be a variant the
//! enum declares, so the example can never contain a line the table above it does
//! not explain.

use crate::error::{Error, Result};
use crate::generated_doc::GeneratedDoc;
use crate::rust_source::SourceFile;
use crate::{generated_doc, markdown, rust_source};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use syn::punctuated::Punctuated;
use syn::{Attribute, Expr, ExprLit, Fields, Item, ItemEnum, ItemStruct, Lit, Meta};

/// This generator's name, for fail-closed error messages.
const GENERATOR: &str = "journal";

/// The file that owns the record format.
const SOURCE: &str = "crates/atune_core/src/storage/journal/record.rs";

/// The directory the byte goldens live in.
const GOLDENS: &str = "crates/atune_core/tests/goldens";

/// The command that regenerates the golden, for the page to cite.
const BLESS: &str = "ATUNE_BLESS_JOURNAL_GOLDEN=1 cargo test -p atune_core --test journal_goldens";

/// Generates the journal-format reference page.
#[derive(Debug)]
pub struct JournalFormat;

impl GeneratedDoc for JournalFormat {
    fn path(&self) -> &'static str {
        "docs/reference/journal-format.md"
    }

    fn label(&self) -> &'static str {
        "journal"
    }

    fn render(&self) -> Result<String> {
        let (mut out, parsed, default_version, operations) = read_journal_source()?;
        render_extent_layout(&mut out)?;
        render_operations(&mut out, &operations);
        render_floats(&mut out, &parsed)?;
        render_golden(&mut out, default_version, &operations)?;
        Ok(out)
    }
}

fn read_journal_source() -> Result<(String, SourceFile, u64, Vec<Operation>)> {
    let source = fs::read_to_string(generated_doc::repo_root().join(SOURCE))
        .map_err(|io| Error::io(Path::new(SOURCE), io))?;
    let parsed = SourceFile {
        path: SOURCE.to_owned(),
        file: syn::parse_file(&source).map_err(|error| {
            Error::unclassifiable(GENERATOR, format!("{SOURCE} does not parse: {error}"))
        })?,
    };
    let items = rust_source::items(&parsed.file);
    let version = format_version(&items, "FORMAT_VERSION")?;
    let default_version = format_version(&items, "DEFAULT_FORMAT_VERSION")?;
    let operations = operations(&items)?;
    let mut out = String::new();
    render_envelope(&mut out, &items, version, default_version)?;
    Ok((out, parsed, default_version, operations))
}

/// One `Op` variant: its wire tag, its payload and its documentation.
struct Operation {
    /// The Rust variant name.
    variant: String,
    /// The `kind` the writer puts on the line.
    tag: String,
    /// The named fields, in declaration order, with their doc summaries.
    fields: Vec<(String, Option<String>)>,
    /// The variant's doc comment, as paragraphs.
    documentation: Vec<String>,
}

/// A declared format version, read from the source registry.
fn format_version(items: &[&Item], name: &str) -> Result<u64> {
    let value = items
        .iter()
        .find_map(|item| match item {
            Item::Const(declaration) if declaration.ident == name => {
                Some(declaration.expr.as_ref())
            }
            _ => None,
        })
        .ok_or_else(|| {
            Error::unclassifiable(
                GENERATOR,
                format!("{SOURCE} declares no `{name}`, so the page has no version to state"),
            )
        })?;
    match value {
        Expr::Lit(ExprLit {
            lit: Lit::Int(number),
            ..
        }) => number.base10_parse::<u64>().map_err(|error| {
            Error::unclassifiable(
                GENERATOR,
                format!("`{name}` in {SOURCE} is not a plain integer: {error}"),
            )
        }),
        _ => Err(Error::unclassifiable(
            GENERATOR,
            format!(
                "`{name}` in {SOURCE} is not an integer literal; the page will not guess at the on-disk version"
            ),
        )),
    }
}

/// Writes the two line shapes and their common envelope.
fn render_envelope(
    out: &mut String,
    items: &[&Item],
    version: u64,
    default_version: u64,
) -> Result<()> {
    let header = named_struct(items, "Header")?;
    let record = named_struct(items, "OpRecord")?;

    let _ = writeln!(out, "## The file\n");
    let _ = writeln!(
        out,
        "Since v6, a journal publishes a header and bounded head at the canonical path. Operations retain \
         [JSON Lines](https://jsonlines.org) encoding inside immutable extents in `<journal>.d/`. \
         Each writer exclusively creates its own append-only data file. The head names the tip \
         extent and totals; each extent names its predecessor. Readers walk only published \
         back-pointers and apply forward. A raw data-file `grep` can include unpublished records.\n"
    );
    let _ = writeln!(
        out,
        "This build reads through **format version {version}** (`FORMAT_VERSION` in `{SOURCE}`) and \
         writes **format version {default_version}** by default (`DEFAULT_FORMAT_VERSION`). A journal \
         whose header names a *higher* version is refused rather than guessed at; a lower one still \
         opens read-only. Writable v1-v5 opens migrate once under the lease; stop all older handles \
         before upgrading writers. Logical offsets remain positions in the virtual header-and-operation \
         stream. Failed or uncertain appends seal the data file; missing or short committed extents \
         are corruption. Ordinary appends write one extent plus a bounded head, committed through the \
         generation-bound ticket rename. New-file data and both directories are synced before the \
         first referencing head.\n"
    );
    let _ = writeln!(
        out,
        "A writable v7/v8 handle compacts online. When the next record would exceed the \
         journal's record or byte cap, and the compacted image fits half the byte cap, the writer \
         publishes, under its lease, a header whose `compaction` generation is one higher and one \
         extent in a new data file: a `base` record holding the whole state as record 1, then the \
         pending record as record 2. It then deletes the data files it listed before creating that \
         one; the head's counted totals restart at the base. `JournalStorage::compact` does the \
         same on demand. A reader that sees the generation rise rewinds and replays from the base. \
         Without value-bearing pruning, a v6 journal keeps its header until compaction, and builds before v7 refuse \
         a compacted or newly created v7 journal.\n"
    );

    let _ = writeln!(
        out,
        "Journal v8 adds value-bearing pruning. The first pruned terminal retaining objectives \
         publishes its v8 header and records in one fenced rename, reframing the unchanged operation \
         prefix once. v8-capable handles follow that version change; v7 readers refuse it with \
         `Incompatible`. Other histories keep v7 output byte for byte. A `lifecycle-terminal` \
         pruned outcome omits `values` in v7 and carries a JSON-safe objective vector only in v8. \
         Compaction bases retain v8 after the upgrade. Snapshots containing pruned values use \
         snapshot format 8 instead of 5; their journal-only outbox terminal encodes \
         `{{\"PrunedValues\":[...]}}` while legacy valueless pruning remains `\"Pruned\"`. \
         Both trial and outbox pruned vectors use the journal float encoding.\n"
    );

    let _ = writeln!(out, "### The header line\n");
    let _ = writeln!(out, "`\"record\": \"header\"`, then:\n");
    render_fields(out, &header.fields)?;

    let _ = writeln!(out, "### The compaction marker\n");
    let _ = writeln!(
        out,
        "The header's `compaction` value, present from the first compaction:\n"
    );
    render_fields(out, &named_struct(items, "Compaction")?.fields)?;

    let _ = writeln!(out, "### An operation line\n");
    let _ = writeln!(out, "`\"record\": \"op\"`, then:\n");
    render_fields(out, &record.fields)?;
    Ok(())
}

/// Document the actual bounded-head and extent field declarations.
fn render_extent_layout(out: &mut String) -> Result<()> {
    const EXTENTS: &str = "crates/atune_core/src/storage/journal/extent.rs";
    let source = fs::read_to_string(generated_doc::repo_root().join(EXTENTS))
        .map_err(|io| Error::io(Path::new(EXTENTS), io))?;
    let file = syn::parse_file(&source)
        .map_err(|error| Error::unclassifiable(GENERATOR, error.to_string()))?;
    let items = rust_source::items(&file);
    for (name, title) in [
        ("Pointer", "An extent pointer"),
        ("Head", "The bounded head line"),
        ("Extent", "An immutable extent header"),
    ] {
        let _ = writeln!(out, "### {title}\n");
        render_fields(out, &named_struct(&items, name)?.fields)?;
    }
    let _ = writeln!(
        out,
        "Head and extent metadata lines are capped at 2,048 bytes including their newline. \
        Extent payloads retain the configured journal and per-record admission caps. \
        FNV-1a detects accidental corruption and torn writes; it is not authentication.\n"
    );
    Ok(())
}

/// Writes one struct's fields as a definition list of code spans.
fn render_fields(out: &mut String, fields: &Fields) -> Result<()> {
    for field in fields {
        let Some(name) = field.ident.as_ref() else {
            return Err(Error::unclassifiable(
                GENERATOR,
                format!("a record in {SOURCE} has an unnamed field, which has no wire name"),
            ));
        };
        let summary = rust_source::doc_summary(GENERATOR, &field.attrs)?.ok_or_else(|| {
            Error::unclassifiable(
                GENERATOR,
                format!("`{name}` in {SOURCE} has no doc comment, so the page cannot describe it"),
            )
        })?;
        let _ = writeln!(out, "- `{name}` — {summary}");
    }
    out.push('\n');
    Ok(())
}

/// Writes the operation catalogue.
fn render_operations(out: &mut String, operations: &[Operation]) {
    let _ = writeln!(out, "## The operations\n");
    let _ = writeln!(
        out,
        "There is exactly one variant per mutating `Storage` method, and the kebab-case `kind` is \
         that method's name; the one other, `base`, only compaction writes. A state-machine audit \
         must follow the published head; raw data files can include unpublished operations. {} of \
         them:\n",
        operations.len()
    );
    for operation in operations {
        let _ = writeln!(out, "### `\"kind\": \"{}\"`\n", operation.tag);
        for paragraph in &operation.documentation {
            let _ = writeln!(out, "{paragraph}\n");
        }
        let _ = writeln!(out, "`Op::{}`. Fields:\n", operation.variant);
        for (name, summary) in &operation.fields {
            match summary {
                Some(summary) => {
                    let _ = writeln!(out, "- `{name}` — {summary}");
                }
                None => {
                    let _ = writeln!(out, "- `{name}`");
                }
            }
        }
        out.push('\n');
    }
}

/// Republishes the module's own explanation of the non-finite float encoding.
fn render_floats(out: &mut String, parsed: &SourceFile) -> Result<()> {
    const WANTED: &str = "Why the floats are special";
    let documentation = rust_source::doc_lines(&parsed.file.attrs);
    let (_, body) = markdown::sections(&documentation)
        .into_iter()
        .find(|(title, _)| title == WANTED)
        .ok_or_else(|| {
            Error::unclassifiable(
                GENERATOR,
                format!(
                    "{SOURCE} no longer documents a `# {WANTED}` section; the float encoding is \
                     part of the format and the page publishes that section verbatim"
                ),
            )
        })?;
    let body = markdown::resolve_reference_links(&body);
    let body = markdown::strip_intra_doc_links(GENERATOR, &body)?;
    let _ = writeln!(out, "## {WANTED}\n");
    let _ = writeln!(out, "{}\n", markdown::demote_headings(body.trim()));
    Ok(())
}

/// Quotes the committed byte golden, and checks it against the types above.
fn render_golden(out: &mut String, version: u64, operations: &[Operation]) -> Result<()> {
    let path = format!("{GOLDENS}/journal_full_study_v{version}.jsonl");
    let golden = fs::read_to_string(generated_doc::repo_root().join(&path))
        .map_err(|io| Error::io(Path::new(&path), io))?;
    let data_path = format!("{path}.d/data-0000000000000000-00000000-0000000000000000");
    let data = fs::read_to_string(generated_doc::repo_root().join(&data_path))
        .map_err(|io| Error::io(Path::new(&data_path), io))?;
    let lines: Vec<&str> = golden.lines().collect();
    let operation_lines: Vec<&str> = data
        .lines()
        .filter(|line| operation_kind(line).is_some())
        .collect();

    validate_golden_header(&path, version, &lines)?;
    validate_operation_lines(&path, &operation_lines, operations)?;

    let _ = writeln!(out, "## A whole study, byte for byte\n");
    let _ = writeln!(
        out,
        "`{path}` — the journal of a {}-trial study, committed and compared byte for byte by \
         `crates/atune_core/tests/journal_goldens.rs`, which also replays it back into the study \
         that produced it. Regenerate it deliberately with `{BLESS}`; the only normalised values are \
         the writer's `atune` version and fixed-width writer filename. Extent bytes, checksums, \
         offsets, lengths, and back-pointers remain pinned.\n",
        operation_lines
            .iter()
            .filter(|line| operation_kind(line).as_deref() == Some("create-trial"))
            .count()
    );
    let _ = writeln!(out, "```json title=\"{path}\"");
    for line in &lines {
        let _ = writeln!(out, "{line}");
    }
    let _ = writeln!(out, "```\n");
    let _ = writeln!(out, "```json title=\"{data_path}\"");
    for line in data.lines() {
        let _ = writeln!(out, "{line}");
    }
    let _ = writeln!(out, "```\n");
    Ok(())
}

fn validate_golden_header(path: &str, version: u64, lines: &[&str]) -> Result<()> {
    let header = lines.first().ok_or_else(|| {
        Error::unclassifiable(
            GENERATOR,
            format!("{path} is empty, so it is not a journal"),
        )
    })?;
    let declared = field_of(header, "format").ok_or_else(|| {
        Error::unclassifiable(
            GENERATOR,
            format!("{path}'s first line carries no `format`, so it is not a header"),
        )
    })?;
    if declared != version.to_string() {
        return Err(Error::unclassifiable(
            GENERATOR,
            format!(
                "{path} is a format-{declared} journal but the code writes format {version}; the \
                 worked example on a format-{version} page must be a format-{version} file — \
                 regenerate it with `{BLESS}`"
            ),
        ));
    }
    Ok(())
}

fn validate_operation_lines(
    path: &str,
    operation_lines: &[&str],
    operations: &[Operation],
) -> Result<()> {
    for (number, line) in operation_lines.iter().enumerate() {
        let kind = operation_kind(line).ok_or_else(|| {
            Error::unclassifiable(
                GENERATOR,
                format!("{path} line {} carries no operation `kind`", number + 1),
            )
        })?;
        if !operations.iter().any(|operation| operation.tag == kind) {
            return Err(Error::unclassifiable(
                GENERATOR,
                format!(
                    "{path} line {} is a `\"{kind}\"` record, which `Op` does not declare; the \
                     page would show an example it cannot explain",
                    number + 1
                ),
            ));
        }
    }
    Ok(())
}

/// The value of a top-level JSON field, as written.
///
/// A deliberate substring read rather than a JSON parse: the page quotes the file's
/// *bytes*, so what matters is what the bytes say, and pulling in a JSON parser to
/// read two fields would let the generator disagree with the file it publishes.
fn field_of(line: &str, field: &str) -> Option<String> {
    let at = line.find(&format!("\"{field}\":"))? + field.len() + 3;
    let rest = &line[at..];
    let end = rest
        .find([',', '}'])
        .unwrap_or_else(|| rest.len().saturating_sub(1));
    Some(rest[..end].trim_matches('"').to_owned())
}

/// The `kind` of an operation line.
///
/// Anchored on `"op":{"kind":` rather than on `"kind":` alone: a `put-state`
/// record's *blob* carries a `kind` of its own (`"tpe"`, a sampler's state), and a
/// looser read would report the blob's kind as the record's.
fn operation_kind(line: &str) -> Option<String> {
    const ANCHOR: &str = "\"op\":{\"kind\":\"";
    let at = line.find(ANCHOR)? + ANCHOR.len();
    let rest = &line[at..];
    let end = rest.find('"')?;
    Some(rest[..end].to_owned())
}

/// The `Op` variants, in declaration order, with their wire tags.
fn operations(items: &[&Item]) -> Result<Vec<Operation>> {
    let declaration = items
        .iter()
        .find_map(|item| match item {
            Item::Enum(declaration) if declaration.ident == "Op" => Some(declaration),
            _ => None,
        })
        .ok_or_else(|| {
            Error::unclassifiable(
                GENERATOR,
                format!("{SOURCE} declares no `enum Op`, so the operation catalogue has no source"),
            )
        })?;
    require_serde(declaration, "kind")?;

    let mut operations = Vec::with_capacity(declaration.variants.len());
    for variant in &declaration.variants {
        operations.push(operation(variant)?);
    }
    Ok(operations)
}

fn operation(variant: &syn::Variant) -> Result<Operation> {
    let mut fields = Vec::new();
    for field in &variant.fields {
        let Some(name) = field.ident.as_ref() else {
            return Err(Error::unclassifiable(
                GENERATOR,
                format!(
                    "`Op::{}` in {SOURCE} has an unnamed field, which has no wire name",
                    variant.ident
                ),
            ));
        };
        fields.push((
            name.to_string(),
            rust_source::doc_summary(GENERATOR, &field.attrs)?,
        ));
    }
    let documentation = rust_source::doc_paragraphs(GENERATOR, &variant.attrs)?;
    if documentation.is_empty() {
        return Err(Error::unclassifiable(
            GENERATOR,
            format!(
                "`Op::{}` in {SOURCE} has no doc comment, so the page cannot say what the \
                 record means",
                variant.ident
            ),
        ));
    }
    Ok(Operation {
        variant: variant.ident.to_string(),
        tag: kebab_case(&variant.ident.to_string()),
        fields,
        documentation,
    })
}

/// The struct `name`, which must have named fields.
fn named_struct<'a>(items: &[&'a Item], name: &str) -> Result<&'a ItemStruct> {
    items
        .iter()
        .find_map(|item| match *item {
            Item::Struct(declaration) if declaration.ident == name => Some(declaration),
            _ => None,
        })
        .ok_or_else(|| {
            Error::unclassifiable(
                GENERATOR,
                format!("{SOURCE} declares no `struct {name}`, which the page documents"),
            )
        })
}

/// Requires the enum to be internally tagged on `tag`, and kebab-cased.
///
/// The generator derives every wire name from these two attributes. If they change,
/// the derived names would be wrong in a way no reader could detect, so the run
/// stops instead.
fn require_serde(declaration: &ItemEnum, tag: &str) -> Result<()> {
    let attributes = serde_arguments(&declaration.attrs);
    let tagged = attributes
        .iter()
        .any(|argument| argument == &format!("tag = \"{tag}\""));
    let kebab = attributes
        .iter()
        .any(|argument| argument == "rename_all = \"kebab-case\"");
    if tagged && kebab {
        return Ok(());
    }
    Err(Error::unclassifiable(
        GENERATOR,
        format!(
            "`enum {}` in {SOURCE} is no longer `#[serde(tag = \"{tag}\", rename_all = \
             \"kebab-case\")]` (found: {:?}); the wire names on the page are derived from those \
             two attributes and would now be wrong",
            declaration.ident, attributes
        ),
    ))
}

/// The arguments of every `#[serde(…)]` attribute on an item, as written.
fn serde_arguments(attrs: &[Attribute]) -> Vec<String> {
    let mut arguments = Vec::new();
    let serde_attrs = attrs.iter().filter(|attr| attr.path().is_ident("serde"));
    for attr in serde_attrs {
        let Ok(list) = attr.parse_args_with(Punctuated::<Meta, syn::Token![,]>::parse_terminated)
        else {
            continue;
        };
        for meta in list {
            match &meta {
                Meta::NameValue(pair) => {
                    let path = pair
                        .path
                        .segments
                        .last()
                        .map_or_else(String::new, |last| last.ident.to_string());
                    if let Expr::Lit(ExprLit {
                        lit: Lit::Str(value),
                        ..
                    }) = &pair.value
                    {
                        arguments.push(format!("{path} = \"{}\"", value.value()));
                    }
                }
                other => arguments.push(
                    other
                        .path()
                        .segments
                        .last()
                        .map_or_else(String::new, |last| last.ident.to_string()),
                ),
            }
        }
    }
    arguments
}

/// Serde's `rename_all = "kebab-case"` applied to a variant name.
fn kebab_case(variant: &str) -> String {
    let mut out = String::with_capacity(variant.len() + 2);
    for (index, character) in variant.char_indices() {
        if character.is_ascii_uppercase() {
            if index != 0 {
                out.push('-');
            }
            out.push(character.to_ascii_lowercase());
        } else {
            out.push(character);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::JournalFormat;
    use crate::generated_doc::GeneratedDoc;

    #[test]
    fn the_wire_tags_are_serdes_own_spelling() {
        assert_eq!(super::kebab_case("CreateStudy"), "create-study");
        assert_eq!(super::kebab_case("ParamsBatch"), "params-batch");
        assert_eq!(super::kebab_case("Report"), "report");
    }

    #[test]
    fn a_blobs_kind_is_never_read_as_the_records_kind() {
        // The one line of the golden that carries two `kind` fields.
        let line = r#"{"record":"op","seq":1,"op":{"kind":"put-state","blob":{"kind":"tpe"}}}"#;
        assert_eq!(super::operation_kind(line).unwrap(), "put-state");
    }

    #[test]
    fn a_header_field_is_read_as_written() {
        let line = r#"{"record":"header","format":2,"atune":"0.0.0-GOLDEN","created_by":0}"#;
        assert_eq!(super::field_of(line, "format").unwrap(), "2");
        assert_eq!(super::field_of(line, "atune").unwrap(), "0.0.0-GOLDEN");
    }

    #[test]
    fn the_page_documents_every_operation_and_quotes_the_golden() {
        let rendered = JournalFormat.render().unwrap();
        for tag in [
            "create-study",
            "create-trial",
            "transition",
            "params-batch",
            "report",
            "set-values",
            "set-error",
            "heartbeat",
            "put-state",
        ] {
            assert!(
                rendered.contains(&format!("### `\"kind\": \"{tag}\"`")),
                "{tag} missing"
            );
        }
        assert!(rendered.contains("\"record\":\"header\""), "the golden");
        assert!(rendered.contains("\"Infinity\""), "the non-finite floats");
    }
}
