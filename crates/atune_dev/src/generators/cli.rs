//! The `cli` generator: `docs/reference/cli.md` from the real command line.
//!
//! The source of truth is `atune_cli::Cli` itself, walked through
//! `clap::CommandFactory` — the same type the shipped binary parses with, so a
//! new subcommand, flag, default or possible value appears on the page because
//! clap knows about it, never because someone remembered to add a row.
//! This is what the library target bought: the alternative was scraping
//! recursive `--help` text.
//!
//! Two deliberate omissions, both to keep the page about *atune*:
//!
//! - the `help` subcommand clap synthesises (`atune help <cmd>`) is not a
//!   subcommand of atune's, and the subcommand count (twelve since `doctor`)
//!   excludes it;
//! - a `hide`-flagged command or argument is absent from `--help` and is absent
//!   here for the same reason.
//!
//! `-h, --help` and `-V, --version` *are* documented: they are real flags that
//! `--help` shows, and filtering them would make the page disagree with the tool.
//!
//! Every `write!` below goes to a `String`, which cannot fail, so the results are
//! discarded with `let _` rather than unwrapped — the workspace forbids an
//! `expect` that a reader would have to take on trust.

use crate::error::Result;
use crate::generated_doc::GeneratedDoc;
use clap::{Arg, Command, CommandFactory};
use std::fmt::Write as _;

/// Generates the CLI reference page.
#[derive(Debug)]
pub struct CliReference;

impl GeneratedDoc for CliReference {
    fn path(&self) -> &'static str {
        "docs/reference/cli.md"
    }

    fn label(&self) -> &'static str {
        "cli"
    }

    fn render(&self) -> Result<String> {
        let mut command = atune_cli::Cli::command();
        // Populates the synthesised `--help`/`--version` arguments, the
        // subcommand display names and the usage strings. Without it the getters
        // below describe a half-built command, and *which* half depends on
        // whether `render_usage` happened to be called first.
        command.build();

        let mut out = String::new();
        render_command(&mut out, &mut command, "");
        Ok(out)
    }
}

/// The clap-synthesised subcommand, which is not part of atune's surface.
const SYNTHETIC_SUBCOMMAND: &str = "help";

/// Is this a command the page should carry?
fn is_documented(command: &Command) -> bool {
    !command.is_hide_set() && command.get_name() != SYNTHETIC_SUBCOMMAND
}

/// Writes one command's section, then recurses into its subcommands.
fn render_command(out: &mut String, command: &mut Command, ancestry: &str) {
    let name = command.get_name().to_owned();
    let full_name = if ancestry.is_empty() {
        name
    } else {
        format!("{ancestry} {name}")
    };

    // Everything is read into owned values first: `render_usage` wants `&mut`,
    // and the getters borrow.
    let about = command
        .get_long_about()
        .or_else(|| command.get_about())
        .map(ToString::to_string);
    let aliases: Vec<String> = command
        .get_visible_aliases()
        .map(ToOwned::to_owned)
        .collect();
    let subcommands: Vec<(String, String)> = command
        .get_subcommands()
        .filter(|sub| is_documented(sub))
        .map(|sub| {
            (
                format!("{full_name} {}", sub.get_name()),
                sub.get_about().map(ToString::to_string).unwrap_or_default(),
            )
        })
        .collect();
    let arguments: Vec<Arg> = command
        .get_arguments()
        .filter(|arg| !arg.is_hide_set())
        .cloned()
        .collect();
    let usage = command.render_usage().to_string();

    let _ = writeln!(out, "## `{full_name}`\n");
    if !aliases.is_empty() {
        let spelled: Vec<String> = aliases.iter().map(|alias| format!("`{alias}`")).collect();
        let _ = writeln!(out, "Also spelled {}.\n", spelled.join(", "));
    }
    if let Some(about) = &about {
        let _ = writeln!(out, "{}\n", paragraphs(about).join("\n\n"));
    }
    let _ = writeln!(out, "```console\n{}\n```\n", usage.trim_end());

    if !subcommands.is_empty() {
        let _ = writeln!(out, "**Commands**\n");
        for (path, summary) in &subcommands {
            let _ = writeln!(out, "- `{path}` — {summary}");
        }
        out.push('\n');
    }

    let (positionals, options): (Vec<&Arg>, Vec<&Arg>) =
        arguments.iter().partition(|arg| arg.is_positional());
    render_arguments(out, "Arguments", &positionals);
    render_arguments(out, "Options", &options);

    for sub in command
        .get_subcommands_mut()
        .filter(|sub| is_documented(sub))
    {
        render_command(out, sub, &full_name);
    }
}

/// Writes one labelled group of arguments, if it has any.
fn render_arguments(out: &mut String, heading: &str, arguments: &[&Arg]) {
    if arguments.is_empty() {
        return;
    }
    let _ = writeln!(out, "**{heading}**\n");
    for arg in arguments {
        render_argument(out, arg);
    }
    out.push('\n');
}

/// Writes one argument: its spelling, its help, and its metadata.
fn render_argument(out: &mut String, arg: &Arg) {
    let help = arg
        .get_long_help()
        .or_else(|| arg.get_help())
        .map(ToString::to_string)
        .unwrap_or_default();
    let mut blocks = paragraphs(&help);
    let summary = if blocks.is_empty() {
        String::new()
    } else {
        blocks.remove(0)
    };

    if summary.is_empty() {
        let _ = writeln!(out, "- `{}`", spelling(arg));
    } else {
        let _ = writeln!(out, "- `{}` — {summary}", spelling(arg));
    }
    for block in blocks {
        let _ = writeln!(out, "\n    {block}");
    }
    render_metadata(out, arg);
}

/// Writes the facts `--help` puts in brackets: required, default, allowed values.
fn render_metadata(out: &mut String, arg: &Arg) {
    let mut facts: Vec<String> = Vec::new();
    if arg.is_required_set() {
        facts.push("Required.".to_owned());
    }
    // `--help` shows a default only for an argument that takes a value: a
    // `SetTrue` flag has the default `false`, and printing it would be noise the
    // tool itself does not print. Same rule for a `hide_default_value` argument.
    let takes_value = arg.get_action().takes_values();
    let defaults: Vec<String> = if takes_value && !arg.is_hide_default_value_set() {
        arg.get_default_values()
            .iter()
            .map(|value| format!("`{}`", value.to_string_lossy()))
            .collect()
    } else {
        Vec::new()
    };
    if !defaults.is_empty() {
        facts.push(format!("Default: {}.", defaults.join(", ")));
    }

    let values: Vec<(String, Option<String>)> = if arg.is_hide_possible_values_set() {
        Vec::new()
    } else {
        arg.get_possible_values()
            .iter()
            .filter(|value| !value.is_hide_set())
            .map(|value| {
                (
                    value.get_name().to_owned(),
                    value.get_help().map(ToString::to_string),
                )
            })
            .collect()
    };
    let any_described = values.iter().any(|(_, help)| help.is_some());
    if !values.is_empty() && !any_described {
        let spelled: Vec<String> = values.iter().map(|(name, _)| format!("`{name}`")).collect();
        facts.push(format!("One of: {}.", spelled.join(", ")));
    }
    if !facts.is_empty() {
        let _ = writeln!(out, "\n    {}", facts.join(" "));
    }
    if !values.is_empty() && any_described {
        let _ = writeln!(out, "\n    One of:\n");
        for (name, help) in &values {
            match help {
                Some(help) => {
                    let _ = writeln!(out, "    - `{name}` — {}", one_line(help));
                }
                None => {
                    let _ = writeln!(out, "    - `{name}`");
                }
            }
        }
    }
}

/// How an argument is spelled on a command line, exactly as `--help` spells it.
///
/// `Display for Arg` is clap's own rendering (`--study <PATH>`,
/// `<PROGRAM [ARG]...>...`) and is reused rather than reconstructed, so the page
/// cannot drift from the help text. It omits the short form, which is prepended
/// here the way the help's own two-column layout does.
fn spelling(arg: &Arg) -> String {
    match (arg.get_short(), arg.get_long()) {
        (Some(short), Some(_)) => format!("-{short}, {arg}"),
        _ => arg.to_string(),
    }
}

/// Splits help text into paragraphs, each collapsed onto one line.
///
/// clap keeps a doc comment's blank lines (they separate paragraphs) and its
/// wrapped lines (they do not). Markdown agrees about the first and disagrees
/// about the second, so the wrapping is undone here — a soft line break inside a
/// list item would end the item.
fn paragraphs(text: &str) -> Vec<String> {
    text.split("\n\n")
        .map(one_line)
        .filter(|block| !block.is_empty())
        .collect()
}

/// Collapses one paragraph's soft wrapping into a single line.
fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}
