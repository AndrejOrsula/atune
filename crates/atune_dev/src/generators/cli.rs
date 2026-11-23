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
use crate::markdown;
use atune_cli::Cli;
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
        let mut command = Cli::command();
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
        let _ = writeln!(out, "{}\n", markdown::paragraphs(about).join("\n\n"));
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

    let documented = command
        .get_subcommands_mut()
        .filter(|sub| is_documented(sub));
    for sub in documented {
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
    let mut blocks = markdown::paragraphs(&help);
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
    render_possible_values(out, &mut facts, &values, any_described);
}

fn render_possible_values(
    out: &mut String,
    facts: &mut Vec<String>,
    values: &[(String, Option<String>)],
    any_described: bool,
) {
    if !values.is_empty() && !any_described {
        let spelled: Vec<String> = values.iter().map(|(name, _)| format!("`{name}`")).collect();
        facts.push(format!("One of: {}.", spelled.join(", ")));
    }
    if !facts.is_empty() {
        let _ = writeln!(out, "\n    {}", facts.join(" "));
    }
    if !values.is_empty() && any_described {
        let _ = writeln!(out, "\n    One of:\n");
        for (name, help) in values {
            match help {
                Some(help) => {
                    let _ = writeln!(out, "    - `{name}` — {}", markdown::one_line(help));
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

#[cfg(test)]
mod tests {
    use clap::{Arg, ArgAction, Command};

    #[test]
    fn possible_values_without_descriptions_render_as_one_of_fact() {
        let values = vec![("fast".to_owned(), None), ("safe".to_owned(), None)];
        let mut facts = vec!["Required.".to_owned()];
        let mut markdown = String::new();

        super::render_possible_values(&mut markdown, &mut facts, &values, false);

        assert_eq!(markdown, "\n    Required. One of: `fast`, `safe`.\n");
    }

    #[test]
    fn described_possible_values_render_descriptions_and_undescribed_values() {
        let values = vec![
            ("fast".to_owned(), Some("Quick\n  path".to_owned())),
            ("safe".to_owned(), None),
        ];
        let mut facts = vec!["Default: `fast`.".to_owned()];
        let mut markdown = String::new();

        super::render_possible_values(&mut markdown, &mut facts, &values, true);

        assert_eq!(
            markdown,
            "\n    Default: `fast`.\n\n    One of:\n\n    - `fast` — Quick path\n    - `safe`\n"
        );
    }

    #[test]
    fn renders_visible_command_markdown_and_skips_hidden_surface() {
        let mut command = Command::new("atune")
            .long_about("Run studies.\n\nKeep their results.")
            .visible_alias("tune")
            .arg(Arg::new("study").help("Study name").required(true))
            .arg(
                Arg::new("format")
                    .long("format")
                    .short('f')
                    .help("Output format")
                    .default_value("text"),
            )
            .arg(Arg::new("secret").long("secret").hide(true))
            .subcommand(
                Command::new("run").about("Run a study").arg(
                    Arg::new("dry-run")
                        .long("dry-run")
                        .action(ArgAction::SetTrue),
                ),
            )
            .subcommand(Command::new("internal").hide(true));
        command.build();

        let mut markdown = String::new();
        super::render_command(&mut markdown, &mut command, "");

        assert!(markdown.contains("## `atune`\n"), "{markdown}");
        assert!(markdown.contains("Also spelled `tune`.\n"), "{markdown}");
        assert!(
            markdown.contains("Run studies.\n\nKeep their results."),
            "{markdown}"
        );
        assert!(
            markdown.contains("**Commands**\n\n- `atune run` — Run a study"),
            "{markdown}"
        );
        assert!(
            markdown.contains("**Arguments**\n\n- `<study>` — Study name"),
            "{markdown}"
        );
        assert!(
            markdown.contains("**Options**\n\n- `-f, --format <format>` — Output format"),
            "{markdown}"
        );
        assert!(markdown.contains("Default: `text`."), "{markdown}");
        assert!(markdown.contains("## `atune run`\n"), "{markdown}");
        assert!(!markdown.contains("secret"), "{markdown}");
        assert!(!markdown.contains("internal"), "{markdown}");
        assert!(!markdown.contains("atune help"), "{markdown}");
    }

    #[test]
    fn command_without_optional_markdown_sections_renders_its_usage() {
        let mut command = Command::new("quiet").disable_help_flag(true);
        command.build();

        let mut markdown = String::new();
        super::render_command(&mut markdown, &mut command, "parent");

        assert!(markdown.contains("## `parent quiet`\n"), "{markdown}");
        assert!(
            markdown.contains("```console\nUsage: quiet\n```"),
            "{markdown}"
        );
        assert!(!markdown.contains("Also spelled"), "{markdown}");
        assert!(!markdown.contains("**Commands**"), "{markdown}");
        assert!(!markdown.contains("**Arguments**"), "{markdown}");
        assert!(!markdown.contains("**Options**"), "{markdown}");
    }
}
