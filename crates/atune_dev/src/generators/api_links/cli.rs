//! The CLI half: every command in clap's tree, pointed at its `toc` slug.

use crate::error::Result;
use atune_cli::Cli;
use clap::Command;
use std::collections::BTreeMap;

/// The mkdocs page carrying the CLI reference.
const CLI_PAGE: &str = "reference/cli.md";

/// The clap-synthesised subcommand, which is not part of atune's surface.
const SYNTHETIC_SUBCOMMAND: &str = "help";

/// Every documented command, as its spelling → `page.md#anchor`.
///
/// The anchor is the slug Python-Markdown's `toc` extension mints for the `cli`
/// generator's own ``## `atune run` `` heading: a backtick is not a word
/// character, so the slug is the command with its spaces hyphenated.
pub(super) fn cli_symbols() -> Result<BTreeMap<String, String>> {
    use clap::CommandFactory as _;
    let mut command = Cli::command();
    // Populates the synthesised subcommands and display names; without it the
    // getters describe a half-built command.
    command.build();
    let mut symbols = BTreeMap::new();
    collect_commands(&command, "", &mut symbols)?;
    Ok(symbols)
}

/// Records one command and recurses into its subcommands.
fn collect_commands(
    command: &Command,
    ancestry: &str,
    into: &mut BTreeMap<String, String>,
) -> Result<()> {
    let name = command.get_name();
    let full_name = if ancestry.is_empty() {
        name.to_owned()
    } else {
        format!("{ancestry} {name}")
    };
    if !full_name
        .chars()
        .all(|character| character.is_ascii_lowercase() || character == '-' || character == ' ')
    {
        return Err(super::unclassifiable(format!(
            "the command `{full_name}` carries a character this generator cannot slug; the anchor \
             on {CLI_PAGE} is the heading's `toc` slug, and only `[a-z-]` and spaces round-trip \
             through it unchanged"
        )));
    }
    into.insert(
        full_name.clone(),
        format!("{CLI_PAGE}#{}", full_name.replace(' ', "-")),
    );
    for sub in command.get_subcommands() {
        if sub.is_hide_set() || sub.get_name() == SYNTHETIC_SUBCOMMAND {
            continue;
        }
        collect_commands(sub, &full_name, into)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::cli_symbols;

    #[test]
    fn every_command_of_the_real_cli_is_in_the_map() {
        let cli = cli_symbols().unwrap();
        assert_eq!(
            cli.get("atune run").map(String::as_str),
            Some("reference/cli.md#atune-run")
        );
        // Thirteen subcommands plus the root (since grown by `doctor` and
        // `recipe`), and no synthesised `help`.
        assert_eq!(cli.len(), 14, "{:?}", cli.keys().collect::<Vec<_>>());
        assert!(!cli.contains_key("atune help"));
    }
}
