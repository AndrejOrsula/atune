//! Rust example output comparison and saved-result updates.

use std::ffi::OsStr;
use std::path::Path;
use std::process::Command;

use super::block::{self, Block, Side};
use super::manifest::Pair;
use super::runner;
use crate::error::{Error, Result};
use std::env::consts;
use std::fs;

/// Where saved Rust example output lives, relative to the repository root.
const GOLDEN_DIR: &str = "crates/atune_dev/goldens/parity";

/// The environment variable that updates saved Rust output.
pub(super) const BLESS: &str = "ATUNE_BLESS_PARITY";

/// Whether this run updates saved Rust output, based on [`BLESS`] and `CI`.
///
/// # Errors
///
/// [`Error::unclassifiable`] when [`BLESS`] is set to anything but `1`, or is
/// `1` under CI: an unexpected value must not skip the output comparison.
pub(super) fn blessing(bless: Option<&OsStr>, ci: Option<&OsStr>) -> Result<bool> {
    match (bless, ci) {
        (None, _) => Ok(false),
        (Some(value), _) if value != "1" => Err(Error::unclassifiable(
            "check-parity",
            format!("{BLESS} must be unset or 1, not {}", value.display()),
        )),
        (Some(_), Some(_)) => Err(Error::unclassifiable(
            "check-parity",
            format!("{BLESS}=1 updates saved Rust output; CI only compares it"),
        )),
        (Some(_), None) => Ok(true),
    }
}

/// Compares Rust example output with its saved result.
pub(super) fn check_against_golden(root: &Path, pair: &Pair, blessing: bool) -> Result<()> {
    let stdout = runner::run_rust_arm(root, pair)?;
    let parsed = Block::parse(&stdout, &runner::rust_origin(pair))?;
    let rendered = parsed.render();
    let relative = format!("{GOLDEN_DIR}/{}.txt", pair.name);
    let path = root.join(&relative);

    if blessing {
        return bless_golden(pair, &path, &relative, &rendered);
    }

    compare_golden(pair, &path, &relative, &rendered, parsed)
}

fn bless_golden(pair: &Pair, path: &Path, relative: &str, rendered: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|source| Error::io(Path::new(GOLDEN_DIR), source))?;
    }
    fs::write(path, golden_text(pair, rendered))
        .map_err(|source| Error::io(Path::new(relative), source))?;
    println!("saved Rust output to {relative}");
    Ok(())
}

fn compare_golden(
    pair: &Pair,
    path: &Path,
    relative: &str,
    rendered: &str,
    parsed: Block,
) -> Result<()> {
    let committed = fs::read_to_string(path).map_err(|source| {
        Error::arm(
            runner::rust_origin(pair),
            format!(
                "cannot read the saved Rust output {relative}: {source}. Create it with \
                 `{BLESS}=1 cargo dev check-parity --rust-golden`"
            ),
        )
    })?;
    let expected = strip_header_comments(&committed);
    if expected == rendered {
        return Ok(());
    }

    // Use the same comparator as cross-language checks: first differing key,
    // both values, and their bits.
    let left = Side {
        label: format!("saved Rust output {relative}"),
        block: Block::parse(&expected, relative)?,
    };
    let right = Side {
        label: "the Rust example".to_owned(),
        block: parsed,
    };
    block::compare(&pair.name, &left, &right, pair.compare)
}

/// Renders a saved result file: its platform notes followed by the block.
fn golden_text(pair: &Pair, rendered: &str) -> String {
    format!(
        "# Saved Rust parity output for `{name}`.\n\
         #\n\
         # Floats from libm functions such as `cos`, `ln`, `exp`, and `sqrt` can\n\
         # differ across platforms. All files are pinned, even when an example\n\
         # does not use libm. Rust CI uses `ubuntu-latest`, so one file per example\n\
         # matches the current test matrix.\n\
         #\n\
         # glibc can pick `__cos_fma` or `__exp_fma` based on the CPU, so matching\n\
         # OS and glibc versions may still produce different float bits. Check this\n\
         # line when parity fails on a float.\n\
         # Saved on: {os}/{arch}, {libm}\n\
         # Refresh with: {BLESS}=1 cargo dev check-parity --rust-golden\n\
         {rendered}",
        name = pair.name,
        os = consts::OS,
        arch = consts::ARCH,
        libm = libm_identity(),
    )
}

/// The C library the float bits above came from, as far as it can be read cheaply.
///
/// Best effort by design: this is a *diagnostic* on a comment line, not an input to
/// any comparison, so an unknown answer is `unknown libm` rather than an error.
/// `ldd --version`'s first line names glibc's version on every glibc system and
/// musl's absence of one is itself informative.
fn libm_identity() -> String {
    Command::new("ldd")
        .arg("--version")
        .output()
        .ok()
        .and_then(|output| {
            String::from_utf8(output.stdout)
                .ok()
                .and_then(|text| text.lines().next().map(str::trim).map(str::to_owned))
        })
        .filter(|line| !line.is_empty())
        .unwrap_or_else(|| "unknown libm".to_owned())
}

/// Drops leading `#` comment lines from a saved result file.
fn strip_header_comments(text: &str) -> String {
    let body: Vec<&str> = text
        .lines()
        .skip_while(|line| line.starts_with('#'))
        .collect();
    let mut out = body.join("\n");
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::fs;

    use crate::error::Error;
    use crate::generated_doc;
    use crate::parity::block::Compare;
    use crate::parity::manifest::Pair;
    use crate::test_support::TempDir;

    const BLOCK: &str = "atune-parity/1\nstudy: rastrigin\nseed: 42\ntrials: 256\n\
                        sampler: Random\nbest.number: 151\nbest.value: 1.5\n\
                        best.param.x: 0.25\n";

    fn pair() -> Pair {
        Pair {
            name: "rastrigin".to_owned(),
            rust: "rastrigin".to_owned(),
            python: "rastrigin.py".to_owned(),
            compare: Compare::ParityBlock,
            args: Vec::new(),
        }
    }

    #[test]
    fn only_an_explicit_one_outside_ci_updates_saved_output() {
        let one = Some(OsStr::new("1"));
        assert!(!super::blessing(None, None).unwrap());
        assert!(!super::blessing(None, one).unwrap());
        assert!(super::blessing(one, None).unwrap());
        for leaked in ["0", "", "true", "yes"] {
            assert!(
                super::blessing(Some(OsStr::new(leaked)), None).is_err(),
                "{leaked:?} must not update saved output"
            );
        }
        assert!(
            super::blessing(one, Some(OsStr::new("true"))).is_err(),
            "CI never updates saved output"
        );
    }

    #[test]
    fn output_update_creates_parent_and_writes_pinned_block() {
        let temp = TempDir::new("saved-result-write");
        let relative = "nested/rastrigin.txt";
        let path = temp.join(relative);

        super::bless_golden(&pair(), &path, relative, BLOCK).unwrap();

        let written = fs::read_to_string(path).unwrap();
        assert!(written.starts_with("# Saved Rust parity output for `rastrigin`.\n"));
        assert!(written.contains("# Saved on: "), "{written}");
        assert!(written.ends_with(BLOCK), "{written}");
    }

    #[test]
    fn comparison_ignores_header_comments_and_reports_first_mismatch() {
        let temp = TempDir::new("golden-compare");
        let relative = "rastrigin.txt";
        let path = temp.join(relative);
        fs::write(&path, format!("# platform note\n# another note\n{BLOCK}")).unwrap();

        super::compare_golden(
            &pair(),
            &path,
            relative,
            BLOCK,
            super::Block::parse(BLOCK, "Rust").unwrap(),
        )
        .unwrap();

        let changed = BLOCK.replace("best.value: 1.5", "best.value: 2.5");
        let parsed = super::Block::parse(&changed, "Rust").unwrap();
        let error = super::compare_golden(&pair(), &path, relative, &changed, parsed).unwrap_err();
        let Error::Parity(mismatch) = error else {
            panic!("expected a parity mismatch, got {error:?}");
        };
        assert_eq!(mismatch.key, "best.value");
        assert_eq!(mismatch.left, "1.5  (bits 0x3ff8000000000000)");
        assert_eq!(mismatch.right, "2.5  (bits 0x4004000000000000)");
        assert_eq!(mismatch.left_label, "saved Rust output rastrigin.txt");
        assert_eq!(mismatch.right_label, "the Rust example");
    }

    #[test]
    fn missing_saved_output_shows_the_update_command() {
        let temp = TempDir::new("saved-result-missing");
        let error = super::compare_golden(
            &pair(),
            &temp.join("missing.txt"),
            "missing.txt",
            BLOCK,
            super::Block::parse(BLOCK, "Rust").unwrap(),
        )
        .unwrap_err();
        let Error::Arm { origin, detail } = error else {
            panic!("expected an example error, got {error:?}");
        };
        assert_eq!(origin, "cargo run -p atune --example rastrigin");
        assert!(
            detail.contains("cannot read the saved Rust output missing.txt"),
            "{detail}"
        );
        assert!(
            detail.contains("ATUNE_BLESS_PARITY=1 cargo dev check-parity --rust-golden"),
            "{detail}"
        );
    }

    #[test]
    fn rust_example_matches_saved_output() {
        let root = generated_doc::repo_root();
        super::check_against_golden(root, &pair(), false).unwrap();
    }
}
