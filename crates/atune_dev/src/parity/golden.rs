//! Rust-arm golden comparison and blessing.

use std::ffi::OsStr;
use std::path::Path;
use std::process::Command;

use super::block::{self, Block, Side};
use super::manifest::Pair;
use super::runner;
use crate::error::{Error, Result};
use std::env::consts;
use std::fs;

/// Where the committed Rust-arm goldens live, relative to the repository root.
const GOLDEN_DIR: &str = "crates/atune_dev/goldens/parity";

/// The environment variable that rewrites the goldens.
pub(super) const BLESS: &str = "ATUNE_BLESS_PARITY";

/// Whether this run rewrites the goldens, from the values of [`BLESS`] and
/// `CI`.
///
/// # Errors
///
/// [`Error::unclassifiable`] when [`BLESS`] is set to anything but `1`, or is
/// `1` under CI: a leaked or mistyped variable must not turn the golden gate
/// into a pass that compares nothing.
pub(super) fn blessing(bless: Option<&OsStr>, ci: Option<&OsStr>) -> Result<bool> {
    match (bless, ci) {
        (None, _) => Ok(false),
        (Some(value), _) if value != "1" => Err(Error::unclassifiable(
            "check-parity",
            format!("{BLESS} must be unset or 1, not {}", value.display()),
        )),
        (Some(_), Some(_)) => Err(Error::unclassifiable(
            "check-parity",
            format!("{BLESS}=1 rewrites the committed goldens; CI compares and never blesses"),
        )),
        (Some(_), None) => Ok(true),
    }
}

/// Compares one Rust arm against its committed golden.
pub(super) fn check_against_golden(root: &Path, pair: &Pair, blessing: bool) -> Result<()> {
    let stdout = runner::run_rust_arm(root, pair)?;
    let parsed = Block::parse(&stdout, &runner::rust_origin(pair))?;
    let rendered = parsed.render();
    let relative = format!("{GOLDEN_DIR}/{}.txt", pair.name);
    let path = root.join(&relative);

    if blessing {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|source| Error::io(Path::new(GOLDEN_DIR), source))?;
        }
        fs::write(&path, golden_text(pair, &rendered))
            .map_err(|source| Error::io(Path::new(&relative), source))?;
        println!("blessed {relative}");
        return Ok(());
    }

    let committed = fs::read_to_string(&path).map_err(|source| {
        Error::arm(
            runner::rust_origin(pair),
            format!(
                "cannot read the golden {relative}: {source}. Create it deliberately with \
                 `{BLESS}=1 cargo dev check-parity --rust-golden`"
            ),
        )
    })?;
    let expected = strip_header_comments(&committed);
    if expected == rendered {
        return Ok(());
    }

    // Report through the same comparator, so a golden mismatch reads exactly
    // like a cross-language mismatch: first differing key, both values, bits.
    let left = Side {
        label: format!("the golden {relative}"),
        block: Block::parse(&expected, &relative)?,
    };
    let right = Side {
        label: "the Rust arm".to_owned(),
        block: parsed,
    };
    block::compare(&pair.name, &left, &right, pair.compare)
}

/// Renders a golden file: the pinning comment, then the block.
fn golden_text(pair: &Pair, rendered: &str) -> String {
    format!(
        "# Golden parity block for `{name}`, from the Rust arm.\n\
         #\n\
         # PLATFORM-PINNED, as a rule rather than a measurement per file. Any float\n\
         # field an example computes through a libm routine — `cos`, `ln`, `exp`,\n\
         # `sqrt` — carries the bits this machine's libm produced, and another\n\
         # platform's may differ; that would be a fact about the C library rather\n\
         # than about atune.\n\
         # Some examples touch no transcendental at all and their goldens are in\n\
         # fact portable, but which is which is not something this file can know,\n\
         # so every golden is treated as pinned. Every `rust.yml` job is\n\
         # `ubuntu-latest`, which is what makes one golden per arm correct here.\n\
         #\n\
         # The libm is named, not just the OS. `linux/x86_64` cannot distinguish the\n\
         # glibc a developer blessed on from the one `ubuntu-latest` runs, and glibc\n\
         # picks `__cos_fma`/`__exp_fma` by CPU ifunc, so two machines with the same\n\
         # version can still differ by a ULP. If the parity gate ever reddens on a\n\
         # float bit, this line is the first thing to compare.\n\
         # Blessed on: {os}/{arch}, {libm}\n\
         # Regenerate deliberately: {BLESS}=1 cargo dev check-parity --rust-golden\n\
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

/// Drops a golden's leading `#` comment lines.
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

    #[test]
    fn only_an_explicit_one_outside_ci_blesses() {
        let one = Some(OsStr::new("1"));
        assert!(!super::blessing(None, None).unwrap());
        assert!(!super::blessing(None, one).unwrap());
        assert!(super::blessing(one, None).unwrap());
        for leaked in ["0", "", "true", "yes"] {
            assert!(
                super::blessing(Some(OsStr::new(leaked)), None).is_err(),
                "{leaked:?} must not bless"
            );
        }
        assert!(
            super::blessing(one, Some(OsStr::new("true"))).is_err(),
            "CI never blesses"
        );
    }
}
