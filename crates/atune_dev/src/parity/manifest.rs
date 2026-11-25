//! `examples/parity.toml` — the single source of what must agree.
//!
//! Every rule of the grammar is a rejection here, because the manifest's job is
//! to make **silent exclusion impossible**: an example that is in
//! neither a `pair` nor an `unpaired` entry is a parse error, so adding an
//! example forces a decision about it.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::parity::block::Compare;
use std::fs;
use toml_edit::DocumentMut;

/// The manifest, relative to the repository root.
pub const MANIFEST: &str = "examples/parity.toml";

/// Where the Rust arms live, relative to the repository root.
pub const RUST_DIR: &str = "examples/rust";

/// Where the Python arms live, relative to the repository root.
pub const PYTHON_DIR: &str = "examples/python";

/// The Python files under [`PYTHON_DIR`] that are harness, not examples.
///
/// The runner itself is not an arm, and listing it here rather than pattern
/// matching on `test_*` keeps the exhaustiveness rule honest: a new helper has to
/// be named, not merely named *plausibly*.
const PYTHON_NON_EXAMPLES: &[&str] = &["test_examples.py"];

/// One pair that must agree.
#[derive(Debug, Clone)]
pub struct Pair {
    /// Unique; names the golden file too.
    pub name: String,
    /// The Rust arm, as `cargo run -p atune --example <this>`.
    pub rust: String,
    /// The Python arm, as `python examples/python/<this>`.
    pub python: String,
    /// How the two blocks are compared.
    pub compare: Compare,
    /// Extra argv, passed to both arms verbatim.
    pub args: Vec<String>,
}

/// The whole manifest.
#[derive(Debug, Default)]
pub struct Manifest {
    /// The pairs, in file order.
    pub pairs: Vec<Pair>,
}

#[derive(Debug, Default)]
struct Claims {
    names: BTreeSet<String>,
    rust: BTreeSet<String>,
    python: BTreeSet<String>,
}

impl Manifest {
    /// Reads, validates and returns the manifest.
    ///
    /// # Errors
    ///
    /// [`Error::Manifest`] for every violation of the grammar, and [`Error::Io`] if the
    /// file cannot be read. The validation is deliberately total: a manifest that
    /// parses but does not describe the examples on disk is worse than no
    /// manifest, because it reads as coverage.
    pub fn load(root: &Path) -> Result<Self> {
        let path = root.join(MANIFEST);
        let text =
            fs::read_to_string(&path).map_err(|source| Error::io(Path::new(MANIFEST), source))?;
        let document: DocumentMut = text.parse().map_err(|error| {
            Error::manifest(Path::new(MANIFEST), format!("not valid TOML: {error}"))
        })?;

        let mut manifest = Self::default();
        let mut claims = Claims::default();
        Self::load_entries(root, &document, &mut manifest, &mut claims)?;

        // The rule that makes silent exclusion impossible.
        unclaimed(root, RUST_DIR, "rs", &claims.rust, &[])?;
        unclaimed(root, PYTHON_DIR, "py", &claims.python, PYTHON_NON_EXAMPLES)?;
        Ok(manifest)
    }

    fn load_entries(
        root: &Path,
        document: &DocumentMut,
        manifest: &mut Self,
        claims: &mut Claims,
    ) -> Result<()> {
        for (key, item) in document.iter() {
            match key {
                "pair" => Self::load_pairs(root, item, manifest, claims)?,
                "unpaired" => Self::load_unpaired(root, item, claims)?,
                other => {
                    return Err(Error::manifest(
                        Path::new(MANIFEST),
                        format!("unknown top-level key `{other}`; expected `pair` or `unpaired`"),
                    ));
                }
            }
        }
        Ok(())
    }

    fn load_pairs(
        root: &Path,
        item: &toml_edit::Item,
        manifest: &mut Self,
        claims: &mut Claims,
    ) -> Result<()> {
        for entry in array_of_tables(item, "pair")? {
            let pair = Self::pair(entry)?;
            Self::claim_pair(root, &pair, claims)?;
            manifest.pairs.push(pair);
        }
        Ok(())
    }

    fn claim_pair(root: &Path, pair: &Pair, claims: &mut Claims) -> Result<()> {
        if !claims.names.insert(pair.name.clone()) {
            return Err(Error::manifest(
                Path::new(MANIFEST),
                format!(
                    "duplicate pair name `{}`; names are unique because a \
                     name also names the golden file",
                    pair.name
                ),
            ));
        }
        require_file(root, &format!("{RUST_DIR}/{}.rs", pair.rust), &pair.name)?;
        require_file(root, &format!("{PYTHON_DIR}/{}", pair.python), &pair.name)?;
        forbid_fused_multiply_add(root, pair)?;
        claims.rust.insert(format!("{}.rs", pair.rust));
        claims.python.insert(pair.python.clone());
        Ok(())
    }

    fn load_unpaired(root: &Path, item: &toml_edit::Item, claims: &mut Claims) -> Result<()> {
        for entry in array_of_tables(item, "unpaired")? {
            let (arm, file) = Self::unpaired(entry)?;
            Self::claim_unpaired(root, arm, &file, claims)?;
        }
        Ok(())
    }

    fn claim_unpaired(root: &Path, arm: Arm, file: &str, claims: &mut Claims) -> Result<()> {
        match arm {
            Arm::Rust => {
                require_file(root, &format!("{RUST_DIR}/{file}.rs"), "unpaired")?;
                claims.rust.insert(format!("{file}.rs"));
            }
            Arm::Python => {
                require_file(root, &format!("{PYTHON_DIR}/{file}"), "unpaired")?;
                claims.python.insert(file.to_owned());
            }
        }
        Ok(())
    }

    /// Reads one `[[pair]]`.
    fn pair(entry: &toml_edit::Table) -> Result<Pair> {
        let name = required_string(entry, "name", "a pair")?;
        let rust = required_string(entry, "rust", &name)?;
        let python = required_string(entry, "python", &name)?;
        let compare = Self::comparison(entry, &name)?;
        let args = Self::pair_args(entry, &name)?;

        Ok(Pair {
            name,
            rust,
            python,
            compare,
            args,
        })
    }

    fn comparison(entry: &toml_edit::Table, name: &str) -> Result<Compare> {
        let mode = entry.get("compare").map_or_else(
            || Ok("parity-block".to_owned()),
            |item| string_value(item, "compare", name),
        )?;
        let compare = match mode.as_str() {
            "parity-block" => Compare::ParityBlock,
            "params-only" => {
                // Both fields are required, and the reason is required because a
                // weakened comparison that does not say why reads as a stronger
                // one.
                let tolerance = entry
                    .get("tolerance")
                    .and_then(|item| item.as_value().and_then(toml_edit::Value::as_float))
                    .ok_or_else(|| {
                        Error::manifest(
                            Path::new(MANIFEST),
                            format!(
                                "pair `{name}` is `params-only` and needs a float `tolerance`; \
                                 the value is compared to it instead of bit-for-bit"
                            ),
                        )
                    })?;
                if !tolerance.is_finite() || tolerance < 0.0 {
                    return Err(Error::manifest(
                        Path::new(MANIFEST),
                        format!(
                            "pair `{name}` has an invalid `params-only` tolerance; it must be finite and nonnegative"
                        ),
                    ));
                }
                if entry.get("reason").is_none() {
                    return Err(Error::manifest(
                        Path::new(MANIFEST),
                        format!(
                            "pair `{name}` is `params-only` and needs a `reason` recorded in the \
                             manifest, because a weakened gate that does not say why reads as \
                             a strong one"
                        ),
                    ));
                }
                Compare::ParamsOnly { tolerance }
            }
            other => {
                return Err(Error::manifest(
                    Path::new(MANIFEST),
                    format!(
                        "pair `{name}`: unknown `compare` value `{other}`; expected \
                         `parity-block` or `params-only`"
                    ),
                ));
            }
        };
        Ok(compare)
    }

    fn pair_args(entry: &toml_edit::Table, name: &str) -> Result<Vec<String>> {
        match entry.get("args") {
            None => Ok(Vec::new()),
            Some(item) => {
                let array = item.as_array().ok_or_else(|| {
                    Error::manifest(
                        Path::new(MANIFEST),
                        format!("pair `{name}`: `args` must be an array"),
                    )
                })?;
                array
                    .iter()
                    .map(|value| {
                        value.as_str().map(str::to_owned).ok_or_else(|| {
                            Error::manifest(
                                Path::new(MANIFEST),
                                format!("pair `{name}`: every `args` element must be a string"),
                            )
                        })
                    })
                    .collect::<Result<Vec<_>>>()
            }
        }
    }

    /// Reads one `[[unpaired]]`, returning which arm it names and the file.
    fn unpaired(entry: &toml_edit::Table) -> Result<(Arm, String)> {
        let rust = entry.get("rust");
        let python = entry.get("python");
        let (arm, item) = match (rust, python) {
            (Some(item), None) => (Arm::Rust, item),
            (None, Some(item)) => (Arm::Python, item),
            (Some(_), Some(_)) => {
                return Err(Error::manifest(
                    Path::new(MANIFEST),
                    "an `unpaired` entry names one arm, not both; a file that exists in both \
                     languages is a `pair`"
                        .to_owned(),
                ));
            }
            (None, None) => {
                return Err(Error::manifest(
                    Path::new(MANIFEST),
                    "an `unpaired` entry needs a `rust` or a `python` key".to_owned(),
                ));
            }
        };
        let file = string_value(item, "unpaired arm", "unpaired")?;
        if entry.get("reason").is_none() {
            return Err(Error::manifest(
                Path::new(MANIFEST),
                format!(
                    "unpaired `{file}` needs a `reason`; silent exclusion is forbidden (a gate \
                     that cannot go red is a gate nobody reads)"
                ),
            ));
        }
        Ok((arm, file))
    }
}

/// Which language an `unpaired` entry names.
#[derive(Debug, Clone, Copy)]
enum Arm {
    /// `examples/rust/<file>.rs`.
    Rust,
    /// `examples/python/<file>`.
    Python,
}

/// Returns the tables of an array-of-tables key.
fn array_of_tables<'doc>(
    item: &'doc toml_edit::Item,
    key: &str,
) -> Result<Vec<&'doc toml_edit::Table>> {
    item.as_array_of_tables()
        .map(|array| array.iter().collect())
        .ok_or_else(|| {
            Error::manifest(
                Path::new(MANIFEST),
                format!("`{key}` must be an array of tables, written `[[{key}]]`"),
            )
        })
}

/// Reads a required string field.
fn required_string(entry: &toml_edit::Table, key: &str, context: &str) -> Result<String> {
    let item = entry.get(key).ok_or_else(|| {
        Error::manifest(
            Path::new(MANIFEST),
            format!("{context}: missing required key `{key}`"),
        )
    })?;
    string_value(item, key, context)
}

/// Reads a string field's value.
fn string_value(item: &toml_edit::Item, key: &str, context: &str) -> Result<String> {
    item.as_str().map(str::to_owned).ok_or_else(|| {
        Error::manifest(
            Path::new(MANIFEST),
            format!("{context}: `{key}` must be a string"),
        )
    })
}

/// Fails when a paired Rust arm computes with a fused multiply-add.
///
/// Rule 1 of `examples/parity.toml`: a parity objective must be arithmetically
/// identical in both arms, and `f64::mul_add` has no counterpart before Python
/// 3.13. **This check exists because the gate itself cannot catch it.**
/// Measured when it was added: restoring `x.mul_add(x, -10.0 * cos(τx))` in the
/// rastrigin arm leaves the comparison green, because at *these* parameters the fused and unfused spellings agree to
/// the bit. That agreement is a property of the inputs, not of the expression — so
/// without this check the rule would be advice in a document, and the next parity
/// example could adopt the fused spelling and pass here while being wrong.
///
/// Comment lines are skipped, so the examples can — and do — explain *why* the
/// fused form is avoided.
fn forbid_fused_multiply_add(root: &Path, pair: &Pair) -> Result<()> {
    let relative = format!("{RUST_DIR}/{}.rs", pair.rust);
    let source = fs::read_to_string(root.join(&relative))
        .map_err(|source| Error::io(Path::new(&relative), source))?;
    for (number, line) in source.lines().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") || !trimmed.contains("mul_add") {
            continue;
        }
        return Err(Error::manifest(
            Path::new(MANIFEST),
            format!(
                "pair `{name}`: {relative}:{} computes with a fused multiply-add. A parity \
                 objective must be spelled identically in both arms, and Python before 3.13 has \
                 no `math.fma` — write `x * x + c` rather than `x.mul_add(x, c)`. The comparison \
                 cannot catch this for you: at some inputs the two spellings agree bit-for-bit, \
                 which is luck rather than equivalence (rule 1 in `examples/parity.toml`).",
                number + 1,
                name = pair.name,
            ),
        ));
    }
    Ok(())
}

/// Fails when a named file does not exist.
fn require_file(root: &Path, relative: &str, context: &str) -> Result<()> {
    if root.join(relative).is_file() {
        Ok(())
    } else {
        Err(Error::manifest(
            Path::new(MANIFEST),
            format!("{context} names `{relative}`, which does not exist"),
        ))
    }
}

/// Directory names never descended into while listing examples.
///
/// A Python toolchain's leavings, not examples. `__pycache__` in particular holds a
/// `.pyc` rather than a `.py`, but naming it costs nothing and says what the list
/// is for.
const NOT_EXAMPLES: &[&str] = &["__pycache__", ".mypy_cache", ".pytest_cache", ".venv"];

/// Every Rust example source under [`RUST_DIR`], as `/`-separated relative paths.
///
/// # Errors
///
/// [`Error::Io`] if the directory cannot be read.
pub fn rust_sources(root: &Path) -> Result<Vec<String>> {
    let mut found = Vec::new();
    sources(&root.join(RUST_DIR), RUST_DIR, "", "rs", &mut found)?;
    found.sort();
    Ok(found)
}

/// Every file with `extension` under `path`, relative to it and `/`-separated.
///
/// **Recursive, which the listing it replaced was not.** `read_dir` on the top level
/// alone meant a `.rs` or `.py` one directory down was in no `pair`, in no
/// `unpaired`, and invisible to the rule that makes silent exclusion impossible —
/// so the one way to add an unexamined example was to put it in a subdirectory.
/// It is now claimed by its path, `sub/example.rs`, which a `pair` can name and
/// which cargo cannot run without an explicit `[[example]] path`: either way the
/// decision is forced rather than skipped.
fn sources(
    path: &Path,
    origin: &str,
    prefix: &str,
    extension: &str,
    into: &mut Vec<String>,
) -> Result<()> {
    let entries = fs::read_dir(path).map_err(|source| Error::io(Path::new(origin), source))?;
    for entry in entries {
        let entry = entry.map_err(|source| Error::io(Path::new(origin), source))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let kind = entry
            .file_type()
            .map_err(|source| Error::io(Path::new(origin), source))?;
        if kind.is_dir() {
            if !NOT_EXAMPLES.contains(&name.as_str()) {
                sources(
                    &entry.path(),
                    origin,
                    &format!("{prefix}{name}/"),
                    extension,
                    into,
                )?;
            }
        } else if name.ends_with(&format!(".{extension}")) {
            into.push(format!("{prefix}{name}"));
        }
    }
    Ok(())
}

/// Fails when a file on disk appears in no entry.
///
/// This is the grammar's last rejection rule, and the reason the manifest is worth
/// having: adding an example forces a decision about whether it is paired.
fn unclaimed(
    root: &Path,
    directory: &str,
    extension: &str,
    claimed: &BTreeSet<String>,
    exempt: &[&str],
) -> Result<()> {
    let path: PathBuf = root.join(directory);
    let mut listed = Vec::new();
    sources(&path, directory, "", extension, &mut listed)?;
    let mut found: Vec<String> = listed
        .into_iter()
        .filter(|name| !exempt.contains(&name.as_str()) && !claimed.contains(name))
        .collect();
    if found.is_empty() {
        return Ok(());
    }
    found.sort();
    Err(Error::manifest(
        Path::new(MANIFEST),
        format!(
            "{directory}/{} appears in no `pair` and no `unpaired` entry. Add one: a pair if the \
             other language has the same example, an `unpaired` entry with a `reason` if it is \
             deliberately one-language. Silent exclusion is forbidden.",
            found.join(", ")
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::{Manifest, PYTHON_DIR, RUST_DIR};
    use crate::parity::block::Compare;
    use crate::test_support::TempDir;
    use crate::{error, generated_doc};
    use std::collections::BTreeSet;
    use std::fs;
    use toml_edit::DocumentMut;

    fn pair_with_tolerance(tolerance: &str) -> error::Result<super::Pair> {
        let source = format!(
            "[[pair]]\nname = \"test\"\nrust = \"test\"\npython = \"test.py\"\
             \ncompare = \"params-only\"\ntolerance = {tolerance}\nreason = \"test\"\n"
        );
        let document: DocumentMut = source.parse().unwrap();
        let entry = document["pair"]
            .as_array_of_tables()
            .unwrap()
            .get(0)
            .unwrap();
        Manifest::pair(entry)
    }

    fn parse_pair(source: &str) -> error::Result<super::Pair> {
        let document: DocumentMut = source.parse().unwrap();
        let entry = document["pair"]
            .as_array_of_tables()
            .unwrap()
            .get(0)
            .unwrap();
        Manifest::pair(entry)
    }

    #[test]
    fn comparison_defaults_to_parity_block_and_accepts_explicit_mode() {
        let default =
            parse_pair("[[pair]]\nname = \"test\"\nrust = \"test\"\npython = \"test.py\"\n")
                .unwrap();
        assert_eq!(default.compare, Compare::ParityBlock);

        let explicit = parse_pair(
            "[[pair]]\nname = \"test\"\nrust = \"test\"\npython = \"test.py\"\ncompare = \"parity-block\"\n",
        )
        .unwrap();
        assert_eq!(explicit.compare, Compare::ParityBlock);
    }

    #[test]
    fn params_only_requires_a_tolerance_and_reason() {
        let missing_tolerance = parse_pair(
            "[[pair]]\nname = \"test\"\nrust = \"test\"\npython = \"test.py\"\ncompare = \"params-only\"\nreason = \"known limitation\"\n",
        )
        .unwrap_err();
        assert!(
            missing_tolerance
                .to_string()
                .contains("needs a float `tolerance`")
        );

        let missing_reason = parse_pair(
            "[[pair]]\nname = \"test\"\nrust = \"test\"\npython = \"test.py\"\ncompare = \"params-only\"\ntolerance = 0.1\n",
        )
        .unwrap_err();
        assert!(missing_reason.to_string().contains("needs a `reason`"));
    }

    #[test]
    fn unknown_comparison_mode_is_rejected() {
        let error = parse_pair(
            "[[pair]]\nname = \"test\"\nrust = \"test\"\npython = \"test.py\"\ncompare = \"text\"\n",
        )
        .unwrap_err();
        assert!(error.to_string().contains("unknown `compare` value `text`"));
    }

    #[test]
    fn pair_args_default_empty_and_preserve_string_order() {
        let absent =
            parse_pair("[[pair]]\nname = \"test\"\nrust = \"test\"\npython = \"test.py\"\n")
                .unwrap();
        assert_eq!(absent.args, Vec::<String>::new());

        let specified = parse_pair(
            "[[pair]]\nname = \"test\"\nrust = \"test\"\npython = \"test.py\"\nargs = [\"--seed\", \"7\", \"--quiet\"]\n",
        )
        .unwrap();
        assert_eq!(specified.args, ["--seed", "7", "--quiet"]);
    }

    #[test]
    fn pair_args_reject_non_array_and_non_string_values() {
        let non_array = parse_pair(
            "[[pair]]\nname = \"test\"\nrust = \"test\"\npython = \"test.py\"\nargs = \"--seed\"\n",
        )
        .unwrap_err();
        assert!(non_array.to_string().contains("`args` must be an array"));

        let non_string = parse_pair(
            "[[pair]]\nname = \"test\"\nrust = \"test\"\npython = \"test.py\"\nargs = [\"--seed\", 7]\n",
        )
        .unwrap_err();
        assert!(
            non_string
                .to_string()
                .contains("every `args` element must be a string")
        );
    }

    #[test]
    fn params_only_accepts_finite_nonnegative_tolerances() {
        for (source, expected) in [("0.0", 0.0), ("0.25", 0.25)] {
            let pair = pair_with_tolerance(source).unwrap();
            assert_eq!(
                pair.compare,
                Compare::ParamsOnly {
                    tolerance: expected
                }
            );
        }
    }

    #[test]
    fn params_only_refuses_negative_or_nonfinite_tolerances() {
        for tolerance in ["-0.25", "inf", "-inf", "nan"] {
            pair_with_tolerance(tolerance).expect_err(&format!("accepted tolerance {tolerance}"));
        }
    }

    #[test]
    fn the_listing_descends_and_claims_a_subdirectory_by_its_path() {
        // The listing was one `read_dir` of the top level, so a `.rs` or a `.py` one
        // directory down was in no `pair`, in no `unpaired`, and invisible to the
        // rule that exists to make silent exclusion impossible — the one way to add
        // an unexamined example was to put it in a folder.
        let dir = TempDir::new("parity");
        let root = dir.path();
        let examples = root.join(RUST_DIR);
        fs::create_dir_all(examples.join("nested")).unwrap();
        fs::create_dir_all(examples.join("__pycache__")).unwrap();
        fs::write(examples.join("top.rs"), "fn main() {}\n").unwrap();
        fs::write(examples.join("nested/deep.rs"), "fn main() {}\n").unwrap();
        fs::write(examples.join("__pycache__/cached.rs"), "").unwrap();

        let mut found = Vec::new();
        super::sources(&examples, RUST_DIR, "", "rs", &mut found).unwrap();
        found.sort();
        assert_eq!(
            found,
            vec!["nested/deep.rs".to_owned(), "top.rs".to_owned()]
        );

        // Claimed by path, so a nested file that no entry names is still reported.
        let claimed = BTreeSet::from(["top.rs".to_owned()]);
        let error = super::unclaimed(root, RUST_DIR, "rs", &claimed, &[]).unwrap_err();
        assert!(error.to_string().contains("nested/deep.rs"), "{error}");
    }

    #[test]
    fn the_tree_gives_both_gates_something_to_do() {
        // `run-examples` and `check-parity` both used to report "0 …" at exit 0
        // when they found nothing, which reads in a CI log exactly like the gate
        // having held. Both refuse the empty case now; this is the measurement that
        // the case is not the one the repository is in.
        let root = generated_doc::repo_root();
        assert!(
            !super::rust_sources(root).unwrap().is_empty(),
            "{RUST_DIR} is empty"
        );
        let manifest = Manifest::load(root).unwrap();
        assert!(!manifest.pairs.is_empty(), "no `[[pair]]` to compare");
        // And every arm the manifest names is under the directory the listing walks.
        for pair in &manifest.pairs {
            assert!(root.join(format!("{RUST_DIR}/{}.rs", pair.rust)).is_file());
            assert!(root.join(format!("{PYTHON_DIR}/{}", pair.python)).is_file());
        }
    }
}
