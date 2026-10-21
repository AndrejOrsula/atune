//! `atune doctor` — read a study and report findings that likely cost you
//! budget.
//!
//! The CLI shell around [`atune::diagnose`]: load the study read-only, form
//! its `StudyView`, and render the resulting `Diagnosis` as a short text
//! report (`--format text`, the default) or as stable JSON (`--format json`),
//! the shape a CI sweep or a `jq` pipeline reads — see [reading a boundary
//! finding](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/#reading-a-boundary-finding).
//! It reads the journal **read-only** (no create, no lock), exactly as
//! `best`/`trials`/`report`/`importance` do. Best-effort snapshot reads and
//! pending finalizations are emitted as concise stderr status lines, keeping
//! the JSON stdout shape stable.
//!
//! # Where the sampler comes from
//!
//! `SamplerMismatch` and `BudgetStarved` only mean anything relative to the
//! sampler the study is actually configured with, and a `StudyView` has no way
//! to carry that fact — a sampler is a runtime object a caller injects, never
//! study-recorded data. `--sampler` (parsed as [`SamplerChoiceKind`], not the
//! narrower [`SamplerKind`](crate::cli::SamplerKind) `run`/`ask` use, since a
//! study `doctor` reads may have been created outside this CLI with a sampler
//! this binary never offers as a construction target) is this module's only
//! source for it. Leave it unset — for an imported study, or one whose sampler
//! `SamplerChoiceKind` cannot name (`Dehb`, `Carbs`, a third-party sampler) —
//! and those sampler-dependent findings are skipped rather than guessed.
//!
//! The native doctor also supplies the study's persisted growth policy through
//! its hydrated snapshot. That enables `GrowthStopped` and suppresses
//! `BoundaryPressure` on a braked side. The HTML report and native GUI use the
//! same persisted policy; raw-view callers without policy data remain
//! policy-free.

use core::fmt::Write as _;
use std::io;

use atune::auto_sampler::SamplerChoice;
use atune::diagnose::{self, Diagnosis, Finding, Unchecked};

use crate::cli::{DoctorArgs, OutputFormat, SamplerChoiceKind};
use crate::common::{self, CliResult};
use crate::summary;

/// Runs `atune doctor`.
///
/// # Exit status
///
/// `0` when there is nothing to report (including the too-few-trials case,
/// which is absence of evidence rather than a finding); **`3` when at least
/// one finding is reported**, in either output format, after the report is
/// flushed — the whole point of a separate command is that a nightly sweep
/// can *fail* when a bound is pressed, and only an exit status can
/// do that without a `jq` in the loop. `3` is deliberately distinct from the
/// binary's `1` (fault) and `2` (usage).
///
/// # Errors
///
/// [`CliError::Usage`](crate::common::CliError::Usage) if the study file is
/// absent or holds no study; [`CliError::Atune`](crate::common::CliError::Atune)
/// on a backend fault; [`CliError::Json`](crate::common::CliError::Json) if
/// `--format json` somehow fails to render (the `Diagnosis` shape is always
/// serializable; this only guards the `Result` `serde_json::to_string_pretty`
/// returns); [`CliError::Io`](crate::common::CliError::Io) if the report
/// cannot be flushed to stdout before the findings exit.
pub(crate) fn doctor(args: &DoctorArgs) -> CliResult<()> {
    let study = common::load_study_read_only(&args.study)?;
    let snapshot = study.snapshot();
    let sampler = args.sampler.map(sampler_choice);
    let diagnosis = Diagnosis::compute_snapshot(snapshot, sampler);
    match args.format {
        OutputFormat::Text => print!("{}", text_report(&diagnosis)),
        OutputFormat::Json => println!("{}", serde_json::to_string_pretty(&diagnosis)?),
    }
    summary::emit_observer_status(snapshot.consistency(), study.pending_finalizations());
    if !diagnosis.findings.is_empty() {
        // An undelivered report must not masquerade as a findings exit.
        io::Write::flush(&mut io::stdout())?;
        std::process::exit(3);
    }
    Ok(())
}

/// Maps the CLI's constructible sampler names onto `atune`'s own
/// discriminant, which the flag deliberately mirrors one-for-one (see the
/// module documentation).
const fn sampler_choice(kind: SamplerChoiceKind) -> SamplerChoice {
    match kind {
        SamplerChoiceKind::Random => SamplerChoice::Random,
        SamplerChoiceKind::Tpe => SamplerChoice::Tpe,
        SamplerChoiceKind::Qmc => SamplerChoice::Qmc,
        SamplerChoiceKind::Grid => SamplerChoice::Grid,
        SamplerChoiceKind::Nsga2 => SamplerChoice::Nsga2,
    }
}

/// The human-readable report: a headline, then one block per finding.
///
/// Every word of evidence and advice is the rule's own [`Finding::message`]
/// and [`Finding::fix`], exactly as `atune::diagnose` composed them — this
/// renderer contributes only the headline and the `!`/indentation shell
/// around them, rather than a second wording of the same advice.
fn text_report(diagnosis: &Diagnosis) -> String {
    if diagnosis.insufficient_data {
        return format!(
            "too few trials to say anything yet ({} completed; atune doctor needs at least \
             {})\n",
            diagnosis.completed,
            diagnose::MIN_TRIALS_TO_DIAGNOSE,
        );
    }
    if diagnosis.findings.is_empty() {
        if diagnosis.unchecked.is_empty() {
            return format!(
                "{} completed trial(s) checked: nothing looks like it is costing you budget\n",
                diagnosis.completed,
            );
        }
        // Not an all-clear: say what did not run.
        let mut out = format!(
            "{} completed trial(s) checked: nothing the checks that ran found is costing you \
             budget\n",
            diagnosis.completed,
        );
        out.push_str(&unchecked_block(&diagnosis.unchecked));
        return out;
    }
    let mut out = format!(
        "{} completed trial(s), {} finding(s) that likely cost you budget:\n\n",
        diagnosis.completed,
        diagnosis.findings.len(),
    );
    for finding in &diagnosis.findings {
        out.push_str(&finding_block(finding));
        out.push('\n');
    }
    if !diagnosis.unchecked.is_empty() {
        out.push_str(&unchecked_block(&diagnosis.unchecked));
        return out;
    }
    // Each block above already ends in a blank line; drop the last one so
    // the report ends on a single trailing newline, like every other
    // renderer in this crate.
    if out.ends_with('\n') {
        out.pop();
    }
    out
}

/// The rules that did not run, one `  - <kind>: <reason>` line each under a
/// `Not checked:` heading, so an empty findings list never reads as an
/// all-clear it is not.
fn unchecked_block(unchecked: &[Unchecked]) -> String {
    let mut out = String::from("Not checked:\n");
    for check in unchecked {
        let _ = writeln!(
            out,
            "  - {}: {}",
            check.kind,
            common::escape_plain_text(&check.reason)
        );
    }
    out
}

/// One finding as `! <headline>`, its evidence, its fix, and — when the fix
/// names a literal replacement — a paste-ready `Try:` line.
///
/// A parameter-level finding headlines the parameter name and puts the
/// evidence on its own indented line; a study-level finding
/// (`SamplerMismatch`, `BudgetStarved`, both `parameter: None`) has no name to
/// give the headline, so the evidence sentence — already a complete,
/// self-contained statement about the study — becomes the headline instead.
fn finding_block(finding: &Finding) -> String {
    let mut out = String::new();
    match &finding.parameter {
        Some(name) => {
            let _ = writeln!(out, "! {}", common::escape_plain_text(name));
            let _ = writeln!(out, "  {}", common::escape_plain_text(&finding.message));
        }
        None => {
            let _ = writeln!(out, "! {}", common::escape_plain_text(&finding.message));
        }
    }
    let _ = writeln!(
        out,
        "  Fix:  {}",
        common::escape_plain_text(&finding.fix.description)
    );
    if let Some(param_line) = &finding.fix.param_line {
        let _ = writeln!(out, "  Try:  {}", common::escape_plain_text(param_line));
    }
    out
}

#[cfg(test)]
mod tests {
    //! Snapshot tests for both renderers (the renderer contract gate): the exact
    //! bytes a user or a `jq` pipeline sees, pinned — not field asserts,
    //! which `diagnose/tests.rs` already has. The `Diagnosis` values are
    //! hand-built because the renderer's contract is over the *shape*, and a
    //! computed one would re-test the rules instead of the rendering.

    use atune::diagnose::{Diagnosis, Finding, Fix, Rule, Unchecked};
    use atune::space::Side;

    use super::text_report;

    fn boundary_finding() -> Finding {
        Finding {
            parameter: Some("x".to_owned()),
            message: "x's upper bound (uniform(0, 100)) is crowded: 100% of the top 6 trial(s) \
                      sit in the outer band, including the best trial"
                .to_owned(),
            fix: Fix {
                description: "widen x's upper bound and re-run — the suggested range roughly \
                              doubles the span on that side"
                    .to_owned(),
                param_line: Some("x=uniform(0, 200)".to_owned()),
            },
            rule: Rule::BoundaryPressure {
                side: Side::High,
                pressure: 1.0,
            },
        }
    }

    fn study_level_finding() -> Finding {
        Finding {
            parameter: None,
            message: "8 completed trial(s) is below the 50 the configured sampler wants before \
                      its model is trustworthy"
                .to_owned(),
            fix: Fix {
                description: "give the study a larger budget, or pick a cheaper sampler".to_owned(),
                param_line: None,
            },
            rule: Rule::BudgetStarved {
                completed: 8,
                needed: 50,
            },
        }
    }

    #[test]
    fn the_text_report_snapshot_is_exact() {
        let diagnosis = Diagnosis {
            completed: 24,
            insufficient_data: false,
            findings: vec![boundary_finding(), study_level_finding()],
            unchecked: vec![],
        };
        let expected = "\
24 completed trial(s), 2 finding(s) that likely cost you budget:

! x
  x's upper bound (uniform(0, 100)) is crowded: 100% of the top 6 trial(s) sit in the outer band, including the best trial
  Fix:  widen x's upper bound and re-run — the suggested range roughly doubles the span on that side
  Try:  x=uniform(0, 200)

! 8 completed trial(s) is below the 50 the configured sampler wants before its model is trustworthy
  Fix:  give the study a larger budget, or pick a cheaper sampler
";
        assert_eq!(text_report(&diagnosis), expected);
    }

    #[test]
    fn the_clean_and_insufficient_text_snapshots_are_exact() {
        let clean = Diagnosis {
            completed: 20,
            insufficient_data: false,
            findings: vec![],
            unchecked: vec![],
        };
        assert_eq!(
            text_report(&clean),
            "20 completed trial(s) checked: nothing looks like it is costing you budget\n"
        );
        let too_few = Diagnosis {
            completed: 3,
            insufficient_data: true,
            findings: vec![],
            unchecked: vec![],
        };
        assert_eq!(
            text_report(&too_few),
            "too few trials to say anything yet (3 completed; atune doctor needs at least 8)\n"
        );
    }

    #[test]
    fn the_json_snapshot_is_exact_and_rule_nested() {
        // The stable-JSON contract a CI sweep scripts against: measurements
        // live inside `rule`, tagged by `kind` — exactly what the how-to's
        // `jq` examples read. A shape change here is a breaking change.
        let diagnosis = Diagnosis {
            completed: 24,
            insufficient_data: false,
            findings: vec![boundary_finding()],
            unchecked: vec![],
        };
        let expected = r#"{
  "completed": 24,
  "insufficient_data": false,
  "findings": [
    {
      "parameter": "x",
      "message": "x's upper bound (uniform(0, 100)) is crowded: 100% of the top 6 trial(s) sit in the outer band, including the best trial",
      "fix": {
        "description": "widen x's upper bound and re-run — the suggested range roughly doubles the span on that side",
        "param_line": "x=uniform(0, 200)"
      },
      "rule": {
        "kind": "BoundaryPressure",
        "side": "High",
        "pressure": 1.0
      }
    }
  ]
}"#;
        assert_eq!(serde_json::to_string_pretty(&diagnosis).unwrap(), expected);
    }

    fn sampler_unchecked() -> Vec<Unchecked> {
        ["SamplerMismatch", "BudgetStarved"]
            .into_iter()
            .map(|kind| Unchecked {
                kind,
                reason: "needs the study's configured sampler, which was not given".to_owned(),
            })
            .collect()
    }

    /// A clean diagnosis with a skipped rule is not an all-clear: the
    /// headline is qualified and the skipped rules are named, with and
    /// without findings, and the JSON carries them under `unchecked`.
    #[test]
    fn skipped_rules_are_named_instead_of_an_all_clear() {
        let mut unchecked = vec![Unchecked {
            kind: "Inert",
            reason: "needs at least 32 completed trials (20 so far)".to_owned(),
        }];
        unchecked.extend(sampler_unchecked());
        let clean = Diagnosis {
            completed: 20,
            insufficient_data: false,
            findings: vec![],
            unchecked: unchecked.clone(),
        };
        assert_eq!(
            text_report(&clean),
            "\
20 completed trial(s) checked: nothing the checks that ran found is costing you budget
Not checked:
  - Inert: needs at least 32 completed trials (20 so far)
  - SamplerMismatch: needs the study's configured sampler, which was not given
  - BudgetStarved: needs the study's configured sampler, which was not given
"
        );

        let found = Diagnosis {
            completed: 24,
            insufficient_data: false,
            findings: vec![boundary_finding()],
            unchecked: sampler_unchecked(),
        };
        let text = text_report(&found);
        assert!(
            text.ends_with(
                "  Try:  x=uniform(0, 200)\n\nNot checked:\n  - SamplerMismatch: needs the \
                 study's configured sampler, which was not given\n  - BudgetStarved: needs the \
                 study's configured sampler, which was not given\n"
            ),
            "{text}"
        );

        let json: serde_json::Value = serde_json::to_value(&clean).unwrap();
        assert_eq!(json["unchecked"][0]["kind"], "Inert");
        assert_eq!(json["unchecked"].as_array().map(Vec::len), Some(3));
    }
}
