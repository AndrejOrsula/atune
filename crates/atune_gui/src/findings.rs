//! View 9: `atune doctor` findings, shown as text.
//!
//! Native studies use [`Diagnosis::compute_snapshot`]; browser demos use
//! [`Diagnosis::compute`]. Both run without a configured sampler, so
//! sampler-dependent checks are listed as not checked. The headline only says
//! all clear when every check ran. Findings are precomputed because the inert
//! check runs PED-ANOVA.

use atune::diagnose;
use atune::diagnose::Diagnosis;
#[cfg(not(target_arch = "wasm32"))]
use atune_core::study::StudySnapshot;
use atune_core::study::StudyView;

/// Formats findings, skipped checks, or the insufficient-data message.
pub(crate) fn finding_lines(view: &StudyView) -> Vec<String> {
    finding_lines_for(&Diagnosis::compute(view, None))
}

/// Formats findings from the same hydrated snapshot used by the other views.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn finding_lines_snapshot(snapshot: &StudySnapshot) -> Vec<String> {
    finding_lines_for(&Diagnosis::compute_snapshot(snapshot, None))
}

fn finding_lines_for(diagnosis: &Diagnosis) -> Vec<String> {
    if diagnosis.insufficient_data {
        return vec![format!(
            "Too few trials: {} complete; at least {} needed.",
            diagnosis.completed,
            diagnose::MIN_TRIALS_TO_DIAGNOSE,
        )];
    }
    if diagnosis.findings.is_empty() && diagnosis.unchecked.is_empty() {
        return vec![format!(
            "{} completed trials checked; no budget issues found.",
            diagnosis.completed,
        )];
    }
    let mut lines = finding_summary(diagnosis);
    append_findings(&mut lines, diagnosis);
    append_unchecked(&mut lines, diagnosis);
    append_advice(&mut lines);
    lines
}

fn finding_summary(diagnosis: &Diagnosis) -> Vec<String> {
    let mut lines = Vec::new();
    if diagnosis.findings.is_empty() {
        lines.push(format!(
            "{} completed trials checked; no issues found in checks that ran.",
            diagnosis.completed,
        ));
    }
    lines
}

fn append_findings(lines: &mut Vec<String>, diagnosis: &Diagnosis) {
    for finding in &diagnosis.findings {
        if !lines.is_empty() {
            lines.push(String::new());
        }
        let subject = finding.parameter.as_deref().unwrap_or("study");
        lines.push(format!("{subject}: {}", finding.message));
        lines.push(format!("  fix: {}", finding.fix.description));
        if let Some(param_line) = &finding.fix.param_line {
            lines.push(format!("  try: {param_line}"));
        }
    }
}

fn append_unchecked(lines: &mut Vec<String>, diagnosis: &Diagnosis) {
    if !diagnosis.unchecked.is_empty() {
        lines.push(String::new());
        lines.push("Not checked:".to_owned());
        for check in &diagnosis.unchecked {
            lines.push(format!("  {}: {}", check.kind, check.reason));
        }
    }
}

fn append_advice(lines: &mut Vec<String>) {
    lines.push(String::new());
    lines.push("For sampler-dependent findings, run `atune doctor --sampler ...`.".to_owned());
}

#[cfg(test)]
mod tests {
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::space::{Distribution, ParamValue};
    use atune_core::study::{Direction, StudyView};
    use atune_core::trial::{FrozenTrial, TrialState};

    const STUDY: StudyId = StudyId::new(0);

    fn trial(number: u64, x: f64, value: f64) -> FrozenTrial {
        let mut trial =
            FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
        trial.state = TrialState::Complete;
        trial.values = Some(vec![value]);
        trial.params.insert("x", ParamValue::F64(x));
        trial.distributions.insert(
            "x".to_owned(),
            Distribution::try_new_with_float(0.0, 100.0).unwrap(),
        );
        trial
    }

    #[test]
    fn a_pressed_bound_yields_a_finding_stanza() {
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        for n in 0..16_u32 {
            let x = if n < 8 {
                99.0 + f64::from(n) * 0.1
            } else {
                f64::from(n) * 5.0
            };
            view.upsert(trial(u64::from(n), x, -x));
        }
        let lines = super::finding_lines(&view);
        let text = lines.join("\n");
        assert!(
            text.contains("x:") && text.contains("try: x="),
            "a boundary finding with its Try line:\n{text}"
        );
        assert!(
            text.contains("atune doctor"),
            "the caption routes to the CLI:\n{text}"
        );
    }

    #[test]
    fn a_clean_study_names_the_checks_that_did_not_run() {
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        let spread = [10.0, 35.0, 60.0, 85.0];
        for n in 0..16_u32 {
            let x = spread.get(n as usize).copied().unwrap_or(50.0);
            view.upsert(trial(u64::from(n), x, f64::from(n)));
        }
        let lines = super::finding_lines(&view);
        let text = lines.join("\n");
        assert!(
            lines[0].contains("no issues found in checks that ran"),
            "a qualified headline:\n{text}"
        );
        assert!(
            !text.contains("no budget issues found"),
            "no unqualified all-clear:\n{text}"
        );
        for expected in [
            "Not checked:",
            "  Inert: needs at least 32 completed trials (16 so far)",
            "  SamplerMismatch: needs the study's configured sampler",
            "  BudgetStarved: needs the study's configured sampler",
        ] {
            assert!(text.contains(expected), "missing `{expected}`:\n{text}");
        }
    }

    #[test]
    fn too_few_trials_say_so() {
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        view.upsert(trial(0, 5.0, 1.0));
        let lines = super::finding_lines(&view);
        let [line] = lines.as_slice() else {
            panic!("expected one finding line");
        };
        assert!(line.contains("Too few trials"), "{line}");
    }
}
