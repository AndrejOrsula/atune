//! View 9 — doctor findings (the GUI half of `atune doctor`).
//!
//! The same advisory engine as `atune doctor` and the report's *Findings*
//! section runs here as text lines. Native study loading uses
//! [`atune::diagnose::Diagnosis::compute_snapshot`] over the canonical hydrated
//! snapshot; bundled browser demos use [`atune::diagnose::Diagnosis::compute`]
//! over their immutable [`StudyView`]. Both paths use sampler `None` — a viewer
//! has no `--sampler` flag and a study records no sampler, so the two
//! sampler-dependent findings are omitted exactly as `atune doctor` without
//! `--sampler` omits them. The rules that did not run are listed under
//! *Not checked*, and the closing caption says where to get the sampler ones.
//! The three states mirror the doctor and the report: findings, all-clear
//! (qualified whenever a rule did not run), or too-few-trials.
//!
//! The lines are **precomputed once** into [`StudyData`](crate::data::StudyData)
//! rather than per frame, for the same reason the importances are: the
//! engine's `Inert` rule runs PED-ANOVA, which has no business inside an
//! immediate-mode redraw.

use atune::diagnose;
use atune::diagnose::Diagnosis;
#[cfg(not(target_arch = "wasm32"))]
use atune_core::study::StudySnapshot;
use atune_core::study::StudyView;

/// Renders the diagnosis of `view` as display lines — one finding per
/// stanza (message, fix, optional paste-ready `try:`) or the all-clear line,
/// then the rules that did not run; or the single too-few line.
pub(crate) fn finding_lines(view: &StudyView) -> Vec<String> {
    finding_lines_for(&Diagnosis::compute(view, None))
}

/// Renders findings from one canonical hydrated observer snapshot. The policy,
/// constraints, and trial population therefore come from the same observation
/// as the GUI's best, history, Pareto, and importance views.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn finding_lines_snapshot(snapshot: &StudySnapshot) -> Vec<String> {
    finding_lines_for(&Diagnosis::compute_snapshot(snapshot, None))
}

fn finding_lines_for(diagnosis: &Diagnosis) -> Vec<String> {
    if diagnosis.insufficient_data {
        return vec![format!(
            "Too few trials to say anything yet ({} completed; the doctor needs at least {}).",
            diagnosis.completed,
            diagnose::MIN_TRIALS_TO_DIAGNOSE,
        )];
    }
    if diagnosis.findings.is_empty() && diagnosis.unchecked.is_empty() {
        return vec![format!(
            "{} completed trial(s) checked: nothing looks like it is costing you budget.",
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
            "{} completed trial(s) checked: nothing the checks that ran found is costing you \
             budget.",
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
    lines.push(
        "Advice from `atune doctor`, computed without a configured sampler; run \
         `atune doctor --sampler ...` for the two sampler-dependent findings."
            .to_owned(),
    );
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

    /// A pressed bound earns a boundary finding with its paste-ready line;
    /// the caption closes the list.
    #[test]
    fn a_pressed_bound_yields_a_finding_stanza() {
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        for n in 0..16_u32 {
            // The best values crowd the upper band; the rest sit interior.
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

    /// A clean study whose sampler and inert rules did not run is not an
    /// all-clear: the headline is qualified and the skipped rules are named.
    #[test]
    fn a_clean_study_names_the_checks_that_did_not_run() {
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        // The best four spread across the range; the rest sit mid-range.
        let spread = [10.0, 35.0, 60.0, 85.0];
        for n in 0..16_u32 {
            let x = spread.get(n as usize).copied().unwrap_or(50.0);
            view.upsert(trial(u64::from(n), x, f64::from(n)));
        }
        let lines = super::finding_lines(&view);
        let text = lines.join("\n");
        assert!(
            lines[0].contains("nothing the checks that ran found"),
            "a qualified headline:\n{text}"
        );
        assert!(
            !text.contains("nothing looks like it is costing you budget"),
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

    /// Below the doctor floor the view says so instead of guessing.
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
