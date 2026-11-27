//! Self-contained HTML document rendering for `atune report`.

use core::fmt::Write as _;

use atune::diagnose::Diagnosis;
use atune::id::StudyId;
use atune::storage::SnapshotConsistency;
use atune::study::StudyView;
use atune::trial::{FrozenTrial, TrialState};

use super::chart;
use super::chart::Marks;
use crate::common;
use crate::summary::{self, StudySummary};
use atune::diagnose::Unchecked;
use atune::importance::ParamImportance;
use atune::{diagnose, importance};

/// Renders a study summary as one self-contained HTML document.
///
/// Deterministic: given the same [`StudySummary`] it returns byte-identical text
/// (no wall-clock time, no random ids, every collection iterated in a stable
/// order), so snapshot tests can pin the output.
pub(crate) fn render_html(summary: &StudySummary) -> String {
    let mut out = String::new();
    out.push_str("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n");
    out.push_str("<meta charset=\"utf-8\">\n");
    out.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n");
    let _ = writeln!(out, "<title>atune report — {}</title>", esc(&summary.name));
    out.push_str("<style>\n");
    out.push_str(STYLE);
    out.push_str("</style>\n</head>\n<body>\n");

    push_header(&mut out, summary);
    push_consistency(&mut out, summary);
    push_cards(&mut out, summary);
    push_pending(&mut out, summary);
    push_best(&mut out, summary);
    push_pareto(&mut out, summary);
    push_history(&mut out, summary);
    push_parameters(&mut out, summary);
    push_importance(&mut out, summary);
    push_findings(&mut out, summary);
    push_trials(&mut out, summary);

    out.push_str("<footer>Self-contained report from <code>atune report</code>.</footer>\n");
    out.push_str("</body>\n</html>\n");
    out
}

/// The inline stylesheet. No external fonts, images or scripts.
const STYLE: &str = "\
:root{color-scheme:light dark;--fg:#1a1a1a;--muted:#666;--bg:#ffffff;--panel:#f6f7f9;--line:#d0d3d9;--accent:#2b6cb0;--dot:#2b6cb0}\
@media(prefers-color-scheme:dark){:root{--fg:#e6e6e6;--muted:#9aa0a6;--bg:#16181d;--panel:#1e2128;--line:#333842;--accent:#63b3ed;--dot:#63b3ed}}\
*{box-sizing:border-box}\
body{margin:0;padding:24px;font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:var(--fg);background:var(--bg);max-width:900px;margin-inline:auto}\
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 10px;border-bottom:1px solid var(--line);padding-bottom:4px}\
.sub{color:var(--muted);margin:0 0 8px}\
.cards{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0}\
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 14px;min-width:104px}\
.card .n{font-size:22px;font-weight:600}.card .l{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.03em}\
table{border-collapse:collapse;width:100%;font-size:14px}\
th,td{text-align:left;padding:5px 10px;border-bottom:1px solid var(--line);white-space:nowrap}\
th{color:var(--muted);font-weight:600}\
.tablewrap{overflow-x:auto}\
code{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px}\
.chartwrap{overflow-x:auto}\
svg.chart{max-width:100%;height:auto;background:var(--panel);border:1px solid var(--line);border-radius:8px}\
svg.chart .axis{stroke:var(--line);stroke-width:1}\
svg.chart .series{fill:none;stroke:var(--accent);stroke-width:1.5}\
svg.chart .dot{fill:var(--dot)}\
svg.chart text{fill:var(--muted);font:11px system-ui,sans-serif}\
.caption{color:var(--muted);font-size:12px;margin:4px 0 0}\
.empty{color:var(--muted);font-style:italic}\
footer{color:var(--muted);font-size:12px;margin-top:32px;border-top:1px solid var(--line);padding-top:10px}\
";

/// The title and study metadata.
fn push_header(out: &mut String, summary: &StudySummary) {
    let _ = writeln!(out, "<h1>{}</h1>", esc(&summary.name));
    let mut sub = format!(
        "direction: {} · seed: {} · resource unit: {}",
        esc(&summary.direction_label()),
        summary.seed,
        esc(&summary.resource_unit),
    );
    if let Some(names) = &summary.metric_names {
        let _ = write!(sub, " · metrics: {}", esc(&names.join(", ")));
    }
    let _ = writeln!(out, "<p class=\"sub\">{sub}</p>");
}

/// The count cards and the best value.
fn push_cards(out: &mut String, summary: &StudySummary) {
    let c = summary.counts;
    out.push_str("<div class=\"cards\">\n");
    push_card(out, c.total, "total");
    push_card(out, c.complete, "complete");
    push_card(out, c.running, "running");
    push_card(out, c.pruned, "pruned");
    push_card(out, c.failed, "failed");
    if c.waiting > 0 {
        push_card(out, c.waiting, "waiting");
    }
    if c.paused > 0 {
        push_card(out, c.paused, "paused");
    }
    out.push_str("</div>\n");
}

/// One count card.
fn push_card(out: &mut String, n: usize, label: &str) {
    let _ = writeln!(
        out,
        "<div class=\"card\"><div class=\"n\">{n}</div><div class=\"l\">{label}</div></div>"
    );
}

/// A best-effort backend read is still useful, but it must be visible in the
/// human report rather than being mistaken for one atomic observation.
fn push_consistency(out: &mut String, summary: &StudySummary) {
    if summary.consistency == SnapshotConsistency::BestEffort {
        out.push_str(
            "<p><strong>Snapshot consistency: BestEffort</strong>. This read may span concurrent writes.</p>\n",
        );
    }
}

/// Pending terminal finalizations, rendered as state rather than work. An
/// observer reports the phase and acknowledged effect ids but never advances
/// the outbox.
fn push_pending(out: &mut String, summary: &StudySummary) {
    let pending: Vec<_> = summary
        .pending_finalizations
        .iter()
        .filter(|record| !record.phase.is_done())
        .collect();
    if pending.is_empty() {
        return;
    }
    let _ = writeln!(out, "<h2>Pending finalizations ({})</h2>", pending.len());
    out.push_str(
        "<div class=\"tablewrap\"><table>\n<thead><tr><th>trial</th><th>worker</th><th>epoch</th><th>phase</th><th>completed effects</th></tr></thead>\n<tbody>\n",
    );
    for record in pending {
        let completed = if record.completed_effects.is_empty() {
            "none".to_owned()
        } else {
            record
                .completed_effects
                .iter()
                .map(|key| key.effect_id().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let _ = writeln!(
            out,
            "<tr><td><code>{}</code></td><td><code>{}</code></td><td><code>{}</code></td><td><code>{:?}</code></td><td><code>{}</code></td></tr>",
            record.key.trial_id().get(),
            record.key.worker().get(),
            record.key.epoch(),
            record.phase,
            esc(&completed),
        );
    }
    out.push_str("</tbody>\n</table></div>\n");
}

/// [`summary::no_best_reason`] as a sentence of prose.
fn no_best_sentence(summary: &StudySummary) -> String {
    let reason = summary::no_best_reason(summary.counts.complete > 0);
    format!("{}{}.", reason[..1].to_ascii_uppercase(), &reason[1..])
}

/// The best trial and its parameters.
fn push_best(out: &mut String, summary: &StudySummary) {
    out.push_str("<h2>Best trial</h2>\n");
    let Some(trial) = &summary.best else {
        let msg = if summary.is_multi_objective() {
            format!(
                "This study has {} objectives and no single best trial. See the Pareto front.",
                summary.directions.len()
            )
        } else {
            no_best_sentence(summary)
        };
        let _ = writeln!(out, "<p class=\"empty\">{}</p>", esc(&msg));
        return;
    };
    let value = summary
        .best_objective_text()
        .unwrap_or_else(|| "—".to_owned());
    let _ = writeln!(
        out,
        "<p><strong>Trial #{}</strong> · objective = <code>{}</code></p>",
        trial.number.get(),
        esc(&value)
    );
    out.push_str("<div class=\"tablewrap\"><table>\n<thead><tr><th>parameter</th><th>value</th></tr></thead>\n<tbody>\n");
    for (name, param) in &trial.params {
        let _ = writeln!(
            out,
            "<tr><td><code>{}</code></td><td><code>{}</code></td></tr>",
            esc(name),
            esc(&common::render_value(trial.distributions.get(name), param))
        );
    }
    out.push_str("</tbody>\n</table></div>\n");
}

/// The canonical multi-objective front. A multi-objective study has no single
/// winner, so the report lists the constrained front in trial-number order;
/// when every declared candidate is infeasible, that same front is the
/// least-violating set rather than an empty result.
fn push_pareto(out: &mut String, summary: &StudySummary) {
    if !summary.is_multi_objective() || summary.pareto_front.is_empty() {
        return;
    }
    let _ = writeln!(
        out,
        "<h2>Pareto front ({})</h2>",
        summary.pareto_front.len()
    );
    if summary.pareto_front_is_least_violating() {
        out.push_str(
            "<p class=\"caption\">No feasible trial. The least-violating front is shown.</p>\n",
        );
    }
    out.push_str(
        "<div class=\"tablewrap\"><table>\n<thead><tr><th>#</th><th>objective</th></tr></thead>\n<tbody>\n",
    );
    for trial in &summary.pareto_front {
        let _ = writeln!(
            out,
            "<tr><td><code>{}</code></td><td><code>{}</code></td></tr>",
            trial.number.get(),
            esc(&summary::objective_cell(trial)),
        );
    }
    out.push_str("</tbody>\n</table></div>\n");
}

/// The optimization-history chart (best value so far vs trial number).
fn push_history(out: &mut String, summary: &StudySummary) {
    out.push_str("<h2>Optimization history</h2>\n");
    if summary.is_multi_objective() {
        out.push_str(
            "<p class=\"empty\">A multi-objective study has no single best-value curve.</p>\n",
        );
        return;
    }
    if summary.history.is_empty() {
        let _ = writeln!(
            out,
            "<p class=\"empty\">{}</p>",
            esc(&no_best_sentence(summary))
        );
        return;
    }
    #[expect(clippy::cast_precision_loss, reason = "trial number for a plot axis")]
    let points: Vec<(f64, f64)> = summary
        .history
        .iter()
        .map(|&(number, value)| (number as f64, value))
        .collect();
    out.push_str("<div class=\"chartwrap\">\n");
    out.push_str(&chart::chart_svg(&points, Marks::Line));
    out.push_str("</div>\n");
    out.push_str("<p class=\"caption\">x: trial number · y: best objective so far</p>\n");
}

/// One scatter per parameter: its value against the trial's objective.
fn push_parameters(out: &mut String, summary: &StudySummary) {
    out.push_str("<h2>Parameters</h2>\n");
    if summary.is_multi_objective() {
        out.push_str(
            "<p class=\"empty\">Per-parameter objective scatter needs a single objective.</p>\n",
        );
        return;
    }
    if summary.param_order.is_empty() {
        out.push_str("<p class=\"empty\">No parameters recorded.</p>\n");
        return;
    }
    for name in &summary.param_order {
        let _ = writeln!(out, "<h3><code>{}</code></h3>", esc(name));
        let points = chart::param_points(summary, name);
        if points.is_empty() {
            out.push_str("<p class=\"empty\">No completed trials set this parameter.</p>\n");
            continue;
        }
        out.push_str("<div class=\"chartwrap\">\n");
        out.push_str(&chart::chart_svg(&points, Marks::Points));
        out.push_str("</div>\n");
        let _ = writeln!(
            out,
            "<p class=\"caption\">x: <code>{}</code> · y: objective (one point per completed trial)</p>",
            esc(name)
        );
    }
}

/// The PED-ANOVA hyperparameter-importance table.
///
/// The report is a pure function of the [`StudySummary`], and so is this
/// section: it rebuilds a [`StudyView`] from the summary's trials (a lossless
/// round-trip — the summary already carries every trial's params,
/// distributions, value and state) and runs the deterministic
/// [`param_importances`](atune::importance::param_importances), so the output
/// stays stable in snapshot tests.
///
/// Single-objective only: a multi-objective study skips the section with a note,
/// exactly as the history and per-parameter sections do (there is no one
/// objective to rank against without picking one silently). A study with fewer
/// than three completed trials, or no parameters shared across them, also shows
/// a note rather than a table of zeros.
fn push_importance(out: &mut String, summary: &StudySummary) {
    out.push_str("<h2>Parameter importance</h2>\n");
    if summary.is_multi_objective() {
        out.push_str("<p class=\"empty\">Available for single-objective studies only.</p>\n");
        return;
    }
    // Count only the trials `param_importances` will actually use, not every
    // `Complete` one. The algorithm drops completed trials whose objective is
    // non-finite (its `objective_value(..).filter(is_finite)` predicate), so a study
    // with three `Complete` trials but fewer than three *finite-objective* ones
    // would clear a naive state-only guard, then fall into the algorithm's own
    // `n_trials <= 2` early-out — which returns all-zeros and renders as a
    // misleading uniform `1/n` importance table. Mirror the filter here so the
    // "needs at least three" note fires when there are <3 usable trials.
    let usable = summary
        .trials
        .iter()
        .filter(|trial| trial.state == TrialState::Complete)
        .filter(|trial| trial.single_objective_value().is_some_and(f64::is_finite))
        .count();
    if usable < 3 {
        out.push_str(
            "<p class=\"empty\">At least three completed trials are required for importance.</p>\n",
        );
        return;
    }
    // A bad objective index cannot happen here (objective 0 of a
    // single-objective study), so any error is a genuine backend fault; the
    // report must still render, so note it rather than abort the document.
    let Ok(importances) = importance_of(summary) else {
        out.push_str(
            "<p class=\"empty\">Parameter importance is unavailable for this study.</p>\n",
        );
        return;
    };
    if importances.is_empty() {
        out.push_str(
            "<p class=\"empty\">No parameters are shared across the completed trials.</p>\n",
        );
        return;
    }
    out.push_str("<div class=\"tablewrap\"><table>\n<thead><tr><th>parameter</th><th>importance</th></tr></thead>\n<tbody>\n");
    for ParamImportance {
        name,
        importance: value,
    } in &importances
    {
        let _ = writeln!(
            out,
            "<tr><td><code>{}</code></td><td><code>{}</code></td></tr>",
            esc(name),
            esc(&format!("{value:.4}")),
        );
    }
    out.push_str("</tbody>\n</table></div>\n");
    out.push_str("<p class=\"caption\">PED-ANOVA scores sum to one; highest first.</p>\n");
}

/// The normalized PED-ANOVA importances for objective 0, computed from a
/// [`StudyView`] rebuilt out of the summary's trials.
fn importance_of(summary: &StudySummary) -> atune::Result<Vec<ParamImportance>> {
    // The study id is irrelevant to the computation (importance reads only the
    // trials and directions), so any id serves; the CLI's one-study-per-file
    // convention numbers it zero.
    let mut view = StudyView::new(StudyId::new(0), summary.directions.clone(), None);
    for trial in &summary.trials {
        view.upsert(trial.clone());
    }
    let raw = importance::param_importances(&view, 0)?;
    Ok(atune::normalized(&raw))
}

/// The `atune doctor` findings, rendered into the report (the findings need
/// only the advisory engine).
///
/// Like [`push_importance`], a pure function of the [`StudySummary`]: the
/// [`StudyView`] is rebuilt from the summary's trials and handed, with its
/// persisted policy, to deterministic [`Diagnosis::compute_with_policy`], so
/// the section stays stable in snapshot tests. The sampler is `None` — a report has no `--sampler`
/// flag and a study records no sampler — so the two sampler-dependent
/// findings are omitted exactly as `atune doctor` without `--sampler` omits
/// them, and the caption says where to get them. Works unchanged on a
/// multi-objective study (the advisory engine ranks its Pareto front).
fn push_findings(out: &mut String, summary: &StudySummary) {
    out.push_str("<h2>Findings</h2>\n");
    let mut view = StudyView::new(StudyId::new(0), summary.directions.clone(), None);
    for trial in &summary.trials {
        view.upsert(trial.clone());
    }
    let diagnosis = Diagnosis::compute_with_policy(&view, None, &summary.policy);
    if diagnosis.insufficient_data {
        let _ = writeln!(
            out,
            "<p class=\"empty\">At least {} completed trials are needed; this study has {}.</p>",
            diagnose::MIN_TRIALS_TO_DIAGNOSE,
            diagnosis.completed,
        );
        return;
    }
    if diagnosis.findings.is_empty() {
        if diagnosis.unchecked.is_empty() {
            let _ = writeln!(
                out,
                "<p class=\"empty\">No budget issues found in {} completed trials.</p>",
                diagnosis.completed,
            );
            return;
        }
        let _ = writeln!(
            out,
            "<p class=\"empty\">Available checks found no budget issues in {} completed trials.</p>",
            diagnosis.completed,
        );
        push_unchecked(out, &diagnosis.unchecked);
        return;
    }
    out.push_str("<div class=\"tablewrap\"><table>\n<thead><tr><th>parameter</th><th>finding</th><th>fix</th></tr></thead>\n<tbody>\n");
    for finding in &diagnosis.findings {
        let parameter = finding.parameter.as_deref().map_or_else(
            || "<em>study</em>".to_owned(),
            |name| format!("<code>{}</code>", esc(name)),
        );
        let mut fix = esc(&finding.fix.description);
        if let Some(param_line) = &finding.fix.param_line {
            let _ = write!(fix, " — try <code>{}</code>", esc(param_line));
        }
        let _ = writeln!(
            out,
            "<tr><td>{parameter}</td><td>{}</td><td>{fix}</td></tr>",
            esc(&finding.message),
        );
    }
    out.push_str("</tbody>\n</table></div>\n");
    push_unchecked(out, &diagnosis.unchecked);
}

/// The rules the diagnosis did not run, then the caption routing to the
/// sampler-aware CLI — after the findings table, or after a qualified
/// all-clear note.
fn push_unchecked(out: &mut String, unchecked: &[Unchecked]) {
    if !unchecked.is_empty() {
        out.push_str("<p class=\"caption\">Not checked:</p>\n<ul>\n");
        for check in unchecked {
            let _ = writeln!(
                out,
                "<li><code>{}</code>: {}</li>",
                esc(check.kind),
                esc(&check.reason)
            );
        }
        out.push_str("</ul>\n");
    }
    out.push_str(
        "<p class=\"caption\">Run <code>atune doctor --sampler …</code> for sampler-dependent findings.</p>\n",
    );
}

/// The full trials table, in trial-number order.
fn push_trials(out: &mut String, summary: &StudySummary) {
    let _ = writeln!(out, "<h2>Trials ({})</h2>", summary.trials.len());
    if summary.trials.is_empty() {
        out.push_str("<p class=\"empty\">No trials yet.</p>\n");
        return;
    }
    if summary.is_multi_objective() {
        out.push_str(
            "<div class=\"tablewrap\"><table>\n<thead><tr><th>#</th><th>state</th><th>objective</th><th>front</th><th>params</th></tr></thead>\n<tbody>\n",
        );
    } else {
        out.push_str(
            "<div class=\"tablewrap\"><table>\n<thead><tr><th>#</th><th>state</th><th>objective</th><th>params</th></tr></thead>\n<tbody>\n",
        );
    }
    for trial in &summary.trials {
        if summary.is_multi_objective() {
            let marker = if summary.is_on_pareto_front(trial.number.get()) {
                "front"
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "<tr><td>{}</td><td>{}</td><td><code>{}</code></td><td>{marker}</td><td><code>{}</code></td></tr>",
                trial.number.get(),
                trial.state.as_str(),
                esc(&summary::objective_cell(trial)),
                esc(&params_html(trial)),
            );
        } else {
            let _ = writeln!(
                out,
                "<tr><td>{}</td><td>{}</td><td><code>{}</code></td><td><code>{}</code></td></tr>",
                trial.number.get(),
                trial.state.as_str(),
                esc(&summary::objective_cell(trial)),
                esc(&params_html(trial)),
            );
        }
    }
    out.push_str("</tbody>\n</table></div>\n");
}

/// A trial's parameters as `name=value, …`, using the shared inline renderer.
fn params_html(trial: &FrozenTrial) -> String {
    summary::params_inline(trial)
}

/// HTML-escapes text for safe interpolation into element content or attributes.
pub(super) fn esc(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::summary::{self, StudySummary};
    use atune::id::{StudyId, TrialId, TrialNumber, WorkerId};
    use atune::space::{Distribution, ParamValue};
    use atune::storage::{
        FinalizationIntent, OutboxEffectKey, OutboxKey, OutboxPhase, OutboxRecord,
        SnapshotConsistency, TerminalOutcome,
    };
    use atune::study::{Direction, StudyConfig, StudyView};
    use atune::trial::{FrozenTrial, TrialState};

    const STUDY: StudyId = StudyId::new(0);

    fn trial(number: u64, state: TrialState, value: Option<f64>, lr: f64) -> FrozenTrial {
        let mut trial =
            FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
        trial.state = state;
        trial.values = value.map(|v| vec![v]);
        trial.params.insert("lr", ParamValue::F64(lr));
        trial.distributions.insert(
            "lr".to_owned(),
            Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
        );
        trial
    }

    /// A trial carrying two parameters — a log-float `lr` and a linear-int
    /// `units` — for the multi-parameter importance-table snapshot.
    fn trial2(
        number: u64,
        state: TrialState,
        value: Option<f64>,
        lr: f64,
        units: i64,
    ) -> FrozenTrial {
        let mut trial =
            FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
        trial.state = state;
        trial.values = value.map(|v| vec![v]);
        trial.params.insert("lr", ParamValue::F64(lr));
        trial.distributions.insert(
            "lr".to_owned(),
            Distribution::try_new_with_log_float(1e-5, 1e-1).unwrap(),
        );
        trial.params.insert("units", ParamValue::I64(units));
        trial.distributions.insert(
            "units".to_owned(),
            Distribution::try_new_with_int(1, 512).unwrap(),
        );
        trial
    }

    /// A maximizing two-parameter study where the objective tracks `lr` and
    /// `units` is noise — so `lr` is the more important parameter.
    fn two_param_summary() -> StudySummary {
        let config = StudyConfig::new("two-param")
            .with_seed(7)
            .with_directions([Direction::Maximize])
            .unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Maximize], None);
        view.upsert(trial2(0, TrialState::Complete, Some(1.0), 1e-5, 256));
        view.upsert(trial2(1, TrialState::Complete, Some(2.0), 1e-4, 1));
        view.upsert(trial2(2, TrialState::Complete, Some(3.0), 1e-3, 512));
        view.upsert(trial2(3, TrialState::Complete, Some(4.0), 1e-2, 128));
        view.upsert(trial2(4, TrialState::Complete, Some(5.0), 3e-2, 64));
        view.upsert(trial2(5, TrialState::Complete, Some(6.0), 1e-1, 400));
        StudySummary::new(&config, &view)
    }

    /// The `(parameter, importance)` cells of the rendered importance table, in
    /// render order. Panics if the section is not a table (e.g. shows a note).
    fn importance_rows(html: &str) -> Vec<(String, String)> {
        let after = html
            .split_once("Parameter importance</h2>")
            .expect("importance section")
            .1;
        let tbody = after
            .split_once("<tbody>")
            .expect("importance table body")
            .1
            .split_once("</tbody>")
            .expect("importance table body end")
            .0;
        tbody
            .split("<tr>")
            .filter_map(|row| {
                let cells: Vec<&str> = row.split("<code>").skip(1).collect();
                let &[name, value] = cells.as_slice() else {
                    return None;
                };
                let cell = |raw: &str| raw.split_once("</code>").expect("cell").0.to_owned();
                Some((cell(name), cell(value)))
            })
            .collect()
    }

    fn demo_summary() -> StudySummary {
        let config = StudyConfig::new("demo-study")
            .with_seed(42)
            .with_directions([Direction::Maximize])
            .unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Maximize], None);
        view.upsert(trial(0, TrialState::Complete, Some(100.0), 1e-3));
        view.upsert(trial(1, TrialState::Complete, Some(250.0), 3e-3));
        view.upsert(trial(2, TrialState::Complete, Some(324.77), 5e-3));
        view.upsert(trial(3, TrialState::Failed, None, 9e-3));
        StudySummary::new(&config, &view)
    }

    #[test]
    fn report_contains_the_key_facts() {
        let html = super::render_html(&demo_summary());
        assert!(html.contains("demo-study"), "study name");
        assert!(html.contains("<title>atune report — demo-study</title>"));
        assert!(html.contains("324.77"), "best value");
        assert!(html.contains("Trial #2"), "best trial number");
        assert!(html.contains("maximize"), "direction");
        assert!(html.contains("Trials (4)"), "trial count");
        assert!(html.contains("<svg"), "an inline SVG chart");
        assert!(
            !html.contains("Snapshot consistency: BestEffort"),
            "the established atomic summary has no exceptional warning"
        );
    }

    #[test]
    fn report_uses_the_constrained_incumbent_for_best_and_history() {
        let summary = summary::constrained_fixture();
        assert_eq!(
            summary.history.last().copied(),
            Some((3, 10.0)),
            "the hydrated constrained history ends at the feasible trial"
        );
        let html = super::render_html(&summary);
        assert!(
            html.contains("<strong>Trial #1</strong> · objective = <code>10</code>"),
            "the feasible trial, not an attractive infeasible/undeclared one, is best"
        );
    }

    #[test]
    fn report_renders_pending_finalization_state_without_processing_it() {
        let config = StudyConfig::new("pending");
        let view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        let mut summary = StudySummary::new(&config, &view);
        let key = OutboxKey::new(TrialId::new(1), WorkerId::new(7), 3);
        let pending = OutboxRecord {
            key,
            terminal: TerminalOutcome::Complete(vec![1.0]),
            phase: OutboxPhase::Effects,
            intent: FinalizationIntent::default(),
            completed_effects: vec![OutboxEffectKey::new(key, 11)],
        };
        summary.pending_finalizations.push(pending.clone());
        let mut done = pending;
        done.phase = OutboxPhase::Done;
        summary.pending_finalizations.push(done);

        let html = super::render_html(&summary);
        assert!(html.contains("Pending finalizations (1)"));
        assert!(html.contains(">Effects</code>"));
        assert!(html.contains(">11</code>"));
    }

    #[test]
    fn report_labels_best_effort_observation_and_pending_effects() {
        let config = StudyConfig::new("best-effort");
        let view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        let mut summary = StudySummary::new(&config, &view);
        summary.consistency = SnapshotConsistency::BestEffort;
        let key = OutboxKey::new(TrialId::new(1), WorkerId::new(7), 3);
        summary.pending_finalizations.push(OutboxRecord {
            key,
            terminal: TerminalOutcome::Complete(vec![1.0]),
            phase: OutboxPhase::Effects,
            intent: FinalizationIntent::default(),
            completed_effects: vec![OutboxEffectKey::new(key, 11)],
        });

        let html = super::render_html(&summary);
        assert!(
            html.contains("Snapshot consistency: BestEffort"),
            "the report must not present a best-effort read as atomic"
        );
        assert!(html.contains("Pending finalizations (1)"));
        assert!(html.contains(">Effects</code>"));
        assert!(html.contains(">11</code>"));
    }

    #[test]
    fn report_is_valid_self_contained_html() {
        let html = super::render_html(&demo_summary());
        assert!(html.starts_with("<!DOCTYPE html>"), "html doctype");
        assert!(html.trim_end().ends_with("</html>"), "closes html");
        // Self-contained: no external assets of any kind.
        for needle in [
            "http://", "https://", "<script", "src=", "<link", "cdn", "@import", "url(",
        ] {
            assert!(
                !html.contains(needle),
                "report must be self-contained, found `{needle}`"
            );
        }
    }

    #[test]
    fn report_is_deterministic() {
        let a = super::render_html(&demo_summary());
        let b = super::render_html(&demo_summary());
        assert_eq!(a, b, "the same study must produce byte-identical HTML");
    }

    #[test]
    fn report_shows_parameter_importance() {
        // A multi-parameter study pins the actual rendered table, not just a
        // substring: `lr` drives the objective and `units` is noise, so the
        // deterministic PED-ANOVA ranks `lr` first. The header columns are
        // `parameter` then `importance`, one `<tr>` per parameter in
        // descending-importance order, each value in the documented `{:.4}`
        // format. Pinning name-then-value per row means swapping the two `<td>`
        // columns, reversing the rows, or widening the format all fail here.
        let html = super::render_html(&two_param_summary());
        assert!(html.contains("PED-ANOVA"), "importance caption");
        assert!(
            html.contains("<thead><tr><th>parameter</th><th>importance</th></tr></thead>"),
            "the columns are `parameter` then `importance`, in that order"
        );

        let rows = importance_rows(&html);
        let [row_zero, row_one] = rows.as_slice() else {
            panic!(
                "one row per parameter, and no more (expected length 2, got {})",
                rows.len()
            );
        };
        // The first column holds the parameter *name*, the second its *value*:
        // if the two `<td>`s were swapped, the name cell would be numeric and
        // the value cell would be `lr`/`units`, failing both checks below.
        assert_eq!(row_zero.0, "lr", "the dominant parameter is named first");
        assert_eq!(row_one.0, "units", "the noise parameter is named second");
        assert_eq!(
            row_zero.1, "0.9941",
            "lr's importance, rounded to four decimals"
        );
        assert_eq!(
            row_one.1, "0.0059",
            "units' importance, rounded to four decimals"
        );

        // Each value cell is a finite number in exactly the `{:.4}` format the
        // section documents, and the rows are in strictly descending order.
        let mut previous = f64::INFINITY;
        for (name, cell) in &rows {
            let value: f64 = cell.parse().expect("importance cell is numeric");
            assert_eq!(
                format!("{value:.4}"),
                *cell,
                "`{name}` importance is rendered with four decimals"
            );
            assert!(
                value < previous,
                "`{name}` breaks the descending-importance order"
            );
            previous = value;
        }
    }

    #[test]
    fn a_non_finite_objective_does_not_count_toward_the_importance_floor() {
        // Three `Complete` trials clear a state-only guard, but one carries a
        // non-finite (`+inf`) objective, which `param_importances` drops before
        // its own `n_trials <= 2` early-out. Only two usable trials remain, so
        // the report must show the floor note — never a misleading uniform
        // `1/n` importance table.
        let config = StudyConfig::new("mixed-finite")
            .with_seed(1)
            .with_directions([Direction::Maximize])
            .unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Maximize], None);
        view.upsert(trial(0, TrialState::Complete, Some(100.0), 1e-3));
        view.upsert(trial(1, TrialState::Complete, Some(f64::INFINITY), 3e-3));
        view.upsert(trial(2, TrialState::Complete, Some(250.0), 5e-3));
        let html = super::render_html(&StudySummary::new(&config, &view));
        assert!(
            html.contains("At least three completed trials are required for importance."),
            "a non-finite-objective trial must not count toward the floor"
        );
        assert!(
            !html.contains("PED-ANOVA importance, normalized"),
            "no misleading uniform importance table is rendered"
        );
    }

    #[test]
    fn importance_needs_three_completed_trials() {
        // Two completed trials is below the floor: a note, not a table of zeros.
        let config = StudyConfig::new("thin")
            .with_seed(1)
            .with_directions([Direction::Minimize])
            .unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        view.upsert(trial(0, TrialState::Complete, Some(1.0), 1e-3));
        view.upsert(trial(1, TrialState::Complete, Some(2.0), 3e-3));
        let html = super::render_html(&StudySummary::new(&config, &view));
        assert!(
            html.contains("At least three completed trials are required for importance."),
            "a study with two completed trials shows the importance floor note"
        );
    }

    #[test]
    fn a_non_finite_objective_never_reaches_the_svg() {
        // A diverged trial can be `Complete` with `±inf` (a child that printed
        // "inf" on a 0-exit run). The chart pipeline must drop it, not emit
        // `cy="NaN"` / `inf` coordinates that break the SVG.
        let config = StudyConfig::new("diverged")
            .with_seed(1)
            .with_directions([Direction::Maximize])
            .unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Maximize], None);
        view.upsert(trial(0, TrialState::Complete, Some(100.0), 1e-3));
        view.upsert(trial(1, TrialState::Complete, Some(f64::INFINITY), 3e-3));
        view.upsert(trial(
            2,
            TrialState::Complete,
            Some(f64::NEG_INFINITY),
            5e-3,
        ));
        view.upsert(trial(3, TrialState::Complete, Some(250.0), 9e-3));
        let html = super::render_html(&StudySummary::new(&config, &view));
        // The two finite trials still plot; no coordinate is non-finite.
        assert!(html.contains("<svg"), "finite trials still produce a chart");
        for bad in [
            "\"NaN\"", "\"inf\"", "\"-inf\"", "NaN,", ",NaN", "inf,", ",inf",
        ] {
            assert!(
                !html.contains(bad),
                "a non-finite objective leaked into the SVG as `{bad}`"
            );
        }
    }

    #[test]
    fn a_span_that_overflows_never_reaches_the_svg_as_a_coordinate() {
        // `Distribution::try_new_with_float(-f64::MAX, f64::MAX)` is a legal space, so a
        // completed trial may sit at each end of it. `hi - lo` then overflows,
        // `value - lo` overflows with it, and the direct quotient is `inf/inf`
        // — a `NaN` the input filters in `chart_svg` cannot see, because they
        // check the operands and this is manufactured from two finite ones.
        let config = StudyConfig::new("wide")
            .with_seed(1)
            .with_directions([Direction::Maximize])
            .unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Maximize], None);
        let wide = |number: u64, value: f64, lr: f64| {
            let mut t =
                FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
            t.state = TrialState::Complete;
            t.values = Some(vec![value]);
            t.params.insert("lr", ParamValue::F64(lr));
            t.distributions.insert(
                "lr".to_owned(),
                Distribution::try_new_with_float(-f64::MAX, f64::MAX).unwrap(),
            );
            t
        };
        // Both axes are stressed at once: the objective series spans the whole
        // `f64` range, and so does the parameter the scatter plots against.
        view.upsert(wide(0, -f64::MAX, -f64::MAX));
        view.upsert(wide(1, 0.0, 0.0));
        view.upsert(wide(2, f64::MAX, f64::MAX));

        let html = super::render_html(&StudySummary::new(&config, &view));
        assert!(html.contains("<svg"), "the charts still render");
        for bad in ["\"NaN\"", "NaN,", ",NaN", "=\"NaN", "\"inf\"", "\"-inf\""] {
            assert!(
                !html.contains(bad),
                "an overflowing span leaked into the SVG as `{bad}`"
            );
        }

        // Finite is not enough on its own: rejecting the `NaN` at the end and
        // centring everything would also pass the check above, and would draw
        // every trial of that study on one point. The scaled path has to keep
        // both endpoints reachable — pinned on the shared helper in `summary`.
        let (lo, hi) = (-f64::MAX, f64::MAX);
        assert_eq!(
            (summary::norm(lo, lo, hi), summary::norm(hi, lo, hi)),
            (0.0, 1.0),
            "both endpoints stay reachable"
        );
    }

    #[test]
    fn report_escapes_user_text() {
        let config = StudyConfig::new("<script>alert(1)</script>")
            .with_directions([Direction::Minimize])
            .unwrap();
        let view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        let summary = StudySummary::new(&config, &view);
        let html = super::render_html(&summary);
        assert!(
            !html.contains("<script>alert(1)</script>"),
            "must be escaped"
        );
        assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
    }

    /// A completed study with only NaN objectives has completed trials, so the
    /// report gives the same reason as `best`, `run` and `top`.
    #[test]
    fn a_nan_only_study_is_not_reported_as_empty() {
        let config = StudyConfig::new("nan")
            .with_directions([Direction::Minimize])
            .unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        let mut trial = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), STUDY, 0);
        trial.state = TrialState::Complete;
        trial.values = Some(vec![f64::NAN]);
        view.upsert(trial);

        let html = super::render_html(&StudySummary::new(&config, &view));

        assert!(!html.contains("No completed trials yet"), "{html}");
        assert_eq!(
            html.matches("No best trial: no completed trial has a non-NaN objective value.")
                .count(),
            2,
            "the best-trial and history sections both say why"
        );
    }

    #[test]
    fn empty_and_multi_objective_render_without_charts() {
        // Empty single-objective study.
        let config = StudyConfig::new("empty")
            .with_directions([Direction::Minimize])
            .unwrap();
        let view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        let html = super::render_html(&StudySummary::new(&config, &view));
        assert!(html.contains("No completed trials yet"));
        assert!(html.contains("Trials (0)"));

        // Multi-objective study: no single-best curve, no per-parameter scatter.
        let config = StudyConfig::new("multi")
            .with_directions([Direction::Minimize, Direction::Maximize])
            .unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize, Direction::Maximize], None);
        let mut t = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), STUDY, 0);
        t.state = TrialState::Complete;
        t.values = Some(vec![0.1, 9.0]);
        view.upsert(t);
        let html = super::render_html(&StudySummary::new(&config, &view));
        assert!(html.contains("no single best trial") || html.contains("no single best"));
        assert!(
            html.contains("multi-objective")
                || html.contains("multiple objectives")
                || html.contains("2 objectives")
        );
        // Importance is single-objective only: the section shows its guard note,
        // not a table and not an objective-0 ranking.
        assert!(
            html.contains("Available for single-objective studies only."),
            "a multi-objective study shows the single-objective-only importance note"
        );
        assert!(
            !html.contains("PED-ANOVA importance, normalized"),
            "a multi-objective study renders no importance table"
        );
    }

    #[test]
    fn report_lists_the_canonical_constrained_pareto_front_in_trial_order() {
        let config = StudyConfig::new("multi-constrained")
            .with_directions([Direction::Minimize, Direction::Minimize])
            .unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize, Direction::Minimize], None);
        let cases = [
            (0, vec![0.0, 0.0], vec![5.0]),
            (1, vec![9.0, 1.0], vec![1.0]),
            (2, vec![1.0, 9.0], vec![1.0]),
            (3, vec![2.0, 2.0], vec![2.0]),
            (4, vec![0.0, 0.0], Vec::new()),
        ];
        for (number, values, constraints) in cases {
            let mut trial = trial(number, TrialState::Complete, Some(0.0), 0.5);
            trial.values = Some(values);
            trial.constraints = constraints;
            view.upsert(trial);
        }

        let html = super::render_html(&StudySummary::new(&config, &view));
        let section = html
            .split_once("<h2>Pareto front (2)")
            .and_then(|(_, rest)| rest.split_once("<h2>Optimization history</h2>"))
            .map(|(section, _)| section)
            .expect("Pareto section body");
        assert!(
            section.contains("least-violating"),
            "front note:\n{section}"
        );
        assert!(section.contains(">1</code>") && section.contains(">2</code>"));
        assert!(
            section.find(">1</code>") < section.find(">2</code>"),
            "front rows stay in trial-number order:\n{section}"
        );
    }

    #[test]
    fn importance_notes_when_no_parameters_are_shared() {
        // Three completed, finite-objective trials that share no parameter: the
        // intersection search space is empty, so `param_importances` returns an
        // empty ranking and the report shows the "no shared parameters" note
        // rather than an empty table.
        let config = StudyConfig::new("disjoint")
            .with_seed(1)
            .with_directions([Direction::Minimize])
            .unwrap();
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        for (number, name, value) in [(0u64, "a", 1.0), (1, "b", 2.0), (2, "c", 3.0)] {
            let mut t =
                FrozenTrial::new(TrialId::new(number + 1), TrialNumber::new(number), STUDY, 0);
            t.state = TrialState::Complete;
            t.values = Some(vec![value]);
            t.params.insert(name, ParamValue::F64(0.5));
            t.distributions.insert(
                name.to_owned(),
                Distribution::try_new_with_float(0.0, 1.0).unwrap(),
            );
            view.upsert(t);
        }
        let html = super::render_html(&StudySummary::new(&config, &view));
        assert!(
            html.contains("No parameters are shared across the completed trials"),
            "disjoint parameter sets show the empty-intersection note"
        );
        assert!(
            !html.contains("PED-ANOVA importance, normalized"),
            "no importance table is rendered when nothing is shared"
        );
    }

    /// The findings section: a pressed bound renders as a table row with
    /// the paste-ready suggestion, a healthy study renders the all-clear note,
    /// and a small study renders the too-few-trials note — the same three
    /// states `atune doctor` itself reports.
    #[test]
    fn the_findings_section_reports_a_pressed_bound_with_its_try_line() {
        let config = StudyConfig::new("pressed").with_seed(7);
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        for number in 0..16_u64 {
            // The four best (lowest-objective) trials crowd `lr`'s upper
            // bound in log space; the rest sit mid-range.
            let lr = if number < 4 { 9e-2 } else { 1e-3 };
            #[expect(
                clippy::cast_precision_loss,
                reason = "sixteen small trial numbers convert exactly"
            )]
            view.upsert(trial(number, TrialState::Complete, Some(number as f64), lr));
        }
        let html = super::render_html(&StudySummary::new(&config, &view));

        let section = html
            .split_once("<h2>Findings</h2>")
            .expect("findings section")
            .1
            .split_once("</table>")
            .expect("findings table")
            .0;
        assert!(
            section.contains("upper bound") && section.contains("crowded"),
            "no boundary finding rendered:\n{section}"
        );
        assert!(
            section.contains("try <code>lr=loguniform("),
            "no paste-ready suggestion rendered:\n{section}"
        );
    }

    #[test]
    fn the_findings_section_notes_clean_and_insufficient_studies() {
        let config = StudyConfig::new("clean").with_seed(7);

        // Sixteen trials, best ones interior and spread: the all-clear note.
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        let spread = [1e-4, 5e-4, 5e-3, 2e-2];
        for number in 0..16_u64 {
            #[expect(
                clippy::cast_precision_loss,
                reason = "sixteen small trial numbers convert exactly"
            )]
            let objective = number as f64;
            let lr = spread
                .get(usize::try_from(number).unwrap())
                .copied()
                .unwrap_or(1e-3);
            view.upsert(trial(number, TrialState::Complete, Some(objective), lr));
        }
        let html = super::render_html(&StudySummary::new(&config, &view));
        // Sixteen trials leave `Inert` (32) and the sampler rules unrun, so
        // the note is qualified and names them rather than claiming all-clear.
        assert!(
            html.contains("Available checks found no budget issues in 16 completed trials."),
            "expected the qualified all-clear note:\n{html}"
        );
        assert!(
            !html.contains("No budget issues found"),
            "no unqualified all-clear"
        );
        assert!(
            html.contains("<li><code>Inert</code>: needs at least 32 completed trials"),
            "the skipped rule is named"
        );

        // Three trials: the too-few note.
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        for number in 0..3_u64 {
            view.upsert(trial(number, TrialState::Complete, Some(1.0), 1e-3));
        }
        let html = super::render_html(&StudySummary::new(&config, &view));
        assert!(
            html.contains("At least 8 completed trials are needed; this study has 3."),
            "expected the too-few-trials note"
        );
    }

    #[test]
    fn the_findings_section_uses_the_persisted_growth_policy() {
        use atune::space::{Open, SpacePolicy};

        let config = StudyConfig::new("policy-aware").with_seed(7);
        let mut view = StudyView::new(STUDY, vec![Direction::Minimize], None);
        for number in 0..16_u64 {
            let lr = if number < 4 { 99.5 } else { 50.0 };
            #[expect(
                clippy::cast_precision_loss,
                reason = "sixteen small trial numbers convert exactly"
            )]
            view.upsert(trial(number, TrialState::Complete, Some(number as f64), lr));
        }
        let mut summary = StudySummary::new(&config, &view);
        summary.policy = SpacePolicy::new()
            .insert(
                "lr",
                Open::new_with_linear(0.0..=100.0).up().limit(..=150.0),
            )
            .unwrap();

        let html = super::render_html(&summary);
        assert!(
            html.contains("lr&#39;s upper bound stopped growing: LimitReached"),
            "persisted policy must make GrowthStopped visible:\n{html}"
        );
        assert!(
            !html.contains("widen lr's upper bound"),
            "a braked side must not also emit policy-free boundary advice:\n{html}"
        );
    }
}
