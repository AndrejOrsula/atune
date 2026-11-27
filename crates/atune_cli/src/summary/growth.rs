use atune::space::{Distribution, GrowthDecision, GrowthReason, GrowthReplay, Side, SpacePolicy};
#[cfg(test)]
use atune::study::Study;
use atune::study::{StudyConfig, StudySnapshot, StudyView};
use atune::trial::FrozenTrial;

use crate::common::CliResult;

/// Replays the growth rule and renders one line per decision — `atune top`'s
/// movement record. The replay is the same
/// [`GrowthReplay`] the ask path runs, so the viewer can never disagree with
/// the study about what moved. The policy map is already part of the hydrated
/// snapshot: exact backends enumerate every persisted slot, while a
/// `BestEffort` fallback can replay only names known from the configured space
/// or trial records.
#[cfg(test)]
pub(in crate::summary) fn growth_lines(
    study: &Study,
    view: &StudyView,
    names: &[String],
) -> CliResult<Vec<String>> {
    let mut policy = SpacePolicy::new();
    for name in names {
        if let Some(open) = study.policy_for(name)? {
            policy = policy.insert(name.clone(), open)?;
        }
    }
    if policy.is_empty() {
        return Ok(Vec::new());
    }
    let mut replay = GrowthReplay::new(&policy, study.config().directions());
    replay.advance(view);
    Ok(render_growth_lines(&replay))
}

/// The observer equivalent of [`growth_lines`]. Policy reads are immutable;
/// the observer still never assembles a sampler/scheduler or runs recovery.
pub(in crate::summary) fn growth_lines_snapshot(
    snapshot: &StudySnapshot,
    view: &StudyView,
    names: &[String],
) -> CliResult<Vec<String>> {
    let mut policy = SpacePolicy::new();
    for name in names {
        if let Some(open) = snapshot.policy_for(name) {
            policy = policy.insert(name.clone(), open.clone())?;
        }
    }
    if policy.is_empty() {
        return Ok(Vec::new());
    }
    let mut replay = GrowthReplay::new(&policy, view.directions());
    replay.advance(view);
    Ok(render_growth_lines(&replay))
}

fn render_growth_lines(replay: &GrowthReplay) -> Vec<String> {
    replay
        .decisions()
        .iter()
        .map(render_growth_decision)
        .collect()
}

fn render_growth_decision(decision: &GrowthDecision) -> String {
    let side = growth_side(decision.side);
    let verdict = growth_verdict(decision.reason, &decision.live);
    format!(
        "`{}` {side} bound {verdict} (completed trials: {})",
        decision.name, decision.completed,
    )
}

fn growth_side(side: Side) -> &'static str {
    match side {
        Side::Low => "lower",
        Side::High => "upper",
    }
}

fn growth_verdict(reason: GrowthReason, live: &Distribution) -> String {
    match reason {
        GrowthReason::Crowding => format!("grew to {live}"),
        GrowthReason::VetoRolledBack => format!("rolled back to {live}"),
        GrowthReason::VetoFrozen => "froze after failures in the added region".to_owned(),
        GrowthReason::LimitReached => format!("stopped at the limit ({live})"),
        GrowthReason::CapReached => "stopped (expansion cap)".to_owned(),
        GrowthReason::SignBarrier => "stopped at zero".to_owned(),
        GrowthReason::NotRepresentable => "stopped: next range is not representable".to_owned(),
        _ => "stopped (unknown growth reason)".to_owned(),
    }
}

/// The parameter names to show, in a stable order: the declared space's
/// declaration order when there is one, else the sorted union of every trial's
/// parameter names (so a define-by-run study still lists them deterministically).
pub(in crate::summary) fn param_order(config: &StudyConfig, trials: &[FrozenTrial]) -> Vec<String> {
    if let Some(space) = config.space() {
        return space.names().map(ToOwned::to_owned).collect();
    }
    let mut names: Vec<String> = trials
        .iter()
        .flat_map(|trial| trial.params.iter().map(|(name, _)| name.clone()))
        .collect();
    names.sort();
    names.dedup();
    names
}

/// The observer's parameter names: configured declaration order first, then
/// persisted policy-only names in [`SpacePolicy::iter`] order. Exact snapshot
/// backends enumerate those policy slots; a `BestEffort` fallback can only
/// include names it already knows from the configured space or trial records.
pub(in crate::summary) fn param_order_with_policy(
    config: &StudyConfig,
    trials: &[FrozenTrial],
    policy: &SpacePolicy,
) -> Vec<String> {
    let mut names = param_order(config, trials);
    for (name, _) in policy.iter() {
        if !names.iter().any(|known| known == name) {
            names.push(name.to_owned());
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::growth_verdict;
    use atune::space::{Distribution, GrowthReason};

    #[test]
    fn growth_verdict_reports_each_constructible_stop_or_veto() {
        let live = Distribution::Float {
            low: 0.0,
            high: 1.0,
            log: false,
            step: None,
        };

        assert_eq!(
            growth_verdict(GrowthReason::VetoRolledBack, &live),
            "rolled back to uniform(0, 1)"
        );
        assert_eq!(
            growth_verdict(GrowthReason::VetoFrozen, &live),
            "froze after failures in the added region"
        );
        assert_eq!(
            growth_verdict(GrowthReason::CapReached, &live),
            "stopped (expansion cap)"
        );
        assert_eq!(
            growth_verdict(GrowthReason::SignBarrier, &live),
            "stopped at zero"
        );
        assert_eq!(
            growth_verdict(GrowthReason::NotRepresentable, &live),
            "stopped: next range is not representable"
        );
    }
}
