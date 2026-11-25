//! Validated, stable view selection for visual evidence and browser links.

use crate::data::StudyData;
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::env;
use std::fmt::{Display, Formatter};
use std::str::FromStr;
use std::{error, fmt};

/// Which chart is on screen, in the order used by the sidebar and harness.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum ViewKind {
    /// Optimization history and running trials.
    #[default]
    History,
    /// Per-seed replicate bands.
    Bands,
    /// Parallel coordinates.
    Parallel,
    /// PED-ANOVA parameter importance.
    Importance,
    /// The non-dominated front of a two-objective study.
    Pareto,
    /// Population-based-training fork lineage.
    Lineage,
    /// One parameter against the objective.
    Slice,
    /// Recorded search-bound changes over trial number.
    Growth,
    /// Sampler-independent diagnosis findings.
    Findings,
}

impl ViewKind {
    /// Every view, in sidebar and evidence order.
    pub(crate) const ALL: [Self; 9] = [
        Self::History,
        Self::Bands,
        Self::Parallel,
        Self::Importance,
        Self::Pareto,
        Self::Lineage,
        Self::Slice,
        Self::Growth,
        Self::Findings,
    ];

    /// Human-facing sidebar label.
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::History => "Optimization history",
            Self::Bands => "Per-seed bands",
            Self::Parallel => "Parallel coordinates",
            Self::Importance => "Parameter importance",
            Self::Pareto => "Pareto front",
            Self::Lineage => "PBT lineage",
            Self::Slice => "Slice plot",
            Self::Growth => "Bounds over time",
            Self::Findings => "Doctor findings",
        }
    }

    /// Stable lower-case route slug. This is an evidence/browser contract.
    pub(crate) const fn slug(self) -> &'static str {
        match self {
            Self::History => "history",
            Self::Bands => "bands",
            Self::Parallel => "parallel",
            Self::Importance => "importance",
            Self::Pareto => "pareto",
            Self::Lineage => "lineage",
            Self::Slice => "slice",
            Self::Growth => "growth",
            Self::Findings => "findings",
        }
    }

    /// Parses one stable lower-case route slug.
    pub(crate) fn from_slug(slug: &str) -> Option<Self> {
        match slug {
            "history" => Some(Self::History),
            "bands" => Some(Self::Bands),
            "parallel" => Some(Self::Parallel),
            "importance" => Some(Self::Importance),
            "pareto" => Some(Self::Pareto),
            "lineage" => Some(Self::Lineage),
            "slice" => Some(Self::Slice),
            "growth" => Some(Self::Growth),
            "findings" => Some(Self::Findings),
            _ => None,
        }
    }
}

/// A fully validated visual selection.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Selection {
    /// Active bundled/loaded study index.
    pub(crate) study: usize,
    /// Active view.
    pub(crate) view: ViewKind,
    /// Active trial for [`ViewKind::Bands`].
    pub(crate) band_trial: u64,
    /// Active parameter for [`ViewKind::Slice`] and [`ViewKind::Growth`].
    pub(crate) parameter: String,
}

/// Invalid visual route input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SelectionError(String);

impl Display for SelectionError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl error::Error for SelectionError {}

impl Selection {
    /// Builds a selection from query-style key/value lists.
    ///
    /// Recognized keys are `view`, `study`, `trial`, and `param`. Unknown keys
    /// are ignored so ordinary browser query extensions do not alter the app.
    /// Missing keys keep the normal defaults. Recognized values are strict.
    /// View, study, trial, and argument combinations are validated against the
    /// supplied study data, while a requested slice/growth parameter is
    /// retained even when it has no observation. The view then renders an
    /// explicit no-data state instead of silently selecting a different
    /// parameter.
    pub(crate) fn from_map(
        map: &BTreeMap<String, Vec<String>>,
        studies: &[StudyData],
    ) -> Result<Option<Self>, SelectionError> {
        if !has_route_input(map) {
            return Ok(None);
        }
        let view = selected_view(map)?;
        let study = selected_study(map, studies)?;
        let trial = parse_unsigned(one(map, "trial")?, "trial")?;
        let parameter = one(map, "param")?.map(str::to_owned);
        let fanned = studies[study].fanned_trials();
        let parameters = studies[study].parameter_names();
        let band_trial = selected_band_trial(view, trial, study, &fanned)?;
        let parameter = selected_parameter(view, parameter, &parameters)?;

        Ok(Some(Self {
            study,
            view,
            band_trial,
            parameter,
        }))
    }

    /// Reads the native-only visual selection environment.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn from_native_env(studies: &[StudyData]) -> Result<Option<Self>, SelectionError> {
        let mut map = BTreeMap::new();
        for (environment, key) in [
            ("ATUNE_GUI_VIEW", "view"),
            ("ATUNE_GUI_STUDY", "study"),
            ("ATUNE_GUI_TRIAL", "trial"),
            ("ATUNE_GUI_PARAM", "param"),
        ] {
            if let Ok(value) = env::var(environment) {
                map.insert(key.to_owned(), vec![value]);
            }
        }
        Self::from_map(&map, studies)
    }
}

fn has_route_input(map: &BTreeMap<String, Vec<String>>) -> bool {
    ["view", "study", "trial", "param"]
        .into_iter()
        .any(|key| map.contains_key(key))
}

fn selected_view(map: &BTreeMap<String, Vec<String>>) -> Result<ViewKind, SelectionError> {
    match one(map, "view")? {
        Some(slug) => ViewKind::from_slug(slug)
            .ok_or_else(|| SelectionError(format!("unknown view slug `{slug}`"))),
        None => Ok(ViewKind::History),
    }
}

fn selected_study(
    map: &BTreeMap<String, Vec<String>>,
    studies: &[StudyData],
) -> Result<usize, SelectionError> {
    let study = parse_unsigned(one(map, "study")?, "study")?.unwrap_or(0);
    if study >= studies.len() {
        return Err(SelectionError(format!(
            "study index {study} is out of range ({} bundled/loaded studies)",
            studies.len()
        )));
    }
    Ok(study)
}

fn selected_band_trial(
    view: ViewKind,
    trial: Option<u64>,
    study: usize,
    fanned: &[u64],
) -> Result<u64, SelectionError> {
    match (view, trial) {
        (ViewKind::Bands, Some(number)) if fanned.contains(&number) => Ok(number),
        (ViewKind::Bands, Some(number)) => Err(SelectionError(format!(
            "trial {number} has no replicate fan in study {study}"
        ))),
        (ViewKind::Bands, None) => fanned
            .first()
            .copied()
            .ok_or_else(|| SelectionError(format!("study {study} has no replicate-fan trial"))),
        (_, Some(_)) => Err(SelectionError(
            "`trial` is only valid for the bands view".to_owned(),
        )),
        (_, None) => Ok(0),
    }
}

fn selected_parameter(
    view: ViewKind,
    parameter: Option<String>,
    parameters: &[String],
) -> Result<String, SelectionError> {
    match (view, parameter) {
        (ViewKind::Slice | ViewKind::Growth, Some(name)) => Ok(name),
        (ViewKind::Slice | ViewKind::Growth, None) => {
            Ok(parameters.first().cloned().unwrap_or_default())
        }
        (_, Some(_)) => Err(SelectionError(
            "`param` is only valid for the slice or growth view".to_owned(),
        )),
        (_, None) => Ok(String::new()),
    }
}

fn one<'a>(
    map: &'a BTreeMap<String, Vec<String>>,
    key: &str,
) -> Result<Option<&'a str>, SelectionError> {
    match map.get(key) {
        None => Ok(None),
        Some(values) if values.len() == 1 => Ok(Some(values[0].as_str())),
        Some(values) => Err(SelectionError(format!(
            "query key `{key}` must occur exactly once (got {})",
            values.len()
        ))),
    }
}

/// Parses an optional query parameter as an unsigned integer `T`.
fn parse_unsigned<T: FromStr>(value: Option<&str>, key: &str) -> Result<Option<T>, SelectionError> {
    value
        .map(|value| {
            value
                .parse::<T>()
                .map_err(|_| SelectionError(format!("`{key}` must be a non-negative integer")))
        })
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::{Selection, ViewKind};
    use crate::data::StudyData;
    use crate::demo;
    use atune_core::id::{StudyId, TrialId, TrialNumber};
    use atune_core::space::{Distribution, ParamSpec, ParamValue, SpacePolicy, SpaceSchema};
    use atune_core::storage::SnapshotConsistency;
    use atune_core::study::{Direction, StudyView};
    use atune_core::trial::{FrozenTrial, TrialState};
    use std::collections::BTreeMap;

    fn ongoing_fixture() -> Vec<StudyData> {
        let study = StudyId::new(7);
        let schema = SpaceSchema::try_new([ParamSpec::try_new(
            "declared",
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        )
        .unwrap()])
        .unwrap();
        let mut view = StudyView::new(study, vec![Direction::Minimize], Some(schema));

        let mut running = FrozenTrial::new(TrialId::new(1), TrialNumber::new(0), study, 0);
        running.state = TrialState::Running;
        running.params.insert("running", ParamValue::F64(0.5));
        view.upsert(running);

        let mut failed = FrozenTrial::new(TrialId::new(2), TrialNumber::new(1), study, 0);
        failed.state = TrialState::Failed;
        failed.params.insert("failed", ParamValue::F64(0.4));
        view.upsert(failed);

        let mut pruned = FrozenTrial::new(TrialId::new(3), TrialNumber::new(2), study, 0);
        pruned.state = TrialState::Pruned;
        pruned.params.insert("pruned", ParamValue::F64(0.3));
        pruned.distributions.insert(
            "pruned_policy".to_owned(),
            Distribution::try_new_with_float(0.0, 1.0).unwrap(),
        );
        view.upsert(pruned);

        let mut paused = FrozenTrial::new(TrialId::new(4), TrialNumber::new(3), study, 0);
        paused.state = TrialState::Paused;
        paused
            .params
            .insert("conditional.branch", ParamValue::F64(0.2));
        view.upsert(paused);

        vec![StudyData {
            name: "ongoing".to_owned(),
            source: "fixture".to_owned(),
            consistency: SnapshotConsistency::Atomic,
            pending_finalizations: Vec::new(),
            view,
            policies: SpacePolicy::new(),
            importances: Vec::new(),
            findings: Vec::new(),
        }]
    }

    #[test]
    fn every_view_has_a_stable_round_trip_slug() {
        for kind in ViewKind::ALL {
            assert_eq!(ViewKind::from_slug(kind.slug()), Some(kind));
        }
    }

    #[test]
    fn unknown_view_slug_is_rejected() {
        let map = BTreeMap::from([(String::from("view"), vec![String::from("unknown")])]);
        let error = Selection::from_map(&map, &[]).expect_err("unknown slug must fail");
        assert!(error.to_string().contains("unknown view slug"));
    }

    #[test]
    fn route_defaults_are_unchanged_without_visual_input() {
        let map = BTreeMap::new();
        assert_eq!(Selection::from_map(&map, &demo::demo_studies()), Ok(None));
        assert_eq!(Selection::default().view, ViewKind::History);
    }

    #[test]
    fn route_validates_study_specific_trial_and_parameter() {
        let studies = demo::demo_studies();
        let bands = BTreeMap::from([
            (String::from("view"), vec![String::from("bands")]),
            (String::from("study"), vec![String::from("0")]),
            (String::from("trial"), vec![String::from("0")]),
        ]);
        let selection = Selection::from_map(&bands, &studies)
            .expect("valid bands route")
            .expect("route present");
        assert_eq!(selection.view, ViewKind::Bands);
        assert_eq!(selection.band_trial, 0);

        let growth = BTreeMap::from([
            (String::from("view"), vec![String::from("growth")]),
            (String::from("study"), vec![String::from("2")]),
            (String::from("param"), vec![String::from("x")]),
        ]);
        let selection = Selection::from_map(&growth, &studies)
            .expect("valid growth route")
            .expect("route present");
        assert_eq!(selection.view, ViewKind::Growth);
        assert_eq!(selection.parameter, "x");

        let invalid = BTreeMap::from([
            (String::from("view"), vec![String::from("bands")]),
            (String::from("study"), vec![String::from("0")]),
            (String::from("trial"), vec![String::from("1")]),
        ]);
        Selection::from_map(&invalid, &studies).expect_err("invalid selection must fail");
    }

    #[test]
    fn route_retains_requested_unavailable_parameter_for_no_data() {
        let studies = demo::demo_studies();
        for view in [ViewKind::Slice, ViewKind::Growth] {
            let map = BTreeMap::from([
                (String::from("view"), vec![view.slug().to_owned()]),
                (String::from("param"), vec![String::from("missing")]),
            ]);
            let selection = Selection::from_map(&map, &studies)
                .expect("an unavailable observation is a valid empty selection")
                .expect("route present");
            assert_eq!(selection.view, view);
            assert_eq!(selection.parameter, "missing");
        }
    }

    #[test]
    fn route_keeps_empty_parameter_for_empty_slice_or_growth_study() {
        let study = StudyId::new(9);
        let studies = vec![StudyData {
            name: "empty".to_owned(),
            source: "fixture".to_owned(),
            consistency: SnapshotConsistency::Atomic,
            pending_finalizations: Vec::new(),
            view: StudyView::new(study, vec![Direction::Minimize], None),
            policies: SpacePolicy::new(),
            importances: Vec::new(),
            findings: Vec::new(),
        }];

        for view in [ViewKind::Slice, ViewKind::Growth] {
            let map = BTreeMap::from([(String::from("view"), vec![view.slug().to_owned()])]);
            let selection = Selection::from_map(&map, &studies)
                .expect("an empty study still has a valid view selection")
                .expect("route present");
            assert_eq!(selection.view, view);
            assert_eq!(selection.parameter, "");
        }
    }

    #[test]
    fn route_still_rejects_invalid_view_study_and_irrelevant_arguments() {
        let studies = demo::demo_studies();

        let unknown_view = BTreeMap::from([(String::from("view"), vec![String::from("nope")])]);
        Selection::from_map(&unknown_view, &studies).expect_err("unknown view must fail");

        let unknown_study = BTreeMap::from([
            (String::from("view"), vec![String::from("history")]),
            (String::from("study"), vec![String::from("99")]),
        ]);
        Selection::from_map(&unknown_study, &studies).expect_err("unknown study must fail");

        let irrelevant_param = BTreeMap::from([
            (String::from("view"), vec![String::from("history")]),
            (String::from("param"), vec![String::from("missing")]),
        ]);
        Selection::from_map(&irrelevant_param, &studies)
            .expect_err("irrelevant parameter must fail");
    }

    #[test]
    fn route_rejects_study_index_equal_to_study_count() {
        let map = BTreeMap::from([(String::from("study"), vec![String::from("0")])]);
        let error = Selection::from_map(&map, &[]).expect_err("empty study list has no index 0");
        assert_eq!(
            error.to_string(),
            "study index 0 is out of range (0 bundled/loaded studies)"
        );
    }

    #[test]
    fn route_without_trial_keeps_default_band_trial() {
        let map = BTreeMap::from([(String::from("view"), vec![String::from("history")])]);
        let selection = Selection::from_map(&map, &demo::demo_studies())
            .expect("valid history route")
            .expect("route present");
        assert_eq!(selection.band_trial, 0);
    }

    #[test]
    fn route_accepts_parameters_from_running_failed_and_pruned_trials() {
        let studies = ongoing_fixture();
        for parameter in [
            "declared",
            "running",
            "failed",
            "pruned",
            "pruned_policy",
            "conditional.branch",
        ] {
            let map = BTreeMap::from([
                (String::from("view"), vec![String::from("slice")]),
                (String::from("param"), vec![String::from(parameter)]),
            ]);
            let selection = Selection::from_map(&map, &studies)
                .expect("parameter from every trial state should validate")
                .expect("route present");
            assert_eq!(selection.parameter, parameter);
        }
    }
}
