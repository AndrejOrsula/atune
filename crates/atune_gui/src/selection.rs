//! Validated, stable view selection for visual evidence and browser links.

use crate::data::StudyData;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Which chart is on screen, in the order used by the sidebar and harness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ViewKind {
    /// Optimization history and running trials.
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
    pub(crate) fn parse_slug(slug: &str) -> Option<Self> {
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
#[derive(Debug, Clone, PartialEq, Eq)]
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

impl Default for Selection {
    fn default() -> Self {
        Self {
            study: 0,
            view: ViewKind::History,
            band_trial: 0,
            parameter: String::new(),
        }
    }
}

/// Invalid visual route input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SelectionError(String);

impl fmt::Display for SelectionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for SelectionError {}

impl Selection {
    /// Builds a selection from query-style key/value lists.
    ///
    /// Recognized keys are `view`, `study`, `trial`, and `param`. Unknown keys
    /// are ignored so ordinary browser query extensions do not alter the app.
    /// Missing keys keep the normal defaults. Recognized values are strict and
    /// validated against the supplied study data.
    pub(crate) fn from_map(
        map: &BTreeMap<String, Vec<String>>,
        studies: &[StudyData],
    ) -> Result<Option<Self>, SelectionError> {
        let present = ["view", "study", "trial", "param"]
            .into_iter()
            .any(|key| map.contains_key(key));
        if !present {
            return Ok(None);
        }

        let view = match one(map, "view")? {
            Some(slug) => ViewKind::parse_slug(slug)
                .ok_or_else(|| SelectionError(format!("unknown view slug `{slug}`")))?,
            None => ViewKind::History,
        };
        let study = parse_usize(one(map, "study")?, "study")?.unwrap_or(0);
        if study >= studies.len() {
            return Err(SelectionError(format!(
                "study index {study} is out of range ({} bundled/loaded studies)",
                studies.len()
            )));
        }

        let trial = parse_u64(one(map, "trial")?, "trial")?;
        let parameter = one(map, "param")?.map(str::to_owned);
        let fanned = fanned_trials(&studies[study]);
        let parameters = parameter_names(&studies[study]);

        let band_trial = match (view, trial) {
            (ViewKind::Bands, Some(number)) => {
                if !fanned.contains(&number) {
                    return Err(SelectionError(format!(
                        "trial {number} has no replicate fan in study {study}"
                    )));
                }
                number
            }
            (ViewKind::Bands, None) => fanned.first().copied().ok_or_else(|| {
                SelectionError(format!("study {study} has no replicate-fan trial"))
            })?,
            (_, Some(_)) => {
                return Err(SelectionError(
                    "`trial` is only valid for the bands view".to_owned(),
                ));
            }
            (_, None) => 0,
        };

        let parameter = match (view, parameter) {
            (ViewKind::Slice | ViewKind::Growth, Some(name)) => {
                if !parameters.contains(&name) {
                    return Err(SelectionError(format!(
                        "parameter `{name}` is not present in study {study}"
                    )));
                }
                name
            }
            (ViewKind::Slice | ViewKind::Growth, None) => {
                parameters.first().cloned().ok_or_else(|| {
                    SelectionError(format!(
                        "study {study} has no parameter for the selected view"
                    ))
                })?
            }
            (_, Some(_)) => {
                return Err(SelectionError(
                    "`param` is only valid for the slice or growth view".to_owned(),
                ));
            }
            (_, None) => String::new(),
        };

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
            if let Ok(value) = std::env::var(environment) {
                map.insert(key.to_owned(), vec![value]);
            }
        }
        Self::from_map(&map, studies)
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

fn parse_usize(value: Option<&str>, key: &str) -> Result<Option<usize>, SelectionError> {
    value
        .map(|value| {
            value
                .parse()
                .map_err(|_| SelectionError(format!("`{key}` must be a non-negative integer")))
        })
        .transpose()
}

fn parse_u64(value: Option<&str>, key: &str) -> Result<Option<u64>, SelectionError> {
    value
        .map(|value| {
            value
                .parse()
                .map_err(|_| SelectionError(format!("`{key}` must be a non-negative integer")))
        })
        .transpose()
}

fn fanned_trials(data: &StudyData) -> Vec<u64> {
    data.view
        .all()
        .filter(|trial| !trial.replicates.is_empty())
        .map(|trial| trial.number.get())
        .collect()
}

fn parameter_names(data: &StudyData) -> Vec<String> {
    data.view
        .completed()
        .flat_map(|trial| trial.params.names().cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{Selection, ViewKind};
    use crate::demo;
    use std::collections::BTreeMap;

    #[test]
    fn every_view_has_a_stable_round_trip_slug() {
        for kind in ViewKind::ALL {
            assert_eq!(ViewKind::parse_slug(kind.slug()), Some(kind));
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
        assert!(Selection::from_map(&invalid, &studies).is_err());
    }
}
