use super::Aggregate;
use crate::direction::Direction;
use crate::error::{Error, Result};
use crate::id::{StudyId, TrialId};
use crate::storage::trial_state::TrialStateSpec;
use crate::storage::{Scope, json_float};
use crate::trial::Intermediate;
use serde::{Deserialize, Serialize};

/// The `kind` tag of the per-trial replicate-fan state blob.
///
/// The fan is persisted as a typed [`StateBlob`](crate::storage::StateBlob) on
/// an independently keyed [`Scope::Named`] slot.
/// Historical v1 data in [`Scope::Trial`] remains
/// readable, but new fan and retry writes cannot collide.
pub const FAN_BLOB_KIND: &str = "atune.fan";

/// The schema version of the [`FAN_BLOB_KIND`] payload ([`ReplicateFan`]).
pub const FAN_BLOB_VERSION: u32 = 1;

pub(crate) const FAN_STATE: TrialStateSpec = TrialStateSpec::new(
    FAN_BLOB_KIND,
    FAN_BLOB_VERSION,
    /* legacy_shared_scope */ true,
);

/// The independently keyed state scope for a trial's replicate fan.
///
/// Readers retain compatibility with the historical
/// [`Scope::Trial`] slot,
/// but all new fan writes use this key so retry lineage cannot overwrite the
/// fan (or vice versa).
#[must_use]
pub fn fan_scope(study: StudyId, trial: TrialId) -> Scope {
    FAN_STATE.scope(study, trial)
}

/// One replicate's result within a fan.
///
/// A replicate is the evaluation of one configuration under one seed. It carries
/// which replicate it is, the seed it ran under, its objective value(s) (one per
/// study direction) and, optionally, whatever intermediate values it reported.
///
/// Non-finite values survive serialization: they are encoded as the JSON strings
/// `"NaN"`, `"Infinity"` and `"-Infinity"`, exactly as the journal encodes
/// non-finite objective values, so a fan is never silently corrupted by a
/// diverging run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ReplicateResult {
    /// Which replicate this is, `0`-based.
    pub replicate: u32,
    /// The seed this replicate was evaluated under.
    pub seed: u64,
    /// The objective value(s), one per study direction.
    #[serde(with = "json_float::f64_vec")]
    pub values: Vec<f64>,
    /// Intermediate reports, in report order. Empty unless
    /// the objective reported anything.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        with = "json_float::steps"
    )]
    pub intermediates: Vec<Intermediate>,
    /// The constraint values **this replicate** recorded
    /// ([`TrialCtx::record_constraints`](crate::objective::TrialCtx::record_constraints)),
    /// empty unless it recorded any.
    ///
    /// Kept per replicate for the same reason [`values`](ReplicateResult::values)
    /// is: aggregation must not lose the per-seed evidence. The trial-level
    /// vector the sampler and the Pareto front rank by is their componentwise
    /// worst ([`worst_constraints`](crate::pareto::worst_constraints)) — a
    /// configuration is feasible only if it is feasible on **every** seed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constraints: Vec<f64>,
}

impl ReplicateResult {
    /// A replicate result with no intermediate reports and no constraints.
    #[must_use]
    pub const fn new(replicate: u32, seed: u64, values: Vec<f64>) -> Self {
        Self {
            replicate,
            seed,
            values,
            intermediates: Vec::new(),
            constraints: Vec::new(),
        }
    }

    /// The value of the objective dimension `index`, if the replicate has one.
    #[must_use]
    pub fn value(&self, index: usize) -> Option<f64> {
        self.values.get(index).copied()
    }
}

/// The whole replicate fan of one trial: its tune replicates and, once the
/// re-evaluation stage has run, its test replicates.
///
/// This is the payload of the per-trial state blob
/// ([`crate::seed_protocol::FAN_BLOB_KIND`]). The trial-level objective the sampler ranks is the
/// [`Aggregate`] over [`tune`](ReplicateFan::tune); the disjoint
/// [`test`](ReplicateFan::test) replicates exist only to expose the tune-vs-test
/// gap and re-rank the study best on held-out seeds.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ReplicateFan {
    /// The tune-seed replicates: what the sampler's objective aggregates over.
    #[serde(default)]
    pub tune: Vec<ReplicateResult>,
    /// The test-seed replicates, empty until the final re-evaluation stage runs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub test: Vec<ReplicateResult>,
}

impl ReplicateFan {
    /// A fan with the given tune and test replicates.
    #[must_use]
    pub const fn new(tune: Vec<ReplicateResult>, test: Vec<ReplicateResult>) -> Self {
        Self { tune, test }
    }

    /// A fan with the given tune replicates and no test replicates.
    #[must_use]
    pub const fn new_with_tune(tune: Vec<ReplicateResult>) -> Self {
        Self {
            tune,
            test: Vec::new(),
        }
    }

    /// Checks the shape guaranteed by the live tune-fan producer.
    ///
    /// A same-version blob still needs semantic validation after decoding.
    /// Tune rows are the sampler-visible evidence, so when present they must
    /// be non-empty, numbered contiguously, match the study's objective arity,
    /// contain aligned finite intermediate reports, and agree on constraint
    /// shape. A fan-free study may acquire a test-only fan during re-evaluation;
    /// that producer-valid shape has no tune rows and is checked structurally.
    /// Held-out rows intentionally keep wrong-arity and non-finite objective
    /// values as diagnostic evidence; only their replicate numbering is
    /// structural here.
    pub(crate) fn validate_for_study(&self, objective_arity: usize) -> Result<()> {
        if objective_arity == 0 {
            return Err(Error::Conflict(
                "a fan cannot attach to a study with no objectives".into(),
            ));
        }
        let Some(first) = self.tune.first() else {
            validate_replicate_numbers("test", &self.test)?;
            if self.test.is_empty() {
                return Err(Error::Conflict(
                    "a replicate fan must contain tune or test rows".into(),
                ));
            }
            return Ok(());
        };
        validate_replicate_numbers("tune", &self.tune)?;
        validate_replicate_numbers("test", &self.test)?;
        for row in &self.tune {
            validate_tune_row(row, objective_arity)?;
        }
        validate_tune_alignment(first, &self.tune)
    }

    /// The per-replicate values of objective dimension `index`, across the tune
    /// replicates.
    #[must_use]
    pub fn tune_column(&self, index: usize) -> Vec<f64> {
        column(&self.tune, index)
    }

    /// The per-replicate values of objective dimension `index`, across the test
    /// replicates.
    #[must_use]
    pub fn test_column(&self, index: usize) -> Vec<f64> {
        column(&self.test, index)
    }

    /// The aggregate of the tune replicates for a single-objective study.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if there are no tune replicates.
    pub fn tune_aggregate(&self, aggregate: Aggregate) -> Result<f64> {
        aggregate.apply(&self.tune_column(0))
    }

    /// The aggregate of the test replicates for a single-objective study.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if there are no test replicates.
    pub fn test_aggregate(&self, aggregate: Aggregate) -> Result<f64> {
        aggregate.apply(&self.test_column(0))
    }
}

fn validate_replicate_numbers(kind: &str, rows: &[ReplicateResult]) -> Result<()> {
    for (index, row) in rows.iter().enumerate() {
        let expected = u32::try_from(index).unwrap_or(u32::MAX);
        if row.replicate != expected {
            return Err(Error::Conflict(format!(
                "fan {kind} rows must be numbered contiguously: expected {expected}, got {}",
                row.replicate
            )));
        }
    }
    Ok(())
}

/// Checks one tune row: its objective arity, and that every intermediate
/// report has that arity and only finite values.
fn validate_tune_row(row: &ReplicateResult, objective_arity: usize) -> Result<()> {
    if row.values.len() != objective_arity {
        return Err(Error::Conflict(format!(
            "fan tune replicate {} has {} objective values; expected {objective_arity}",
            row.replicate,
            row.values.len()
        )));
    }
    if row
        .intermediates
        .iter()
        .any(|Intermediate { values, .. }| !is_finite_row(values, objective_arity))
    {
        return Err(Error::Conflict(format!(
            "fan tune replicate {} has an invalid intermediate shape",
            row.replicate
        )));
    }
    Ok(())
}

/// Checks that the tune rows report the same resource steps as `first`, the
/// first of them, and use the same, finite constraint dimensions.
fn validate_tune_alignment(first: &ReplicateResult, tune: &[ReplicateResult]) -> Result<()> {
    let expected_steps = sorted_steps(first);
    if tune.iter().any(|row| sorted_steps(row) != expected_steps) {
        return Err(Error::Conflict(
            "fan tune replicates must report the same resource steps".into(),
        ));
    }
    let constraint_arity = first.constraints.len();
    if tune
        .iter()
        .any(|row| row.constraints.len() != constraint_arity)
    {
        return Err(Error::Conflict(
            "fan tune replicates must use the same constraint dimensions".into(),
        ));
    }
    if tune
        .iter()
        .flat_map(|row| row.constraints.iter())
        .any(|value| !value.is_finite())
    {
        return Err(Error::Conflict(
            "fan tune constraints must be finite".into(),
        ));
    }
    Ok(())
}

/// Whether `values` holds exactly `arity` values, all of them finite.
pub(crate) fn is_finite_row(values: &[f64], arity: usize) -> bool {
    values.len() == arity && values.iter().all(|value| value.is_finite())
}

fn sorted_steps(row: &ReplicateResult) -> Vec<u64> {
    let mut steps: Vec<u64> = row.intermediates.iter().map(|report| report.step).collect();
    steps.sort_unstable();
    steps
}

/// The `index`-th value of every replicate that has one.
fn column(replicates: &[ReplicateResult], index: usize) -> Vec<f64> {
    replicates
        .iter()
        .filter_map(|replicate| replicate.value(index))
        .collect()
}

/// Aggregates a fan of multi-objective replicate values, one aggregate per
/// objective dimension.
///
/// `rows[r]` is replicate `r`'s value vector (one entry per study direction);
/// the result is one aggregate per direction.
///
/// # Errors
///
/// [`Error::InvalidSpace`] if `rows` is empty, if the rows disagree on length,
/// or if a row is empty.
pub fn aggregate_columns(rows: &[Vec<f64>], aggregate: Aggregate) -> Result<Vec<f64>> {
    let Some(width) = rows.first().map(Vec::len) else {
        return Err(Error::InvalidSpace(
            "cannot aggregate an empty fan of replicates".into(),
        ));
    };
    if width == 0 {
        return Err(Error::InvalidSpace(
            "a replicate produced no objective values".into(),
        ));
    }
    let mut columns: Vec<Vec<f64>> = vec![Vec::with_capacity(rows.len()); width];
    for row in rows {
        if row.len() != width {
            return Err(Error::InvalidSpace(format!(
                "replicates disagree on the number of objectives (expected {width})"
            )));
        }
        for (column, value) in columns.iter_mut().zip(row) {
            column.push(*value);
        }
    }
    columns
        .iter()
        .map(|column| aggregate.apply(column))
        .collect()
}

/// The signed tune-vs-test gap, positive when a configuration *looked better on
/// tune seeds than it held up on test seeds* — the ICML-2023 overfitting the
/// protocol guards against.
///
/// It is direction-aware so that "positive means overfit" holds for both
/// directions: for a [`Maximize`](Direction::Maximize) study a higher value is
/// better, so overfit is `tune - test`; for
/// [`Minimize`](Direction::Minimize) a lower value is better, so overfit is
/// `test - tune`.
#[must_use]
pub fn overfit_gap(direction: Direction, tune_value: f64, test_value: f64) -> f64 {
    match direction {
        Direction::Maximize => tune_value - test_value,
        Direction::Minimize => test_value - tune_value,
    }
}
