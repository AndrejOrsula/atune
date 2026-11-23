//! Constraint parsing for the Optuna journal importer: the positional vector,
//! Optuna 5's named `constraints:<key>` overrides merged in shared key order,
//! and the study-wide width and key-set checks run before publication.

use std::collections::BTreeMap;

use atune_core::error::{Error, Result};
use serde_json::Value;

use super::importer;
use super::importer::IMPORT_MODEL_ENTRIES_RESOURCE;
use super::model::{PendingStudy, PendingTrial};
use crate::constraint_order;

type ParsedConstraintAttrs = (Option<Vec<f64>>, BTreeMap<String, f64>);

/// Validates the study-wide constraint schema before destination creation.
///
/// An empty vector is represented by `None` and remains undeclared. The first
/// non-empty vector in each source study establishes that study's width; a
/// later non-empty vector with another width aborts with a study-wide typed
/// incompatibility. Widths come from every non-deleted
/// source row, including rows whose other fields returned
/// `Error::Incompatible`. Keeping this pass after per-trial staging lets any
/// malformed field win over a cross-trial incompatibility.
pub(super) fn validate_constraint_widths(
    studies: &[PendingStudy],
    constraint_widths: &[(usize, usize)],
) -> Result<()> {
    let mut widths = vec![None; studies.len()];
    for &(study, width) in constraint_widths {
        let expected = widths.get_mut(study).ok_or_else(|| {
            importer::malformed(format!(
                "trial references unknown study {study} while validating constraints"
            ))
        })?;
        match expected {
            Some(expected) if *expected != width => {
                return Err(importer::incompatible(
                    format!("study {study} constraints"),
                    format!("ragged constraint widths: expected {expected}, got {width}"),
                ));
            }
            None => *expected = Some(width),
            Some(_) => {}
        }
    }
    Ok(())
}

/// Reads the effective constraint width from a source row that was not staged.
///
/// `stage_trial` has already parsed this metadata before returning an
/// incompatibility, so this second pass only retains the width and does not
/// change report accounting. Repeating the last-write-wins walk keeps duplicate
/// source attrs consistent with `trial_metadata`.
pub(super) fn source_constraint_width(
    trial: &PendingTrial,
    max_model_entries: usize,
) -> Result<Option<usize>> {
    Ok(effective_constraints(trial, max_model_entries)?.map(|(_, values)| values.len()))
}

pub(super) fn validate_constraint_keys(
    studies: &[PendingStudy],
    trials: &[PendingTrial],
    limit: usize,
) -> Result<()> {
    let mut expected = vec![None; studies.len()];
    for trial in trials {
        if studies.get(trial.study).is_some_and(|study| !study.deleted)
            && let Some((keys, _)) = effective_constraints(trial, limit)?
        {
            let schema = &mut expected[trial.study];
            match schema {
                Some(previous) if *previous != keys => {
                    return Err(importer::incompatible(
                        format!("study {} constraints", trial.study),
                        format!(
                            "inconsistent constraint key set: expected {previous:?}, got {keys:?}"
                        ),
                    ));
                }
                None => *schema = Some(keys),
                Some(_) => {}
            }
        }
    }
    Ok(())
}

/// Merge the effective list with last-written named entries, like Optuna 5.
pub(super) fn effective_constraints(
    trial: &PendingTrial,
    limit: usize,
) -> Result<Option<(Vec<String>, Vec<f64>)>> {
    let (list, named) = constraint_attrs(trial, limit)?;
    let mut merged: BTreeMap<String, f64> = list
        .unwrap_or_default()
        .into_iter()
        .enumerate()
        .map(|(index, value)| (index.to_string(), value))
        .collect();
    merged.extend(named);
    ordered_constraints(merged, limit)
}

fn constraint_attrs(trial: &PendingTrial, limit: usize) -> Result<ParsedConstraintAttrs> {
    let mut list = None;
    let mut named = BTreeMap::new();
    let attrs = if trial.system_attrs.is_empty() {
        &trial.user_attrs
    } else {
        &trial.system_attrs
    };
    for (key, value) in attrs {
        if is_list_constraint_attr(trial.system_attrs.is_empty(), key) {
            list = parse_constraints(value, limit)?;
        } else if let Some(key) = named_constraint_key(trial.system_attrs.is_empty(), key) {
            let number = parse_named_constraint(value)?;
            named.insert(key.to_owned(), number);
        }
    }
    Ok((list, named))
}

fn is_list_constraint_attr(user_attrs: bool, key: &str) -> bool {
    if user_attrs {
        key == "atune:constraints"
    } else {
        key == "constraints"
    }
}

fn named_constraint_key(user_attrs: bool, key: &str) -> Option<&str> {
    if user_attrs {
        None
    } else {
        key.strip_prefix("constraints:")
    }
}

fn parse_named_constraint(value: &Value) -> Result<f64> {
    importer::tolerant_f64(value)
        .filter(|number| number.is_finite())
        .ok_or_else(|| importer::malformed("named constraint is not a finite number"))
}

fn ordered_constraints(
    merged: BTreeMap<String, f64>,
    limit: usize,
) -> Result<Option<(Vec<String>, Vec<f64>)>> {
    if merged.is_empty() {
        return Ok(None);
    }
    if merged.len() > limit {
        return Err(importer::resource_limit(
            IMPORT_MODEL_ENTRIES_RESOURCE,
            limit,
        ));
    }
    let mut entries: Vec<_> = merged.into_iter().collect();
    entries.sort_by(|(a, _), (b, _)| constraint_order::compare_keys(a, b));
    Ok(Some(entries.into_iter().unzip()))
}

/// Parses the finite constraint vector emitted by atune's exporters.
///
/// An empty vector means that no constraint was declared and therefore does
/// not create a typed state blob. Non-finite values are rejected: atune's
/// objective API never emits them, and accepting one here would make a
/// malformed source look feasible after a lossy conversion.
pub(super) fn parse_constraints(
    value: &Value,
    max_model_entries: usize,
) -> Result<Option<Vec<f64>>> {
    let values = value
        .as_array()
        .ok_or_else(|| importer::malformed("constraints is not an array"))?;
    if values.len() > max_model_entries {
        return Err(importer::resource_limit(
            IMPORT_MODEL_ENTRIES_RESOURCE,
            max_model_entries,
        ));
    }
    let mut constraints = Vec::with_capacity(values.len());
    for value in values {
        let constraint = importer::tolerant_f64(value)
            .ok_or_else(|| importer::malformed("constraints contains a non-number"))?;
        if !constraint.is_finite() {
            return Err(importer::malformed(
                "constraints contains a non-finite value",
            ));
        }
        constraints.push(constraint);
    }
    if constraints.is_empty() {
        return Ok(None);
    }
    if u32::try_from(constraints.len()).is_err() {
        return Err(Error::OutOfRange {
            param: "constraints".to_owned(),
            detail: "constraint vector has more than u32::MAX dimensions".to_owned(),
        });
    }
    Ok(Some(constraints))
}
