//! Parameter values and categorical labels.

use crate::error::{Error, Result};
use core::cmp::Ordering;
use serde::{Deserialize, Serialize};

/// One parameter's value, **typed**.
///
/// This is the explicit fix for Optuna's `f64` union, in which a boolean and
/// the integer `1` are the same stored value and `True == 1` collapses
/// categorical choices ([the four kinds of
/// parameter](https://andrejorsula.github.io/atune/latest/concepts/search-spaces/)). Here a
/// [`ParamValue::Bool`] never compares equal to a [`ParamValue::I64`], and
/// round-tripping through storage cannot change a parameter's type.
///
/// [`ParamValue::Cat`] holds an **index** into the owning distribution's
/// [`CatChoices`], not a label: labels live once, in the schema, so renaming a
/// choice does not rewrite history and comparisons stay cheap.
///
/// # Ordering
///
/// `PartialEq` is derived, so `F64(f64::NAN) != F64(f64::NAN)` exactly as for
/// `f64`. `Eq` and `Ord` are deliberately **not** implemented: they would have
/// to lie about NaN. Use [`ParamValue::total_cmp`] where a total order is
/// required (sorting, deduplication, grid enumeration); it orders by variant
/// first and uses [`f64::total_cmp`] within `F64`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ParamValue {
    /// A floating-point value.
    F64(f64),
    /// An integer value.
    I64(i64),
    /// A categorical choice, as an index into the distribution's
    /// [`CatChoices`].
    Cat(u32),
    /// A boolean value.
    Bool(bool),
}

impl ParamValue {
    /// The value's kind, without its payload.
    #[must_use]
    pub const fn kind(&self) -> ValueKind {
        match self {
            Self::F64(_) => ValueKind::F64,
            Self::I64(_) => ValueKind::I64,
            Self::Cat(_) => ValueKind::Cat,
            Self::Bool(_) => ValueKind::Bool,
        }
    }

    /// The payload if this is an [`F64`](ParamValue::F64), else `None`.
    ///
    /// Deliberately *not* a lossy accessor: an `I64` value does not answer
    /// `as_f64`, because silent numeric erasure is what this type exists to
    /// prevent. Use the transform layer
    /// ([`Distribution::to_unit`](crate::space::Distribution::to_unit)) when a
    /// sampler wants numbers.
    #[must_use]
    pub const fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F64(v) => Some(*v),
            _ => None,
        }
    }

    /// The payload if this is an [`I64`](ParamValue::I64), else `None`.
    #[must_use]
    pub const fn as_i64(&self) -> Option<i64> {
        match self {
            Self::I64(v) => Some(*v),
            _ => None,
        }
    }

    /// The choice index if this is a [`Cat`](ParamValue::Cat), else `None`.
    #[must_use]
    pub const fn as_cat(&self) -> Option<u32> {
        match self {
            Self::Cat(v) => Some(*v),
            _ => None,
        }
    }

    /// The payload if this is a [`Bool`](ParamValue::Bool), else `None`.
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    /// `true` if this is a float payload that is NaN or infinite.
    ///
    /// Non-finite parameter values are never produced by `atune`; the check
    /// exists so that values arriving from storage or user code can be
    /// rejected at the boundary.
    #[must_use]
    pub const fn is_finite(&self) -> bool {
        match self {
            Self::F64(v) => v.is_finite(),
            _ => true,
        }
    }

    /// A total order over all values, NaN included.
    ///
    /// Values of different kinds are ordered by kind
    /// (`F64 < I64 < Cat < Bool`); within `F64` the IEEE total order
    /// ([`f64::total_cmp`]) is used, so `-0.0 < 0.0` and NaN sorts to an end
    /// rather than making comparisons non-transitive.
    ///
    /// ```
    /// use atune_core::space::ParamValue;
    ///
    /// let mut v = vec![
    ///     ParamValue::Bool(false),
    ///     ParamValue::F64(1.0),
    ///     ParamValue::F64(f64::NAN),
    ///     ParamValue::I64(-3),
    /// ];
    /// v.sort_by(ParamValue::total_cmp);
    /// assert_eq!(v[0], ParamValue::F64(1.0));
    /// assert_eq!(v[2], ParamValue::I64(-3));
    /// assert_eq!(v[3], ParamValue::Bool(false));
    /// ```
    #[must_use]
    pub fn total_cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::F64(a), Self::F64(b)) => a.total_cmp(b),
            (Self::I64(a), Self::I64(b)) => a.cmp(b),
            (Self::Cat(a), Self::Cat(b)) => a.cmp(b),
            (Self::Bool(a), Self::Bool(b)) => a.cmp(b),
            _ => self.kind().cmp(&other.kind()),
        }
    }
}

impl From<f64> for ParamValue {
    fn from(v: f64) -> Self {
        Self::F64(v)
    }
}

impl From<i64> for ParamValue {
    fn from(v: i64) -> Self {
        Self::I64(v)
    }
}

impl From<bool> for ParamValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

impl core::fmt::Display for ParamValue {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::F64(v) => write!(f, "{v}"),
            Self::I64(v) => write!(f, "{v}"),
            Self::Cat(v) => write!(f, "#{v}"),
            Self::Bool(v) => write!(f, "{v}"),
        }
    }
}

/// The kind of a [`ParamValue`], without its payload.
///
/// The declaration order defines the cross-kind order used by
/// [`ParamValue::total_cmp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ValueKind {
    /// [`ParamValue::F64`].
    F64,
    /// [`ParamValue::I64`].
    I64,
    /// [`ParamValue::Cat`].
    Cat,
    /// [`ParamValue::Bool`].
    Bool,
}

/// The labels of a categorical parameter, in a fixed order.
///
/// [`ParamValue::Cat`] stores an index into this list, so the list is part of
/// a study's durable schema: choice **sets may not change** across the trials
/// of a study (see
/// [`Distribution::is_compatible_with`](crate::space::Distribution::is_compatible_with)),
/// because an index that meant `"adam"` yesterday must not mean `"sgd"` today.
///
/// Construction is fallible and rejects an empty list, duplicate labels, and
/// lists longer than `u32::MAX`.
///
/// ```
/// use atune_core::space::CatChoices;
///
/// let choices = CatChoices::new(["adam", "sgd"]).unwrap();
/// assert_eq!(choices.len(), 2);
/// assert_eq!(choices.label(1), Some("sgd"));
/// assert_eq!(choices.index_of("adam"), Some(0));
///
/// assert!(CatChoices::new(["a", "a"]).is_err());
/// assert!(CatChoices::new(Vec::<String>::new()).is_err());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "Vec<String>", into = "Vec<String>")]
pub struct CatChoices(Vec<String>);

impl CatChoices {
    /// Builds a choice set from labels.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the list is empty, contains duplicates, or
    /// holds more than `u32::MAX` entries.
    pub fn new<I, S>(labels: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::try_from(labels.into_iter().map(Into::into).collect::<Vec<String>>())
    }

    /// The number of choices; never zero.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Always `false` — a choice set cannot be empty by construction.
    ///
    /// Present because `len` without `is_empty` is a lint, and because callers
    /// writing generic code should not have to know the invariant.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// The label at `index`, or `None` if the index is out of range.
    #[must_use]
    pub fn label(&self, index: u32) -> Option<&str> {
        self.0.get(index as usize).map(String::as_str)
    }

    /// The index of `label`, or `None` if it is not a choice.
    #[must_use]
    pub fn index_of(&self, label: &str) -> Option<u32> {
        let position = self.0.iter().position(|candidate| candidate == label)?;
        // Cannot fail: the constructor rejects lists longer than `u32::MAX`.
        u32::try_from(position).ok()
    }

    /// The labels, in order.
    #[must_use]
    pub fn as_slice(&self) -> &[String] {
        &self.0
    }

    /// Iterates over the labels, in order.
    pub fn iter(&self) -> core::slice::Iter<'_, String> {
        self.0.iter()
    }

    /// The number of choices as a `u32`.
    ///
    /// Cannot overflow: the constructor caps the length at `u32::MAX`.
    #[must_use]
    pub fn count(&self) -> u32 {
        u32::try_from(self.0.len()).unwrap_or(u32::MAX)
    }
}

impl TryFrom<Vec<String>> for CatChoices {
    type Error = Error;

    fn try_from(labels: Vec<String>) -> Result<Self> {
        if labels.is_empty() {
            return Err(Error::InvalidSpace(
                "a categorical distribution needs at least one choice".into(),
            ));
        }
        if u32::try_from(labels.len()).is_err() {
            return Err(Error::InvalidSpace(format!(
                "a categorical distribution supports at most {} choices, got {}",
                u32::MAX,
                labels.len()
            )));
        }
        let mut seen = std::collections::BTreeSet::new();
        for label in &labels {
            if !seen.insert(label.as_str()) {
                return Err(Error::InvalidSpace(format!(
                    "duplicate categorical choice `{label}`"
                )));
            }
        }
        Ok(Self(labels))
    }
}

impl From<CatChoices> for Vec<String> {
    fn from(choices: CatChoices) -> Self {
        choices.0
    }
}

impl<'a> IntoIterator for &'a CatChoices {
    type Item = &'a String;
    type IntoIter = core::slice::Iter<'a, String>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::{CatChoices, ParamValue};
    use crate::error::Error;

    /// The headline fix: a boolean is not an integer is not a category.
    #[test]
    fn types_do_not_collapse() {
        assert_ne!(ParamValue::Bool(true), ParamValue::I64(1));
        assert_ne!(ParamValue::Bool(true), ParamValue::Cat(1));
        assert_ne!(ParamValue::I64(1), ParamValue::F64(1.0));
        assert_ne!(ParamValue::Cat(1), ParamValue::I64(1));
    }

    #[test]
    fn nan_follows_ieee_for_eq_and_total_order_for_sorting() {
        assert_ne!(ParamValue::F64(f64::NAN), ParamValue::F64(f64::NAN));
        assert_eq!(
            ParamValue::F64(f64::NAN).total_cmp(&ParamValue::F64(f64::NAN)),
            core::cmp::Ordering::Equal
        );
        assert!(!ParamValue::F64(f64::NAN).is_finite());
        assert!(ParamValue::I64(3).is_finite());
    }

    #[test]
    fn total_order_is_stable_across_kinds() {
        let mut values = vec![
            ParamValue::Bool(true),
            ParamValue::Cat(0),
            ParamValue::I64(9),
            ParamValue::F64(-1.0),
        ];
        values.sort_by(ParamValue::total_cmp);
        assert_eq!(
            values,
            vec![
                ParamValue::F64(-1.0),
                ParamValue::I64(9),
                ParamValue::Cat(0),
                ParamValue::Bool(true),
            ]
        );
    }

    #[test]
    fn accessors_do_not_coerce() {
        assert_eq!(ParamValue::F64(1.5).as_f64(), Some(1.5));
        assert_eq!(ParamValue::I64(1).as_f64(), None);
        assert_eq!(ParamValue::Bool(true).as_cat(), None);
    }

    #[test]
    fn param_value_serde_round_trip_keeps_the_type() {
        for value in [
            ParamValue::F64(0.25),
            ParamValue::I64(-7),
            ParamValue::Cat(3),
            ParamValue::Bool(true),
        ] {
            let json = serde_json::to_string(&value).unwrap();
            let back: ParamValue = serde_json::from_str(&json).unwrap();
            assert_eq!(back, value);
        }
    }

    #[test]
    fn choices_reject_empty_and_duplicate_sets() {
        assert!(matches!(
            CatChoices::new(Vec::<String>::new()),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            CatChoices::new(["adam", "sgd", "adam"]),
            Err(Error::InvalidSpace(_))
        ));
        assert!(CatChoices::new(["adam", "sgd"]).is_ok());
    }

    #[test]
    fn choices_index_both_ways() {
        let choices = CatChoices::new(["a", "b", "c"]).unwrap();
        assert_eq!(choices.count(), 3);
        assert_eq!(choices.label(2), Some("c"));
        assert_eq!(choices.label(3), None);
        assert_eq!(choices.index_of("b"), Some(1));
        assert_eq!(choices.index_of("z"), None);
        assert!(!choices.is_empty());
    }

    /// Deserialization must go through the same validation as construction —
    /// otherwise a hand-edited journal could reintroduce duplicate labels.
    #[test]
    fn choices_serde_validates() {
        let choices = CatChoices::new(["a", "b"]).unwrap();
        let json = serde_json::to_string(&choices).unwrap();
        assert_eq!(json, r#"["a","b"]"#);
        assert_eq!(serde_json::from_str::<CatChoices>(&json).unwrap(), choices);
        assert!(serde_json::from_str::<CatChoices>(r#"["a","a"]"#).is_err());
        assert!(serde_json::from_str::<CatChoices>("[]").is_err());
    }
}
