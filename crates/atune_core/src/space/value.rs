//! Parameter values and categorical labels.

use crate::error::{Error, Result};
use core::cmp::Ordering;
use core::hash::{Hash, Hasher};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeSet;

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

/// One categorical choice's durable scalar payload.
///
/// Labels remain the stable schema identity, while this payload preserves the
/// scalar type a language binding must reconstruct. Floating-point values are
/// accepted by [`CatChoices::try_new_with_typed_choices`] only when finite.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum CatChoiceValue {
    /// A Python/Rust boolean.
    Bool(bool),
    /// A signed 64-bit integer.
    I64(i64),
    /// A finite 64-bit floating-point value.
    F64(f64),
    /// A string, including strings that look numeric or boolean.
    String(String),
}

impl CatChoiceValue {
    /// Whether this payload can be persisted without changing meaning.
    #[must_use]
    pub const fn is_finite(&self) -> bool {
        match self {
            Self::F64(value) => value.is_finite(),
            Self::Bool(_) | Self::I64(_) | Self::String(_) => true,
        }
    }
}

/// A machine-readable prefix for the one serde failure that means "this
/// categorical document was written by a newer schema".
///
/// `serde` erases custom error types at the JSON boundary, so the built-in
/// persistence and wire decoders classify this narrow marker before wrapping
/// all other serde failures as backend errors. Keep this crate-visible rather
/// than public: it is an implementation seam, not a format API.
pub(crate) const CATEGORICAL_SCHEMA_INCOMPATIBLE_MARKER: &str =
    "ATUNE_CATEGORICAL_SCHEMA_INCOMPATIBLE";

#[derive(Debug, Deserialize)]
struct CatChoiceValueRecord {
    #[serde(rename = "type")]
    kind: String,
    value: serde_json::Value,
}

impl<'de> Deserialize<'de> for CatChoiceValue {
    fn deserialize<D>(deserializer: D) -> core::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let record = CatChoiceValueRecord::deserialize(deserializer)?;
        let kind = record.kind.as_str();
        let value = record.value;
        match kind {
            "bool" => decode_choice_payload(value, kind)
                .map(Self::Bool)
                .map_err(serde::de::Error::custom),
            "i64" => decode_choice_payload(value, kind)
                .map(Self::I64)
                .map_err(serde::de::Error::custom),
            "f64" => decode_choice_payload(value, kind)
                .map(Self::F64)
                .map_err(serde::de::Error::custom),
            "string" => decode_choice_payload(value, kind)
                .map(Self::String)
                .map_err(serde::de::Error::custom),
            other => Err(serde::de::Error::custom(format!(
                "{CATEGORICAL_SCHEMA_INCOMPATIBLE_MARKER}: incompatible categorical choice value tag `{other}`"
            ))),
        }
    }
}

fn decode_choice_payload<T>(value: serde_json::Value, kind: &str) -> core::result::Result<T, String>
where
    T: DeserializeOwned,
{
    serde_json::from_value(value)
        .map_err(|err| format!("invalid categorical {kind} payload: {err}"))
}

impl PartialEq for CatChoiceValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Bool(left), Self::Bool(right)) => left == right,
            (Self::I64(left), Self::I64(right)) => left == right,
            (Self::F64(left), Self::F64(right)) => left.to_bits() == right.to_bits(),
            (Self::String(left), Self::String(right)) => left == right,
            _ => false,
        }
    }
}

impl Eq for CatChoiceValue {}

impl Hash for CatChoiceValue {
    fn hash<H: Hasher>(&self, state: &mut H) {
        core::mem::discriminant(self).hash(state);
        match self {
            Self::Bool(value) => value.hash(state),
            Self::I64(value) => value.hash(state),
            Self::F64(value) => value.to_bits().hash(state),
            Self::String(value) => value.hash(state),
        }
    }
}

/// Current tagged categorical schema version.
const CAT_CHOICES_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CatChoiceRecord {
    label: String,
    value: CatChoiceValue,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VersionedCatChoices {
    version: u32,
    choices: Vec<CatChoiceRecord>,
}

/// The labels and typed scalar payloads of a categorical parameter, in a fixed
/// order.
///
/// [`ParamValue::Cat`] stores an index into this list, so the list is part of
/// a study's durable schema: choice **sets may not change** across the trials
/// of a study (see
/// [`Distribution::is_compatible_with`](crate::space::Distribution::is_compatible_with)),
/// because an index that meant `"adam"` yesterday must not mean `"sgd"` today.
///
/// Construction is fallible and rejects an empty list, duplicate labels,
/// non-finite float payloads, and lists longer than `u32::MAX`.
///
/// ```
/// use atune_core::space::CatChoices;
///
/// let choices = CatChoices::try_new(["adam", "sgd"]).unwrap();
/// assert_eq!(choices.len(), 2);
/// assert_eq!(choices.label(1), Some("sgd"));
/// assert_eq!(choices.index_of("adam"), Some(0));
///
/// CatChoices::try_new(["a", "a"]).unwrap_err();
/// CatChoices::try_new(Vec::<String>::new()).unwrap_err();
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CatChoices {
    labels: Vec<String>,
    values: Vec<CatChoiceValue>,
}

impl CatChoices {
    /// Builds a choice set from labels.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the list is empty, contains duplicates, or
    /// holds more than `u32::MAX` entries.
    pub fn try_new<I, S>(labels: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::try_new_with_typed_choices(labels.into_iter().map(|label| {
            let label: String = label.into();
            let value = CatChoiceValue::String(label.clone());
            (label, value)
        }))
    }

    /// Builds a choice set from stable labels and exact scalar payloads.
    ///
    /// This is the path language bindings use. [`CatChoices::try_new`] remains the
    /// ordinary all-string path.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the list is empty, contains duplicate labels,
    /// contains a non-finite float, or holds more than `u32::MAX` entries.
    pub fn try_new_with_typed_choices<I, S>(choices: I) -> Result<Self>
    where
        I: IntoIterator<Item = (S, CatChoiceValue)>,
        S: Into<String>,
    {
        let choices = choices
            .into_iter()
            .map(|(label, value)| (label.into(), value))
            .collect::<Vec<_>>();
        validate_choice_count(choices.len())?;

        let mut seen = BTreeSet::new();
        let mut labels = Vec::with_capacity(choices.len());
        let mut values = Vec::with_capacity(choices.len());
        for (label, value) in choices {
            if !seen.insert(label.clone()) {
                return Err(Error::InvalidSpace(format!(
                    "duplicate categorical choice `{label}`"
                )));
            }
            if !value.is_finite() {
                return Err(Error::InvalidSpace(format!(
                    "categorical choice `{label}` has a non-finite float payload"
                )));
            }
            labels.push(label);
            values.push(value);
        }
        Ok(Self { labels, values })
    }

    /// The number of choices; never zero.
    #[must_use]
    pub fn len(&self) -> usize {
        self.labels.len()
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
        self.labels.get(index as usize).map(String::as_str)
    }

    /// The exact scalar payload at `index`, or `None` if out of range.
    #[must_use]
    pub fn value(&self, index: u32) -> Option<&CatChoiceValue> {
        self.values.get(index as usize)
    }

    /// The index of `label`, or `None` if it is not a choice.
    #[must_use]
    pub fn index_of(&self, label: &str) -> Option<u32> {
        let position = self
            .labels
            .iter()
            .position(|candidate| candidate == label)?;
        // Cannot fail: the constructor rejects lists longer than `u32::MAX`.
        u32::try_from(position).ok()
    }

    /// The index whose stable label and typed payload both match.
    ///
    /// Language bindings use this for enqueue/readback paths so an integer `1`
    /// cannot be reinterpreted as the string choice `"1"` merely because their
    /// labels coincide.
    #[must_use]
    pub fn index_of_typed(&self, label: &str, value: &CatChoiceValue) -> Option<u32> {
        let position = self.labels.iter().zip(&self.values).position(
            |(candidate_label, candidate_value)| {
                candidate_label == label && candidate_value == value
            },
        )?;
        u32::try_from(position).ok()
    }

    /// The labels, in order.
    #[must_use]
    pub fn as_slice(&self) -> &[String] {
        &self.labels
    }

    /// The exact scalar payloads, in label order.
    #[must_use]
    pub fn values(&self) -> &[CatChoiceValue] {
        &self.values
    }

    /// Iterates over the labels, in order.
    pub fn iter(&self) -> core::slice::Iter<'_, String> {
        self.labels.iter()
    }

    /// The number of choices as a `u32`.
    ///
    /// Cannot overflow: the constructor caps the length at `u32::MAX`.
    #[must_use]
    pub fn count(&self) -> u32 {
        u32::try_from(self.labels.len()).unwrap_or(u32::MAX)
    }
}

fn validate_choice_count(len: usize) -> Result<()> {
    if len == 0 {
        return Err(Error::InvalidSpace(
            "a categorical distribution needs at least one choice".into(),
        ));
    }
    if u32::try_from(len).is_err() {
        return Err(Error::InvalidSpace(format!(
            "a categorical distribution supports at most {} choices, got {len}",
            u32::MAX
        )));
    }
    Ok(())
}

impl TryFrom<Vec<String>> for CatChoices {
    type Error = Error;

    fn try_from(labels: Vec<String>) -> Result<Self> {
        Self::try_new(labels)
    }
}

impl From<CatChoices> for Vec<String> {
    fn from(choices: CatChoices) -> Self {
        choices.labels
    }
}

impl Serialize for CatChoices {
    fn serialize<S>(&self, serializer: S) -> core::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        VersionedCatChoices {
            version: CAT_CHOICES_VERSION,
            choices: self
                .labels
                .iter()
                .cloned()
                .zip(self.values.iter().cloned())
                .map(|(label, value)| CatChoiceRecord { label, value })
                .collect(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for CatChoices {
    fn deserialize<D>(deserializer: D) -> core::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        match serde_json::Value::deserialize(deserializer)? {
            serde_json::Value::Array(labels) => {
                let labels: Vec<String> = serde_json::from_value(serde_json::Value::Array(labels))
                    .map_err(serde::de::Error::custom)?;
                Self::try_from(labels).map_err(serde::de::Error::custom)
            }
            serde_json::Value::Object(object) => {
                let version = object
                    .get("version")
                    .and_then(serde_json::Value::as_u64)
                    .ok_or_else(|| {
                        serde::de::Error::custom("categorical choice schema is missing its version")
                    })?;
                if version != u64::from(CAT_CHOICES_VERSION) {
                    return Err(serde::de::Error::custom(format!(
                        "{CATEGORICAL_SCHEMA_INCOMPATIBLE_MARKER}: incompatible categorical choice schema version {version}; supported version is {CAT_CHOICES_VERSION}"
                    )));
                }
                let versioned: VersionedCatChoices =
                    serde_json::from_value(serde_json::Value::Object(object))
                        .map_err(serde::de::Error::custom)?;
                Self::try_new_with_typed_choices(
                    versioned
                        .choices
                        .into_iter()
                        .map(|choice| (choice.label, choice.value)),
                )
                .map_err(serde::de::Error::custom)
            }
            other => Err(serde::de::Error::custom(format!(
                "expected a legacy categorical string array or a versioned categorical object, got {other}"
            ))),
        }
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
mod tests {
    use super::{CatChoiceValue, CatChoices, ParamValue};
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
            CatChoices::try_new(Vec::<String>::new()),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            CatChoices::try_new(["adam", "sgd", "adam"]),
            Err(Error::InvalidSpace(_))
        ));
        CatChoices::try_new(["adam", "sgd"]).unwrap();
    }

    #[test]
    fn choices_index_both_ways() {
        let choices = CatChoices::try_new(["a", "b", "c"]).unwrap();
        assert_eq!(choices.count(), 3);
        assert_eq!(choices.label(2), Some("c"));
        assert_eq!(choices.label(3), None);
        assert_eq!(choices.index_of("b"), Some(1));
        assert_eq!(choices.index_of("z"), None);
        assert_eq!(
            choices.value(1),
            Some(&CatChoiceValue::String("b".to_owned()))
        );
        assert!(!choices.is_empty());
    }

    #[test]
    fn typed_lookup_never_reinterprets_a_label() {
        let choices = CatChoices::try_new_with_typed_choices([
            ("1", CatChoiceValue::String("1".to_owned())),
            ("one", CatChoiceValue::I64(1)),
        ])
        .unwrap();
        assert_eq!(
            choices.index_of_typed("1", &CatChoiceValue::String("1".to_owned())),
            Some(0)
        );
        assert_eq!(choices.index_of_typed("1", &CatChoiceValue::I64(1)), None);
    }

    /// Deserialization must go through the same validation as construction —
    /// otherwise a hand-edited journal could reintroduce duplicate labels.
    #[test]
    fn choices_serde_validates() {
        let choices = CatChoices::try_new(["a", "b"]).unwrap();
        let json = serde_json::to_string(&choices).unwrap();
        assert_eq!(
            json,
            r#"{"version":1,"choices":[{"label":"a","value":{"type":"string","value":"a"}},{"label":"b","value":{"type":"string","value":"b"}}]}"#
        );
        assert_eq!(serde_json::from_str::<CatChoices>(&json).unwrap(), choices);
        serde_json::from_str::<CatChoices>(r#"["a","a"]"#).unwrap_err();
        serde_json::from_str::<CatChoices>("[]").unwrap_err();
    }

    #[test]
    fn legacy_choice_arrays_decode_only_as_strings() {
        let choices: CatChoices = serde_json::from_str(r#"["1","True","0.5"]"#).unwrap();
        assert_eq!(
            choices.values(),
            &[
                CatChoiceValue::String("1".to_owned()),
                CatChoiceValue::String("True".to_owned()),
                CatChoiceValue::String("0.5".to_owned()),
            ]
        );
    }

    #[test]
    fn typed_choices_round_trip_mixed_scalars_exactly() {
        let choices = CatChoices::try_new_with_typed_choices([
            ("True", CatChoiceValue::Bool(true)),
            ("7", CatChoiceValue::I64(7)),
            ("0.5", CatChoiceValue::F64(0.5)),
            ("01", CatChoiceValue::String("01".to_owned())),
        ])
        .unwrap();
        let json = serde_json::to_string(&choices).unwrap();
        let decoded: CatChoices = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, choices);
        assert_eq!(
            decoded.value(3),
            Some(&CatChoiceValue::String("01".to_owned()))
        );
    }

    #[test]
    fn typed_choices_reject_non_finite_and_unknown_versions() {
        assert!(matches!(
            CatChoices::try_new_with_typed_choices([("nan", CatChoiceValue::F64(f64::NAN))]),
            Err(Error::InvalidSpace(_))
        ));
        let unknown =
            r#"{"version":2,"choices":[{"label":"a","value":{"type":"string","value":"a"}}]}"#;
        let error = serde_json::from_str::<CatChoices>(unknown).unwrap_err();
        assert!(error.to_string().contains("incompatible"), "{error}");
    }
}
