//! Name-to-value maps.

use crate::space::value::ParamValue;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::collections::btree_map::{Iter, Keys, Values};

/// The parameters of one trial: names to typed values.
///
/// Backed by a [`BTreeMap`], so iteration is **sorted by parameter name** —
/// not a style preference but a [determinism
/// requirement](https://andrejorsula.github.io/atune/latest/concepts/determinism/):
/// a sampler that walks an assignment, a
/// journal that serializes one, and a hash computed over one must all see the
/// same order on every machine and every run.
///
/// ```
/// use atune_core::space::{Assignment, ParamValue};
///
/// let mut params = Assignment::new();
/// params.insert("lr", ParamValue::F64(0.01));
/// params.insert("batch", ParamValue::I64(64));
/// params.insert("amp", ParamValue::Bool(true));
///
/// let names: Vec<_> = params.iter().map(|(name, _)| name.as_str()).collect();
/// assert_eq!(names, ["amp", "batch", "lr"]); // sorted, always
/// assert_eq!(params.get("lr"), Some(&ParamValue::F64(0.01)));
/// ```
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Assignment(BTreeMap<String, ParamValue>);

impl Assignment {
    /// An empty assignment.
    #[must_use]
    pub const fn new() -> Self {
        Self(BTreeMap::new())
    }

    /// The value bound to `name`, if any.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ParamValue> {
        self.0.get(name)
    }

    /// Binds `name` to `value`, returning the previous binding if there was
    /// one.
    pub fn insert(&mut self, name: impl Into<String>, value: ParamValue) -> Option<ParamValue> {
        self.0.insert(name.into(), value)
    }

    /// Removes `name`, returning its value if it was bound.
    pub fn remove(&mut self, name: &str) -> Option<ParamValue> {
        self.0.remove(name)
    }

    /// `true` if `name` is bound.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }

    /// The number of bound parameters.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// `true` if nothing is bound.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Iterates over `(name, value)` pairs, sorted by name.
    pub fn iter(&self) -> Iter<'_, String, ParamValue> {
        self.0.iter()
    }

    /// Iterates over the names, sorted.
    pub fn names(&self) -> Keys<'_, String, ParamValue> {
        self.0.keys()
    }

    /// Iterates over the values, in name order.
    pub fn values(&self) -> Values<'_, String, ParamValue> {
        self.0.values()
    }

    /// Inserts every binding of `other`, overwriting on conflict.
    pub fn merge_from(&mut self, other: &Self) {
        for (name, value) in other {
            self.0.insert(name.clone(), *value);
        }
    }
}

impl<K> FromIterator<(K, ParamValue)> for Assignment
where
    K: Into<String>,
{
    fn from_iter<I: IntoIterator<Item = (K, ParamValue)>>(iter: I) -> Self {
        Self(
            iter.into_iter()
                .map(|(name, value)| (name.into(), value))
                .collect(),
        )
    }
}

impl<'a> IntoIterator for &'a Assignment {
    type Item = (&'a String, &'a ParamValue);
    type IntoIter = Iter<'a, String, ParamValue>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl IntoIterator for Assignment {
    type Item = (String, ParamValue);
    type IntoIter = std::collections::btree_map::IntoIter<String, ParamValue>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::Assignment;
    use crate::space::ParamValue;

    fn sample() -> Assignment {
        [
            ("zeta", ParamValue::I64(1)),
            ("alpha", ParamValue::F64(0.5)),
            ("mid", ParamValue::Bool(false)),
        ]
        .into_iter()
        .collect()
    }

    /// The determinism requirement: insertion order must not leak.
    #[test]
    fn iteration_is_sorted_regardless_of_insertion_order() {
        let forward = sample();
        let mut backward = Assignment::new();
        backward.insert("mid", ParamValue::Bool(false));
        backward.insert("alpha", ParamValue::F64(0.5));
        backward.insert("zeta", ParamValue::I64(1));

        let names: Vec<&str> = forward.names().map(String::as_str).collect();
        assert_eq!(names, ["alpha", "mid", "zeta"]);
        assert_eq!(
            names,
            backward.names().map(String::as_str).collect::<Vec<_>>()
        );
        assert_eq!(forward, backward);
    }

    #[test]
    fn basic_map_operations() {
        let mut params = sample();
        assert_eq!(params.len(), 3);
        assert!(!params.is_empty());
        assert!(params.contains("mid"));
        assert_eq!(params.get("alpha"), Some(&ParamValue::F64(0.5)));
        assert_eq!(params.get("absent"), None);
        assert_eq!(
            params.insert("alpha", ParamValue::F64(1.5)),
            Some(ParamValue::F64(0.5))
        );
        assert_eq!(params.remove("alpha"), Some(ParamValue::F64(1.5)));
        assert_eq!(params.remove("alpha"), None);
        assert_eq!(params.len(), 2);
        assert!(Assignment::new().is_empty());
    }

    #[test]
    fn merge_overwrites_on_conflict() {
        let mut base = sample();
        let mut overlay = Assignment::new();
        overlay.insert("alpha", ParamValue::F64(9.0));
        overlay.insert("new", ParamValue::I64(7));
        base.merge_from(&overlay);
        assert_eq!(base.get("alpha"), Some(&ParamValue::F64(9.0)));
        assert_eq!(base.get("new"), Some(&ParamValue::I64(7)));
        assert_eq!(base.len(), 4);
    }

    /// Serialization must be a plain sorted object — journal bytes are part of
    /// the determinism contract.
    #[test]
    fn serde_is_a_sorted_transparent_map() {
        let json = serde_json::to_string(&sample()).unwrap();
        assert_eq!(
            json,
            r#"{"alpha":{"F64":0.5},"mid":{"Bool":false},"zeta":{"I64":1}}"#
        );
        let back: Assignment = serde_json::from_str(&json).unwrap();
        assert_eq!(back, sample());
    }

    #[test]
    fn owned_iteration_is_also_sorted() {
        let names: Vec<String> = sample().into_iter().map(|(name, _)| name).collect();
        assert_eq!(names, ["alpha", "mid", "zeta"]);
    }
}
