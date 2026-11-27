//! Declared search spaces.

use crate::error::{Error, Result};
use crate::space::assignment::Assignment;
use crate::space::distribution::Distribution;
use core::slice;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// One declared parameter: a name and its support.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamSpec {
    name: String,
    distribution: Distribution,
}

impl ParamSpec {
    /// Declares a parameter.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the name is empty or the distribution is
    /// malformed.
    pub fn try_new(name: impl Into<String>, distribution: Distribution) -> Result<Self> {
        let name: String = name.into();
        if name.is_empty() {
            return Err(Error::InvalidSpace(
                "a parameter name cannot be empty".into(),
            ));
        }
        distribution.validate()?;
        Ok(Self { name, distribution })
    }

    /// The parameter name, stable across trials and storage.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The parameter's declared support.
    #[must_use]
    pub const fn distribution(&self) -> &Distribution {
        &self.distribution
    }
}

/// An ordered set of declared parameters.
///
/// Two orders coexist on purpose:
///
/// - **declaration order** is what [`iter`](SpaceSchema::iter) yields and what
///   the `Grid` sampler enumerates in, so a schema written by a human keeps
///   reading like the struct it came from;
/// - **sorted order** is what [`Assignment`] uses for the resulting values.
///
/// Both are deterministic; neither is a hash order. Lookup by name goes
/// through an index, so `get` stays cheap for wide spaces.
///
/// Duplicate names are rejected at construction: a name is a parameter's
/// identity, and two supports for one identity is exactly the ambiguity the
/// compatibility check exists to prevent.
///
/// ```
/// use atune_core::space::{Distribution, ParamSpec, SpaceSchema};
///
/// let schema = SpaceSchema::try_new([
///     ParamSpec::try_new("lr", Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap()).unwrap(),
///     ParamSpec::try_new("batch", Distribution::try_new_with_log_int(16, 512).unwrap()).unwrap(),
/// ])
/// .unwrap();
///
/// assert_eq!(schema.len(), 2);
/// assert_eq!(schema.names().collect::<Vec<_>>(), ["lr", "batch"]); // declaration order
/// assert!(schema.get("batch").is_some());
/// ```
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(try_from = "Vec<ParamSpec>", into = "Vec<ParamSpec>")]
pub struct SpaceSchema {
    specs: Vec<ParamSpec>,
    /// Name to position in `specs`. A `BTreeMap` rather than a hash map so
    /// that nothing in this crate can accidentally iterate in hash order.
    index: BTreeMap<String, usize>,
}

impl SpaceSchema {
    /// Creates an empty schema.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a schema from parameter declarations, in declaration order.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if a name occurs twice.
    pub fn try_new<I>(specs: I) -> Result<Self>
    where
        I: IntoIterator<Item = ParamSpec>,
    {
        let mut schema = Self::new();
        for spec in specs {
            schema.push(spec)?;
        }
        Ok(schema)
    }

    /// Appends a declaration.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the name is already declared.
    pub fn push(&mut self, spec: ParamSpec) -> Result<()> {
        if spec.name().is_empty() {
            return Err(Error::InvalidSpace(
                "a parameter name cannot be empty".into(),
            ));
        }
        if self.index.contains_key(spec.name()) {
            return Err(Error::InvalidSpace(format!(
                "duplicate parameter `{}`",
                spec.name()
            )));
        }
        self.index.insert(spec.name().to_owned(), self.specs.len());
        self.specs.push(spec);
        Ok(())
    }

    /// Declares `name` with `distribution`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidSpace`] if the name is empty or already declared, or
    /// the distribution is malformed.
    pub fn declare(&mut self, name: impl Into<String>, distribution: Distribution) -> Result<()> {
        self.push(ParamSpec::try_new(name, distribution)?)
    }

    /// The declaration for `name`, if it exists.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ParamSpec> {
        let at = self.index.get(name)?;
        self.specs.get(*at)
    }

    /// The support declared for `name`, if it exists.
    #[must_use]
    pub fn distribution(&self, name: &str) -> Option<&Distribution> {
        self.get(name).map(ParamSpec::distribution)
    }

    /// Whether `name` is declared.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// The declarations, in declaration order.
    pub fn iter(&self) -> slice::Iter<'_, ParamSpec> {
        self.specs.iter()
    }

    /// The declared names, in declaration order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.specs.iter().map(ParamSpec::name)
    }

    /// The number of declared parameters.
    #[must_use]
    pub fn len(&self) -> usize {
        self.specs.len()
    }

    /// Whether no parameters are declared.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }

    /// The number of distinct configurations, or `None` if any parameter is
    /// continuous.
    ///
    /// Saturates at `u64::MAX`. This is what an exhaustive sampler checks
    /// before deciding a space can be enumerated at all.
    #[must_use]
    pub fn cardinality(&self) -> Option<u64> {
        let mut total: u64 = 1;
        for spec in &self.specs {
            total = total.saturating_mul(spec.distribution().cardinality()?);
        }
        Some(total)
    }

    /// Checks that every value in `params` belongs to its declared support.
    ///
    /// Extra bindings that the schema does not declare are ignored: a
    /// define-by-run objective may legitimately suggest parameters outside a
    /// statically declared subset.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] naming the first offending parameter.
    pub fn validate_assignment(&self, params: &Assignment) -> Result<()> {
        for spec in &self.specs {
            if let Some(value) = params.get(spec.name())
                && !spec.distribution().contains(value)
            {
                return Err(Error::OutOfRange {
                    param: spec.name().to_owned(),
                    detail: format!("{value} is outside {:?}", spec.distribution()),
                });
            }
        }
        Ok(())
    }
}

impl TryFrom<Vec<ParamSpec>> for SpaceSchema {
    type Error = Error;

    fn try_from(specs: Vec<ParamSpec>) -> Result<Self> {
        Self::try_new(specs)
    }
}

impl From<SpaceSchema> for Vec<ParamSpec> {
    fn from(schema: SpaceSchema) -> Self {
        schema.specs
    }
}

impl<'a> IntoIterator for &'a SpaceSchema {
    type Item = &'a ParamSpec;
    type IntoIter = slice::Iter<'a, ParamSpec>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::{ParamSpec, SpaceSchema};
    use crate::error::Error;
    use crate::space::{Assignment, Distribution, ParamValue};

    fn schema() -> SpaceSchema {
        SpaceSchema::try_new([
            ParamSpec::try_new(
                "lr",
                Distribution::try_new_with_log_float(1e-5, 1e-2).unwrap(),
            )
            .unwrap(),
            ParamSpec::try_new(
                "batch",
                Distribution::try_new_with_stepped_int(16, 64, 16).unwrap(),
            )
            .unwrap(),
            ParamSpec::try_new("amp", Distribution::new_with_boolean()).unwrap(),
        ])
        .unwrap()
    }

    #[test]
    fn declaration_order_is_preserved() {
        assert_eq!(
            schema().names().collect::<Vec<_>>(),
            ["lr", "batch", "amp"],
            "schema order must not be sorted"
        );
    }

    #[test]
    fn lookup_by_name_works_and_is_typed() {
        let schema = schema();
        assert!(schema.contains("batch"));
        assert!(!schema.contains("nope"));
        assert_eq!(schema.get("nope"), None);
        assert_eq!(
            schema.distribution("amp").cloned(),
            Some(Distribution::new_with_boolean())
        );
        assert_eq!(schema.len(), 3);
        assert!(!schema.is_empty());
        assert!(SpaceSchema::new().is_empty());
    }

    #[test]
    fn duplicate_names_are_rejected() {
        let dup = SpaceSchema::try_new([
            ParamSpec::try_new("x", Distribution::new_with_boolean()).unwrap(),
            ParamSpec::try_new("x", Distribution::new_with_boolean()).unwrap(),
        ]);
        assert!(matches!(dup, Err(Error::InvalidSpace(_))));

        let mut schema = schema();
        assert!(matches!(
            schema.declare("lr", Distribution::new_with_boolean()),
            Err(Error::InvalidSpace(_))
        ));
    }

    #[test]
    fn empty_names_and_bad_distributions_are_rejected() {
        assert!(matches!(
            ParamSpec::try_new("", Distribution::new_with_boolean()),
            Err(Error::InvalidSpace(_))
        ));
        assert!(matches!(
            ParamSpec::try_new(
                "x",
                Distribution::Float {
                    low: 1.0,
                    high: 0.0,
                    log: false,
                    step: None
                }
            ),
            Err(Error::InvalidSpace(_))
        ));
    }

    #[test]
    fn cardinality_multiplies_finite_supports() {
        // batch: 16, 32, 48, 64 (4) × amp: 2 = 8, but `lr` is continuous.
        assert_eq!(schema().cardinality(), None);

        let finite = SpaceSchema::try_new([
            ParamSpec::try_new(
                "batch",
                Distribution::try_new_with_stepped_int(16, 64, 16).unwrap(),
            )
            .unwrap(),
            ParamSpec::try_new("amp", Distribution::new_with_boolean()).unwrap(),
        ])
        .unwrap();
        assert_eq!(finite.cardinality(), Some(8));
        assert_eq!(SpaceSchema::new().cardinality(), Some(1));
    }

    #[test]
    fn assignment_validation_names_the_offender() {
        let schema = schema();
        let mut params = Assignment::new();
        params.insert("lr", ParamValue::F64(1e-3));
        params.insert("batch", ParamValue::I64(32));
        params.insert("amp", ParamValue::Bool(true));
        params.insert("undeclared", ParamValue::I64(0));
        schema.validate_assignment(&params).unwrap();

        params.insert("batch", ParamValue::I64(20)); // off the step grid
        let err = schema.validate_assignment(&params).unwrap_err();
        assert!(matches!(&err, Error::OutOfRange { param, .. } if param == "batch"));
    }

    #[test]
    fn serde_round_trips_and_rejects_duplicates() {
        let json = serde_json::to_string(&schema()).unwrap();
        let back: SpaceSchema = serde_json::from_str(&json).unwrap();
        assert_eq!(back, schema());
        assert_eq!(back.names().collect::<Vec<_>>(), ["lr", "batch", "amp"]);

        let dup = r#"[{"name":"x","distribution":"Bool"},{"name":"x","distribution":"Bool"}]"#;
        serde_json::from_str::<SpaceSchema>(dup).unwrap_err();
    }
}
