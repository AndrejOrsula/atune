//! The JSON spelling of an `f64` that keeps non-finite values.
//!
//! A diverging run legitimately reports `NaN` or `±inf`. JSON has no literal
//! for them and `serde_json` writes `null`, which then fails to read back as
//! an `f64`. The fields that opt in therefore go
//! through [`SafeF64`]: a finite value is a JSON number, and the three
//! non-finite ones are the strings `"NaN"`, `"Infinity"` and `"-Infinity"`.
//! The journal, staged imports, replicate fans and `atune`'s remote wire
//! share this one spelling.

use crate::trial::Intermediate;
use core::fmt;
use core::fmt::Formatter;
use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// An `f64` that survives JSON, non-finite values included.
///
/// Finite values are written as JSON numbers (`serde_json` uses the shortest
/// representation that round-trips bit-exactly); `NaN`, `inf` and `-inf`
/// become the strings `"NaN"`, `"Infinity"` and `"-Infinity"`.
///
/// Shared with `atune`'s remote wire, so it is public but hidden: it is not
/// a stable API.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SafeF64(pub f64);

impl SafeF64 {
    /// Wraps a slice for writing.
    #[must_use]
    pub fn wrap_all(values: &[f64]) -> Vec<Self> {
        values.iter().copied().map(Self).collect()
    }

    /// Unwraps a slice that was read.
    #[must_use]
    pub fn unwrap_all(values: &[Self]) -> Vec<f64> {
        values.iter().map(|value| value.0).collect()
    }
}

impl Serialize for SafeF64 {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.0.is_finite() {
            serializer.serialize_f64(self.0)
        } else if self.0.is_nan() {
            serializer.serialize_str("NaN")
        } else if self.0.is_sign_positive() {
            serializer.serialize_str("Infinity")
        } else {
            serializer.serialize_str("-Infinity")
        }
    }
}

impl<'de> Deserialize<'de> for SafeF64 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        /// Accepts a JSON number or one of the three non-finite spellings.
        struct AnyFloat;

        impl Visitor<'_> for AnyFloat {
            type Value = SafeF64;

            fn expecting(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
                formatter.write_str(r#"a number, or "NaN", "Infinity" or "-Infinity""#)
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<SafeF64, E> {
                Ok(SafeF64(v))
            }

            #[expect(
                clippy::cast_precision_loss,
                reason = "a JSON integer that large is already beyond f64's exact range; the \
                          alternative is refusing to read it at all"
            )]
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<SafeF64, E> {
                Ok(SafeF64(v as f64))
            }

            #[expect(
                clippy::cast_precision_loss,
                reason = "see visit_i64: the value is read as closely as f64 allows"
            )]
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<SafeF64, E> {
                Ok(SafeF64(v as f64))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<SafeF64, E> {
                match v {
                    "NaN" => Ok(SafeF64(f64::NAN)),
                    "Infinity" => Ok(SafeF64(f64::INFINITY)),
                    "-Infinity" => Ok(SafeF64(f64::NEG_INFINITY)),
                    other => Err(E::custom(format!("not a JSON float: {other:?}"))),
                }
            }
        }

        deserializer.deserialize_any(AnyFloat)
    }
}

/// serde for a `Vec<f64>` that keeps non-finite values.
pub(crate) mod f64_vec {
    use super::SafeF64;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    /// Serializes each value through [`SafeF64`].
    pub(crate) fn serialize<S: Serializer>(
        values: &[f64],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        SafeF64::wrap_all(values).serialize(serializer)
    }

    /// Deserializes a `Vec<f64>` written by [`serialize`].
    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<f64>, D::Error> {
        Ok(SafeF64::unwrap_all(&Vec::deserialize(deserializer)?))
    }
}

/// serde for an optional `Vec<f64>` that keeps non-finite values.
pub(crate) mod optional_f64_vec {
    use super::SafeF64;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    /// Serializes each present value through [`SafeF64`].
    #[expect(
        clippy::ref_option,
        reason = "serde::with requires the exact field reference type"
    )]
    pub(crate) fn serialize<S: Serializer>(
        values: &Option<Vec<f64>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        values
            .as_deref()
            .map(SafeF64::wrap_all)
            .serialize(serializer)
    }

    /// Deserializes an optional `Vec<f64>` written by [`serialize`].
    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Vec<f64>>, D::Error> {
        Ok(Option::<Vec<SafeF64>>::deserialize(deserializer)?
            .map(|values| SafeF64::unwrap_all(&values)))
    }
}

/// serde for intermediates as `(step, values)` tuples that keeps non-finite
/// values.
pub(crate) mod steps {
    use super::{Intermediate, SafeF64};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    /// Serializes each step's values through [`SafeF64`].
    pub(crate) fn serialize<S: Serializer>(
        steps: &[Intermediate],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        steps
            .iter()
            .map(|Intermediate { step, values }| (*step, SafeF64::wrap_all(values)))
            .collect::<Vec<_>>()
            .serialize(serializer)
    }

    /// Deserializes intermediates written by [`serialize`].
    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<Intermediate>, D::Error> {
        Ok(Vec::<(u64, Vec<SafeF64>)>::deserialize(deserializer)?
            .into_iter()
            .map(|(step, values)| Intermediate {
                step,
                values: SafeF64::unwrap_all(&values),
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::SafeF64;
    use crate::trial::Intermediate;
    use serde::{Deserialize, Serialize};

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Row {
        #[serde(with = "super::f64_vec")]
        values: Vec<f64>,
        #[serde(with = "super::optional_f64_vec")]
        partial: Option<Vec<f64>>,
        #[serde(with = "super::steps")]
        reports: Vec<Intermediate>,
    }

    #[test]
    fn non_finite_values_are_spelled_as_strings() {
        let spelled = [1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY].map(SafeF64);
        assert_eq!(
            serde_json::to_string(&spelled).unwrap(),
            r#"[1.5,"NaN","Infinity","-Infinity"]"#
        );
    }

    #[test]
    fn every_spelling_reads_back_bit_exactly() {
        let read: Vec<SafeF64> =
            serde_json::from_str(r#"[0.1,"NaN","Infinity","-Infinity",-7,18446744073709551615]"#)
                .unwrap();
        let bits: Vec<u64> = read.iter().map(|value| value.0.to_bits()).collect();
        let want = [
            0.1,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -7.0,
            18_446_744_073_709_551_615.0,
        ]
        .map(f64::to_bits);
        assert_eq!(bits, want);
    }

    #[test]
    fn another_string_is_refused() {
        let refused = serde_json::from_str::<SafeF64>(r#""inf""#).unwrap_err();
        assert!(
            refused.to_string().contains(r#"not a JSON float: "inf""#),
            "{refused}"
        );
    }

    #[test]
    fn another_shape_is_refused() {
        let refused = serde_json::from_str::<SafeF64>("null").unwrap_err();
        assert!(
            refused
                .to_string()
                .contains(r#"a number, or "NaN", "Infinity" or "-Infinity""#),
            "{refused}"
        );
    }

    #[test]
    fn the_field_helpers_keep_non_finite_values_and_the_tuple_shape() {
        let row = Row {
            values: vec![f64::INFINITY, 2.0],
            partial: Some(vec![f64::NEG_INFINITY]),
            reports: vec![Intermediate {
                step: 4,
                values: vec![0.5, f64::INFINITY],
            }],
        };
        let json = serde_json::to_string(&row).unwrap();
        assert_eq!(
            json,
            r#"{"values":["Infinity",2.0],"partial":["-Infinity"],"reports":[[4,[0.5,"Infinity"]]]}"#
        );
        assert_eq!(serde_json::from_str::<Row>(&json).unwrap(), row);
    }

    #[test]
    fn an_absent_optional_vector_stays_absent() {
        let json = r#"{"values":[],"partial":null,"reports":[]}"#;
        let row: Row = serde_json::from_str(json).unwrap();
        assert_eq!(row.partial, None);
        assert_eq!(serde_json::to_string(&row).unwrap(), json);
    }
}
