//! JSON-safe `f64` (de)serialization for replicate sub-results.
//!
//! The replicate fan is persisted as a [`StateBlob`](crate::storage::StateBlob),
//! whose payload is a `serde_json::Value`. A bare `NaN` or `±inf` `f64`
//! serializes to JSON `null` there and then fails to read back — exactly the
//! trap the journal's own float encoding avoids. A diverging RL run legitimately
//! produces such values, so this module encodes them the same way the journal
//! does: finite values as JSON numbers, the three non-finite ones as the strings
//! `"NaN"`, `"Infinity"` and `"-Infinity"`.
//!
//! The public [`ReplicateResult`](super::ReplicateResult) fields stay plain
//! `f64`/`Vec<f64>`; only their serde representation goes through the
//! [`SafeF64`] wrapper here.

use core::fmt;
use core::fmt::Formatter;
use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// An `f64` whose serde representation survives JSON, non-finite values
/// included.
#[derive(Debug, Clone, Copy, PartialEq)]
struct SafeF64(f64);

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
                reason = "a JSON integer this large is already beyond f64's exact range; reading it \
                          as closely as f64 allows beats refusing it"
            )]
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<SafeF64, E> {
                Ok(SafeF64(v as f64))
            }

            #[expect(
                clippy::cast_precision_loss,
                reason = "see visit_i64: read as closely as f64 allows"
            )]
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<SafeF64, E> {
                Ok(SafeF64(v as f64))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<SafeF64, E> {
                match v {
                    "NaN" => Ok(SafeF64(f64::NAN)),
                    "Infinity" => Ok(SafeF64(f64::INFINITY)),
                    "-Infinity" => Ok(SafeF64(f64::NEG_INFINITY)),
                    other => Err(E::custom(format!("not a replicate float: {other:?}"))),
                }
            }
        }

        deserializer.deserialize_any(AnyFloat)
    }
}

/// serde for a `Vec<f64>` that keeps non-finite values.
pub(super) mod f64_vec {
    use super::SafeF64;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    /// Serializes each value through [`SafeF64`].
    pub(in crate::seed_protocol) fn serialize<S: Serializer>(
        values: &[f64],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let wrapped: Vec<SafeF64> = values.iter().map(|value| SafeF64(*value)).collect();
        wrapped.serialize(serializer)
    }

    /// Deserializes a JSON-safe `Vec<f64>`.
    pub(in crate::seed_protocol) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<f64>, D::Error> {
        let wrapped = Vec::<SafeF64>::deserialize(deserializer)?;
        Ok(wrapped.into_iter().map(|value| value.0).collect())
    }
}

/// serde for `Vec<(u64, Vec<f64>)>` intermediates that keeps non-finite values.
pub(super) mod steps {
    use super::SafeF64;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    /// Serializes each step's values through [`SafeF64`].
    pub(in crate::seed_protocol) fn serialize<S: Serializer>(
        steps: &[(u64, Vec<f64>)],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let wrapped: Vec<(u64, Vec<SafeF64>)> = steps
            .iter()
            .map(|(step, values)| (*step, values.iter().map(|value| SafeF64(*value)).collect()))
            .collect();
        wrapped.serialize(serializer)
    }

    /// Deserializes JSON-safe intermediates.
    pub(in crate::seed_protocol) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<(u64, Vec<f64>)>, D::Error> {
        let wrapped = Vec::<(u64, Vec<SafeF64>)>::deserialize(deserializer)?;
        Ok(wrapped
            .into_iter()
            .map(|(step, values)| (step, values.into_iter().map(|value| value.0).collect()))
            .collect())
    }
}
