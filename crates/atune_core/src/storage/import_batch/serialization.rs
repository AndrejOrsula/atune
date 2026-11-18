use core::fmt;
use core::fmt::Formatter;
use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

// Portable JSON float representation.

#[derive(Debug, Clone, Copy, PartialEq)]
struct JsonF64(f64);

impl Serialize for JsonF64 {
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

impl<'de> Deserialize<'de> for JsonF64 {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct AnyFloat;

        impl Visitor<'_> for AnyFloat {
            type Value = JsonF64;

            fn expecting(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
                formatter.write_str(r#"a number, or "NaN", "Infinity" or "-Infinity""#)
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<JsonF64, E> {
                Ok(JsonF64(v))
            }

            #[expect(
                clippy::cast_precision_loss,
                reason = "large JSON integers cannot be represented exactly by f64"
            )]
            fn visit_i64<E: de::Error>(self, v: i64) -> Result<JsonF64, E> {
                Ok(JsonF64(v as f64))
            }

            #[expect(
                clippy::cast_precision_loss,
                reason = "large JSON integers cannot be represented exactly by f64"
            )]
            fn visit_u64<E: de::Error>(self, v: u64) -> Result<JsonF64, E> {
                Ok(JsonF64(v as f64))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<JsonF64, E> {
                match v {
                    "NaN" => Ok(JsonF64(f64::NAN)),
                    "Infinity" => Ok(JsonF64(f64::INFINITY)),
                    "-Infinity" => Ok(JsonF64(f64::NEG_INFINITY)),
                    other => Err(E::custom(format!("not an import float: {other:?}"))),
                }
            }
        }

        deserializer.deserialize_any(AnyFloat)
    }
}

pub(super) mod json_f64_vec {
    use super::JsonF64;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(in crate::storage::import_batch) fn serialize<S: Serializer>(
        values: &[f64],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        values
            .iter()
            .copied()
            .map(JsonF64)
            .collect::<Vec<_>>()
            .serialize(serializer)
    }

    pub(in crate::storage::import_batch) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<f64>, D::Error> {
        Ok(Vec::<JsonF64>::deserialize(deserializer)?
            .into_iter()
            .map(|value| value.0)
            .collect())
    }
}

pub(super) mod json_optional_f64_vec {
    use super::JsonF64;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[expect(
        clippy::ref_option,
        reason = "serde::with requires the exact field reference type"
    )]
    pub(in crate::storage::import_batch) fn serialize<S: Serializer>(
        values: &Option<Vec<f64>>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        values
            .as_ref()
            .map(|values| values.iter().copied().map(JsonF64).collect::<Vec<_>>())
            .serialize(serializer)
    }

    pub(in crate::storage::import_batch) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Vec<f64>>, D::Error> {
        Ok(Option::<Vec<JsonF64>>::deserialize(deserializer)?
            .map(|values| values.into_iter().map(|value| value.0).collect()))
    }
}

pub(super) mod json_steps {
    use super::JsonF64;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(in crate::storage::import_batch) fn serialize<S: Serializer>(
        steps: &[(u64, Vec<f64>)],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        steps
            .iter()
            .map(|(step, values)| {
                (
                    *step,
                    values.iter().copied().map(JsonF64).collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>()
            .serialize(serializer)
    }

    pub(in crate::storage::import_batch) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Vec<(u64, Vec<f64>)>, D::Error> {
        Ok(Vec::<(u64, Vec<JsonF64>)>::deserialize(deserializer)?
            .into_iter()
            .map(|(step, values)| (step, values.into_iter().map(|value| value.0).collect()))
            .collect())
    }
}
