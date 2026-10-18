//! The order of named constraint keys, shared by the Optuna journal importer
//! and the Python binding.
//!
//! Workspace plumbing rather than user API: atune's core stores constraints as
//! a positional vector, and both named-constraint front ends (Optuna 5's
//! `constraints:<key>` system attrs and the binding's `constraints` dict) must
//! project names onto positions identically, so a study written through one
//! reads back in the same order through the other.

use core::cmp::Ordering;

/// Compares two named-constraint keys exactly as Optuna 5's importer orders
/// them.
///
/// Keys that are non-empty ASCII unsigned decimals, of any length, come first,
/// by numeric value; equal values (`"01"` and `"1"`) fall back to lexical
/// order. Every other key, including the empty one, follows in lexical order.
#[must_use]
pub fn compare_keys(a: &str, b: &str) -> Ordering {
    let numeric = |key: &str| !key.is_empty() && key.bytes().all(|byte| byte.is_ascii_digit());
    match (numeric(a), numeric(b)) {
        (true, true) => {
            let left = a.trim_start_matches('0');
            let right = b.trim_start_matches('0');
            left.len()
                .cmp(&right.len())
                .then_with(|| left.cmp(right))
                .then_with(|| a.cmp(b))
        }
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => a.cmp(b),
    }
}

#[cfg(test)]
mod tests {
    use super::compare_keys;

    #[test]
    fn decimal_keys_sort_by_value_then_lexically_before_other_keys() {
        let mut keys = [
            "10",
            "2",
            "01",
            "1",
            "18446744073709551616",
            "9999999999999999999",
            "a",
            "",
            "0",
        ];
        keys.sort_by(|a, b| compare_keys(a, b));
        assert_eq!(
            keys,
            [
                "0",
                "01",
                "1",
                "2",
                "10",
                "9999999999999999999",
                "18446744073709551616",
                "",
                "a"
            ]
        );
    }
}
