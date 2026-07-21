//! Unix-epoch milliseconds → ISO-8601, without a calendar dependency.
//!
//! Optuna's journal records `datetime_start` / `datetime_complete` as
//! `datetime.now().isoformat(timespec="microseconds")` strings and reloads them
//! with `datetime.fromisoformat`. atune stores timestamps as `u64` milliseconds
//! from a [`Clock`](atune_core::clock::Clock) (Unix-epoch millis under the
//! system clock). This module renders those millis as a naive **UTC** ISO-8601
//! string with microsecond precision — e.g. `2026-07-21T12:34:56.000000` — which
//! `datetime.fromisoformat` parses to a naive `datetime`. The wall-clock offset
//! (atune keeps no timezone) is rendered as UTC; the dashboard only displays it.

/// Formats Unix-epoch milliseconds as a naive UTC ISO-8601 string.
///
/// The output always has the shape `YYYY-MM-DDTHH:MM:SS.ffffff` (microseconds,
/// six digits), matching Optuna's `timespec="microseconds"`.
pub(crate) fn millis_to_iso8601(millis: u64) -> String {
    // Total seconds since the epoch, saturating rather than panicking on the
    // (unreachable in practice) far future.
    let total_secs = i64::try_from(millis / 1000).unwrap_or(i64::MAX);
    let micros = millis % 1000 * 1000; // < 1_000_000
    let days = total_secs.div_euclid(86_400);
    let secs_of_day = total_secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{micros:06}")
}

/// Converts a count of days since 1970-01-01 into `(year, month, day)`.
///
/// Howard Hinnant's `civil_from_days` algorithm (public domain), which is exact
/// for the whole proleptic Gregorian calendar and needs no lookup tables.
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let day = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let month = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    (if month <= 2 { year + 1 } else { year }, month, day)
}

#[cfg(test)]
mod tests {
    use super::millis_to_iso8601;

    #[test]
    fn epoch_is_the_unix_zero() {
        assert_eq!(millis_to_iso8601(0), "1970-01-01T00:00:00.000000");
    }

    #[test]
    fn renders_a_known_instant() {
        // 2021-01-01T00:00:00Z = 1_609_459_200 s.
        assert_eq!(
            millis_to_iso8601(1_609_459_200_000),
            "2021-01-01T00:00:00.000000"
        );
        // Add 1h 2m 3.456s.
        assert_eq!(
            millis_to_iso8601(1_609_459_200_000 + 3_723_456),
            "2021-01-01T01:02:03.456000"
        );
    }

    #[test]
    fn handles_a_leap_day() {
        // 2020-02-29T12:00:00Z = 1_582_977_600 s.
        assert_eq!(
            millis_to_iso8601(1_582_977_600_000),
            "2020-02-29T12:00:00.000000"
        );
    }
}
