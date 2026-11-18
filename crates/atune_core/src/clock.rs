//! Time, injected rather than read.
//!
//! Study timestamps come from an injected [`Clock`]. Two reasons, both
//! load-bearing:
//!
//! - **wasm.** `wasm32-unknown-unknown` has no wall clock;
//!   `SystemTime::now()` panics there. Keeping time behind a trait is what
//!   lets `cargo check -p atune_core --target wasm32-unknown-unknown
//!   --no-default-features` stay green.
//! - **Determinism.** Tests drive [`ManualClock`] and get reproducible
//!   heartbeat, deadline and fail-over behaviour instead of sleeping.
//!
//! [`SystemClock`] is the production implementation and lives behind the
//! `system` feature. [`ManualClock`] is always available.

use core::fmt::Debug;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
#[cfg(feature = "system")]
use std::time;
#[cfg(feature = "system")]
use std::time::SystemTime;

/// A source of milliseconds.
///
/// Implementations must be cheap to call (it happens on every report) and must
/// never panic. The absolute epoch is deliberately unspecified: `atune` only
/// ever computes *differences* and compares against caller-supplied deadlines,
/// so a clock that starts at zero is as valid as one that returns Unix time.
///
/// Monotonicity is expected but not enforced; consumers must tolerate a
/// backwards step (for instance by saturating the subtraction) rather than
/// panicking.
pub trait Clock: Send + Sync + Debug {
    /// The current time, in milliseconds since this clock's epoch.
    fn now_millis(&self) -> u64;
}

impl<C> Clock for &C
where
    C: Clock + ?Sized,
{
    fn now_millis(&self) -> u64 {
        (**self).now_millis()
    }
}

impl<C> Clock for Arc<C>
where
    C: Clock + ?Sized,
{
    fn now_millis(&self) -> u64 {
        (**self).now_millis()
    }
}

/// The operating system's wall clock, in milliseconds since the Unix epoch.
///
/// Available only with the `system` feature: `wasm32-unknown-unknown` has no
/// such clock.
#[cfg(feature = "system")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SystemClock;

#[cfg(feature = "system")]
impl SystemClock {
    /// Creates a system clock. It holds no state, so every value reads the same
    /// clock as [`SystemClock::default`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

#[cfg(feature = "system")]
impl Clock for SystemClock {
    /// Milliseconds since the Unix epoch.
    ///
    /// Saturating and panic-free: a clock set before 1970 (or a value beyond
    /// `u64::MAX` milliseconds, roughly the year 584 million) yields `0` and
    /// `u64::MAX` respectively instead of unwrapping a `SystemTimeError`.
    fn now_millis(&self) -> u64 {
        SystemTime::now()
            .duration_since(time::UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
    }
}

/// A clock that only moves when a test moves it.
///
/// Shareable across threads without external locking (the time is an atomic),
/// available on every target including wasm, and the reason deterministic
/// tests of heartbeats, deadlines and fail-over do not have to sleep.
///
/// ```
/// use atune_core::clock::{Clock, ManualClock};
///
/// let clock = ManualClock::new(1_000);
/// assert_eq!(clock.now_millis(), 1_000);
/// clock.advance(500);
/// assert_eq!(clock.now_millis(), 1_500);
/// clock.set(0);
/// assert_eq!(clock.now_millis(), 0);
/// ```
#[derive(Debug, Default)]
pub struct ManualClock {
    millis: AtomicU64,
}

impl ManualClock {
    /// Creates a clock reading `start_millis`.
    #[must_use]
    pub const fn new(start_millis: u64) -> Self {
        Self {
            millis: AtomicU64::new(start_millis),
        }
    }

    /// Jumps the clock to `millis`, which may be earlier than its current
    /// reading.
    pub fn set(&self, millis: u64) {
        self.millis.store(millis, Ordering::SeqCst);
    }

    /// Moves the clock forward, saturating at `u64::MAX`.
    ///
    /// Returns the new time.
    pub fn advance(&self, millis: u64) -> u64 {
        // `fetch_update` cannot fail here: the closure always returns `Some`.
        let mut current = self.millis.load(Ordering::SeqCst);
        loop {
            let next = current.saturating_add(millis);
            match self.millis.compare_exchange_weak(
                current,
                next,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return next,
                Err(observed) => current = observed,
            }
        }
    }
}

impl Clock for ManualClock {
    fn now_millis(&self) -> u64 {
        self.millis.load(Ordering::SeqCst)
    }
}

#[cfg(test)]
mod tests {
    use super::{Clock, ManualClock};
    use std::sync::Arc;

    const fn assert_object_safe(_: &dyn Clock) {}

    #[test]
    fn manual_clock_is_a_usable_trait_object() {
        let clock = ManualClock::new(7);
        assert_object_safe(&clock);
        let dynamic: &dyn Clock = &clock;
        assert_eq!(dynamic.now_millis(), 7);
    }

    #[test]
    fn manual_clock_only_moves_when_told() {
        let clock = ManualClock::new(0);
        assert_eq!(clock.now_millis(), 0);
        assert_eq!(
            clock.now_millis(),
            0,
            "reading the clock must not advance it"
        );
        assert_eq!(clock.advance(10), 10);
        assert_eq!(clock.now_millis(), 10);
        clock.set(3);
        assert_eq!(clock.now_millis(), 3);
    }

    #[test]
    fn advance_saturates_instead_of_overflowing() {
        let clock = ManualClock::new(u64::MAX - 1);
        assert_eq!(clock.advance(100), u64::MAX);
    }

    #[test]
    fn manual_clock_is_shareable() {
        let clock = Arc::new(ManualClock::new(0));
        let shared = Arc::clone(&clock);
        shared.advance(5);
        assert_eq!(clock.now_millis(), 5);
        // The blanket `Arc` impl makes the handle itself a `Clock`.
        assert_eq!(Clock::now_millis(&shared), 5);
    }

    #[cfg(feature = "system")]
    #[test]
    fn system_clock_is_plausible_and_monotone_enough() {
        use super::SystemClock;
        let clock = SystemClock::new();
        let first = clock.now_millis();
        // Any time after 2020-01-01; catches an epoch/unit mistake.
        assert!(first > 1_577_836_800_000, "implausible timestamp {first}");
        assert!(clock.now_millis() >= first);
    }
}
