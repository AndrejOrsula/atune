//! Identifier newtypes.
//!
//! Every identifier is a distinct type so that a trial identifier can never be
//! passed where a study identifier is expected, and — the case that actually
//! matters for determinism — so that [`TrialId`] and [`TrialNumber`] cannot be
//! confused:
//!
//! | Type | Scope | Allocation | Used for |
//! |---|---|---|---|
//! | [`TrialId`] | storage-global | opaque, may have gaps, order unspecified | addressing a trial |
//! | [`TrialNumber`] | per study | contiguous from 0, race-safe | *seeding and ordering* |
//!
//! Sampling is keyed on the **number**, never on the id (the [determinism
//! contract](https://andrejorsula.github.io/atune/latest/concepts/determinism/)):
//! the parameters of trial number
//! *n* are a pure function of `(study_seed, n, space)` for stateless samplers,
//! which is what makes a multithreaded study reproduce a single-threaded one.
//! An id, by contrast, is whatever the backend handed out and may depend on
//! how many *other* studies exist in the same storage.

use serde::{Deserialize, Serialize};

macro_rules! define_id {
    ($(#[$meta:meta])* $name:ident, $what:literal) => {
        $(#[$meta])*
        #[derive(
            Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
        )]
        #[serde(transparent)]
        pub struct $name(pub u64);

        impl $name {
            #[doc = concat!("Wraps a raw ", $what, ".")]
            #[must_use]
            pub const fn new(raw: u64) -> Self {
                Self(raw)
            }

            #[doc = concat!("Returns the raw ", $what, ".")]
            #[must_use]
            pub const fn get(self) -> u64 {
                self.0
            }
        }

        impl From<u64> for $name {
            fn from(raw: u64) -> Self {
                Self(raw)
            }
        }

        impl From<$name> for u64 {
            fn from(id: $name) -> Self {
                id.0
            }
        }

        impl core::fmt::Display for $name {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                write!(f, "{}#{}", $what, self.0)
            }
        }
    };
}

define_id! {
    /// Identifies a study within one storage backend.
    StudyId, "study"
}

define_id! {
    /// Identifies a trial within one storage backend.
    ///
    /// Opaque and storage-global: ids may have gaps and their order carries no
    /// meaning. Use [`TrialNumber`] for anything that must be reproducible.
    TrialId, "trial"
}

define_id! {
    /// Identifies a worker (thread, process or remote client) in a study.
    ///
    /// Workers coordinate only through storage; the id exists so that
    /// heartbeats and fail-over can tell "my trial" from "somebody else's".
    WorkerId, "worker"
}

define_id! {
    /// The position of a trial **within its study**: contiguous, starting at 0.
    ///
    /// This is the determinism key. `seed_for(study_seed, number, stream)`
    /// derives every RNG stream a trial uses
    /// (see [`crate::seed`]), so trial number *n* of a given study always sees
    /// the same seed material regardless of wall clock, worker count or
    /// completion order.
    TrialNumber, "trial-number"
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, reason = "tests may panic")]
mod tests {
    use super::{StudyId, TrialId, TrialNumber, WorkerId};

    #[test]
    fn round_trips_through_raw_u64() {
        assert_eq!(TrialId::new(7).get(), 7);
        assert_eq!(u64::from(StudyId::from(3)), 3);
        assert_eq!(WorkerId::new(0).get(), 0);
    }

    #[test]
    fn orders_and_hashes_by_raw_value() {
        let mut ids = [
            TrialNumber::new(2),
            TrialNumber::new(0),
            TrialNumber::new(1),
        ];
        ids.sort_unstable();
        assert_eq!(
            ids,
            [
                TrialNumber::new(0),
                TrialNumber::new(1),
                TrialNumber::new(2)
            ]
        );

        let mut set = std::collections::HashSet::new();
        assert!(set.insert(TrialNumber::new(1)));
        assert!(!set.insert(TrialNumber::new(1)));
    }

    #[test]
    fn serde_is_transparent() {
        let json = serde_json::to_string(&TrialId::new(42)).expect("serialize");
        assert_eq!(json, "42");
        let back: TrialId = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, TrialId::new(42));
    }

    #[test]
    fn display_names_the_kind() {
        assert_eq!(TrialId::new(5).to_string(), "trial#5");
        assert_eq!(TrialNumber::new(5).to_string(), "trial-number#5");
    }
}
