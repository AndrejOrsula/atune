//! Unit tests for the online tuner: exact UCB outputs (with error injection),
//! determinism, the allocation-free hot path, snapshot/restore round-trips and
//! the `drive_round` callback shape.
// Design provenance:
// independent-value checks — `docs/project/contributing.md#numerical-validation`;
// the determinism contract — `docs/concepts/determinism.md`.

#![expect(
    clippy::float_cmp,
    reason = "unit tests compare exact reproduced constants"
)]

use super::{MAX_WINDOW, Mabc, OnlineTuner, PbtLite};
use crate::error;
use crate::storage::StateBlob;
use crate::study::Direction;
use rand::RngExt;
use std::collections::BTreeSet;

// ---------------------------------------------------------------------------
// Exact UCB outputs, checked against an independent reimplementation
// ---------------------------------------------------------------------------

/// The documented UCB rule, reimplemented **in the test body** from the
/// equations in `bandit.rs` — never calling the production selector. This is the
/// independent calculation required for these expected values.
fn ref_ucb_select(counts: &[u32], sums: &[f64], c: f64) -> usize {
    let total: u32 = counts.iter().sum();
    let ln_t = f64::from(total.max(1)).ln();
    let mut best = 0_usize;
    let mut best_val = f64::NEG_INFINITY;
    for (i, (&n, &s)) in counts.iter().zip(sums).enumerate() {
        let ucb = if n == 0 {
            f64::INFINITY
        } else {
            let n = f64::from(n);
            s / n + c * (ln_t / n).sqrt()
        };
        if ucb > best_val {
            best_val = ucb;
            best = i;
        }
    }
    best
}

/// The reward each arm yields whenever it is pulled (constant per arm), for the
/// expected outputs. Arm 0 is best, then 1, then 2.
const GOLDEN_REWARDS: [f64; 3] = [1.0, 0.6, 0.2];
/// The candidate values, distinct from the arm rewards so the test also proves
/// `suggest()` maps the chosen *arm index* back to the chosen *value*.
const GOLDEN_VALUES: [f64; 3] = [10.0, 20.0, 30.0];
/// The exploration constant used for the expected outputs (a non-default value).
const GOLDEN_C: f64 = 2.0;

/// Simulates the reference selector over `rounds` and returns the arm sequence.
fn ref_sequence(
    rounds: usize,
    c: f64,
    mut ucb: impl FnMut(&[u32], &[f64], f64) -> usize,
) -> Vec<usize> {
    let mut counts = [0_u32; 3];
    let mut sums = [0.0_f64; 3];
    let mut seq = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let arm = ucb(&counts, &sums, c);
        seq.push(arm);
        counts[arm] += 1;
        sums[arm] += GOLDEN_REWARDS[arm];
    }
    seq
}

/// Drives the real tuner over `rounds` and returns the arm sequence it selected.
fn production_sequence(rounds: usize) -> Vec<usize> {
    let mut tuner = OnlineTuner::builder()
        .cluster("x", &GOLDEN_VALUES)
        .policy(Mabc::new_with_ucb(64).exploration(GOLDEN_C)) // window ≫ rounds: no eviction
        .direction(Direction::Maximize)
        .build()
        .unwrap();
    let mut seq = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let value = {
            let choice = tuner.suggest();
            choice.value_at(0).unwrap()
        };
        let arm = GOLDEN_VALUES.iter().position(|&v| v == value).unwrap();
        seq.push(arm);
        tuner.observe(GOLDEN_REWARDS[arm]);
    }
    seq
}

/// The exact UCB1 selection sequence, hand-derived and machine-checked.
///
/// With rewards `[1.0, 0.6, 0.2]`, `c = 2`, and a window larger than the run (so
/// this is plain UCB1, no eviction), the longhand derivation is:
///
/// - **r0**: all arms unpulled → `+∞` each → lowest index → **arm 0**. (n=[1,0,0])
/// - **r1**: arm 0 pulled, arms 1,2 unpulled → **arm 1**. (n=[1,1,0])
/// - **r2**: arm 2 unpulled → **arm 2**. (n=[1,1,1], sums=[1,.6,.2], t=3, ln3≈1.0986)
/// - **r3**: all n=1, exploration term equal, so max reward wins → **arm 0**.
/// - **r4**: t=4, ln4≈1.3863. UCB0=1+2√(1.3863/2)=2.665, UCB1=0.6+2√1.3863=2.955,
///   UCB2=0.2+2√1.3863=2.555 → **arm 1**. (n=[2,2,1])
/// - **r5**: t=5, ln5≈1.6094. UCB0=1+2√(1.6094/2)=2.794, UCB1=0.6+2√(0.8047)=2.394,
///   UCB2=0.2+2√1.6094=2.737 → **arm 0**. (n=[3,2,1])
///
/// i.e. the run opens `[0, 1, 2, 0, 1, 0, …]`. The full 12-round sequence is
/// checked against the independent reimplementation.
#[test]
fn ucb_selection_matches_the_hand_derived_golden() {
    let production = production_sequence(12);

    // The hand-derived opening.
    assert_eq!(
        &production[..6],
        &[0, 1, 2, 0, 1, 0],
        "hand-derived opening"
    );

    // The whole sequence matches the independent reference implementation.
    let reference = ref_sequence(12, GOLDEN_C, ref_ucb_select);
    assert_eq!(
        production, reference,
        "matches the independent UCB reference"
    );
}

/// The expected sequence catches three classic errors, each of which changes it, so
/// a subtly-wrong bandit could not pass `ucb_selection_matches_the_hand_derived_golden`.
#[test]
fn the_golden_bites_the_classic_ucb_errors() {
    let correct = production_sequence(12);

    // (1) Wrong sign on the exploration term (`− c·√…` instead of `+`): it never
    // re-explores the good-but-less-pulled arms, so the sequence differs.
    let wrong_sign = ref_sequence(12, GOLDEN_C, |counts, sums, c| {
        let total: u32 = counts.iter().sum();
        let ln_t = f64::from(total.max(1)).ln();
        let mut best = 0;
        let mut best_val = f64::NEG_INFINITY;
        for (i, (&n, &s)) in counts.iter().zip(sums).enumerate() {
            let ucb = if n == 0 {
                f64::INFINITY
            } else {
                let n = f64::from(n);
                s / n - c * (ln_t / n).sqrt() // BUG: minus
            };
            if ucb > best_val {
                best_val = ucb;
                best = i;
            }
        }
        best
    });
    assert_ne!(correct, wrong_sign, "wrong exploration sign must redden");

    // (2) Unpulled arms treated as mean 0 instead of `+∞`: the initialization is
    // wrong (arm 0's reward beats a 0-valued unpulled arm), so arms 1 and 2 are
    // not tried first.
    let wrong_init = ref_sequence(12, GOLDEN_C, |counts, sums, c| {
        let total: u32 = counts.iter().sum();
        let ln_t = f64::from(total.max(1)).ln();
        let mut best = 0;
        let mut best_val = f64::NEG_INFINITY;
        for (i, (&n, &s)) in counts.iter().zip(sums).enumerate() {
            let ucb = if n == 0 {
                0.0 // BUG: not +∞
            } else {
                let n = f64::from(n);
                s / n + c * (ln_t / n).sqrt()
            };
            if ucb > best_val {
                best_val = ucb;
                best = i;
            }
        }
        best
    });
    assert_ne!(
        correct, wrong_init,
        "wrong unpulled-arm handling must redden"
    );

    // (3) `ln(n_i)` instead of `ln(total)` in the exploration term.
    let wrong_log = ref_sequence(12, GOLDEN_C, |counts, sums, c| {
        let mut best = 0;
        let mut best_val = f64::NEG_INFINITY;
        for (i, (&n, &s)) in counts.iter().zip(sums).enumerate() {
            let ucb = if n == 0 {
                f64::INFINITY
            } else {
                let n = f64::from(n);
                s / n + c * (n.ln() / n).sqrt() // BUG: ln(n_i), not ln(total)
            };
            if ucb > best_val {
                best_val = ucb;
                best = i;
            }
        }
        best
    });
    assert_ne!(correct, wrong_log, "wrong log argument must redden");
}

// ---------------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------------

#[test]
fn suggestions_are_deterministic_across_two_runs() {
    assert_eq!(
        production_sequence(50),
        production_sequence(50),
        "the same reward stream yields identical suggestions"
    );
}

#[test]
fn pbt_lite_is_deterministic() {
    let run = || {
        let mut tuner = OnlineTuner::builder()
            .cluster("lr", &[3e-4, 1e-5, 1e-2])
            .policy(PbtLite::new(4))
            .build()
            .unwrap();
        let mut trace = Vec::new();
        for round in 0..40_u64 {
            let value = {
                let choice = tuner.suggest();
                choice.value_at(0).unwrap()
            };
            trace.push(value.to_bits());
            // A reward that improves then plateaus, driving both perturb branches.
            tuner.observe(f64::from(u32::try_from(round % 7).unwrap()));
        }
        trace
    };
    assert_eq!(run(), run(), "PBT-lite replays identically");
}

// ---------------------------------------------------------------------------
// The allocation-free hot path
// ---------------------------------------------------------------------------

/// The `suggest`/`observe` hot path allocates nothing after `build()`.
///
/// A counting global allocator is impossible here — the whole crate is
/// `#![forbid(unsafe_code)]` and `GlobalAlloc` requires `unsafe`. Instead this
/// proves the stronger, allocator-agnostic fact the hot path is really
/// about: **no internal buffer is ever reallocated**. Every heap buffer the hot
/// path writes (the choice buffer, each cluster's arm table and ring buffer, the
/// PBT knob table) keeps its exact address and capacity across 10 000 rounds — a
/// `Vec` that never reallocates never grew, `push`ed, `Box`ed or `format!`ed. The
/// module docs and code carry the rest (no such call exists on the path).
#[test]
fn the_hot_path_reallocates_nothing() {
    let mut mabc = OnlineTuner::builder()
        .cluster("lr", &[1e-4, 3e-4, 1e-3])
        .cluster("ent", &[0.0, 0.01, 0.02])
        .cluster("epochs", &[1.0, 4.0, 10.0])
        .policy(Mabc::new_with_ucb(16))
        .build()
        .unwrap();
    let mut pbt = OnlineTuner::builder()
        .cluster("lr", &[3e-4, 1e-5, 1e-2])
        .policy(PbtLite::new(4))
        .build()
        .unwrap();

    let mabc_before = mabc.buffer_fingerprint();
    let pbt_before = pbt.buffer_fingerprint();

    let mut sink = 0.0_f64;
    for round in 0..10_000_u64 {
        let (a, b) = {
            let choice = mabc.suggest();
            (
                choice.value_at(0).unwrap_or(0.0),
                choice.get("ent").unwrap_or(0.0),
            )
        };
        mabc.observe(a - b + f64::from(u32::try_from(round % 3).unwrap()));
        sink += a + b;

        let p = {
            let choice = pbt.suggest();
            choice.value_at(0).unwrap_or(0.0)
        };
        pbt.observe(p);
        sink += p;

        // The combined callback shape too.
        mabc.drive_round(|c, _rng| c.value_at(2).unwrap_or(0.0));
    }

    assert_eq!(
        mabc_before,
        mabc.buffer_fingerprint(),
        "the UCB hot path reallocated a buffer"
    );
    assert_eq!(
        pbt_before,
        pbt.buffer_fingerprint(),
        "the PBT-lite hot path reallocated a buffer"
    );
    assert!(
        sink.is_finite(),
        "keep the work observable so it is not elided"
    );
}

// ---------------------------------------------------------------------------
// The replayable-study path: snapshot / restore off the hot path
// ---------------------------------------------------------------------------

#[test]
fn snapshot_restore_round_trips_and_continues_identically() {
    let build = || {
        OnlineTuner::builder()
            .cluster("lr", &[1e-4, 3e-4, 1e-3])
            .cluster("ent", &[0.0, 0.01])
            .policy(Mabc::new_with_ucb(8))
            .flush_every(10)
            .build()
            .unwrap()
    };

    // Run a reference tuner for 25 rounds; along the way snapshot at round 10.
    let rewards: Vec<f64> = (0..25).map(|r| f64::from((r * 7) % 5) / 4.0).collect();
    let mut reference = build();
    let mut snapshot = None;
    let mut reference_tail = Vec::new();
    for (round, &reward) in rewards.iter().enumerate() {
        let value = {
            let choice = reference.suggest();
            choice.value_at(0).unwrap()
        };
        if round >= 10 {
            reference_tail.push(value.to_bits());
        }
        reference.observe(reward);
        if reference.is_flush_boundary() && snapshot.is_none() {
            assert_eq!(reference.rounds(), 10, "first flush boundary at round 10");
            snapshot = Some(reference.snapshot().unwrap());
        }
    }

    // A fresh tuner restored from the round-10 snapshot must replay the tail
    // (rounds 10..25) bit-identically.
    let mut restored = build();
    restored
        .restore(&snapshot.expect("a snapshot was taken"))
        .unwrap();
    assert_eq!(
        restored.rounds(),
        10,
        "restored to the snapshot's round count"
    );
    let mut restored_tail = Vec::new();
    for &reward in &rewards[10..] {
        let value = {
            let choice = restored.suggest();
            choice.value_at(0).unwrap()
        };
        restored_tail.push(value.to_bits());
        restored.observe(reward);
    }
    assert_eq!(
        reference_tail, restored_tail,
        "a restored tuner continues the run identically"
    );
}

#[test]
fn restore_compares_candidate_values_bit_for_bit() {
    // A restore adopts the snapshot's values, so even a signed zero names
    // another candidate.
    let signed = |zero: f64| {
        OnlineTuner::builder()
            .cluster("lr", &[zero, 1e-3])
            .policy(Mabc::new_with_ucb(8))
            .build()
            .unwrap()
    };
    let _ = signed(-0.0)
        .restore(&signed(0.0).snapshot().unwrap())
        .expect_err("a signed-zero candidate mismatch is refused");
    signed(-0.0)
        .restore(&signed(-0.0).snapshot().unwrap())
        .expect("the same signed zero restores");
}

#[test]
fn restore_refuses_a_mismatched_shape() {
    let mut tuner = OnlineTuner::builder()
        .cluster("lr", &[1e-4, 3e-4, 1e-3])
        .policy(Mabc::new_with_ucb(8))
        .build()
        .unwrap();
    let blob = tuner.snapshot().unwrap();

    // Different cluster name.
    let mut other = OnlineTuner::builder()
        .cluster("lr2", &[1e-4, 3e-4, 1e-3])
        .policy(Mabc::new_with_ucb(8))
        .build()
        .unwrap();
    let _ = other.restore(&blob).expect_err("name mismatch is refused");

    // Different policy.
    let mut pbt = OnlineTuner::builder()
        .cluster("lr", &[1e-4, 3e-4, 1e-3])
        .policy(PbtLite::new(4))
        .build()
        .unwrap();
    let _ = pbt.restore(&blob).expect_err("policy mismatch is refused");

    // Another producer or schema version is incompatible persisted state.
    let foreign = StateBlob::new("tpe", blob.version, blob.data.clone());
    let future = StateBlob::new(blob.kind.clone(), blob.version + 1, blob.data.clone());
    for wrong in [&foreign, &future] {
        assert!(
            matches!(
                tuner.restore(wrong),
                Err(error::Error::Incompatible { ref param, .. }) if param == "online snapshot"
            ),
            "wrong kind or version is incompatible"
        );
    }

    // Same names, policy, window and arm count, but other candidate values:
    // adopting the blob would silently swap the arms' values.
    let mut moved = OnlineTuner::builder()
        .cluster("lr", &[1e-4, 3e-4, 2e-3])
        .policy(Mabc::new_with_ucb(8))
        .build()
        .unwrap();
    for reward in [0.5, 0.25] {
        let _ = moved.suggest();
        moved.observe(reward);
    }
    let (engine, rounds, state) = (
        moved.engine.clone(),
        moved.rounds(),
        moved.snapshot().unwrap(),
    );
    let error = moved
        .restore(&blob)
        .expect_err("candidate value mismatch is refused");
    assert!(
        matches!(
            &error,
            error::Error::Storage(message) if message.contains("candidate values")
        ),
        "{error}"
    );
    assert_eq!(moved.engine, engine, "a refused restore keeps the engine");
    assert_eq!(moved.rounds(), rounds, "a refused restore keeps the rounds");
    assert_eq!(
        moved.snapshot().unwrap(),
        state,
        "and the whole tuner state"
    );

    // A restore adopts the snapshot's engine whole, so the policy settings
    // must match too: the Mabc exploration constant, and PBT-lite's factors and
    // per-cluster bounds.
    let mut explorer = OnlineTuner::builder()
        .cluster("lr", &[1e-4, 3e-4, 1e-3])
        .policy(Mabc::new_with_ucb(8).exploration(0.5))
        .build()
        .unwrap();
    let _ = explorer
        .restore(&blob)
        .expect_err("an exploration constant mismatch is refused");
    let pbt_tuner = |values: &[f64], policy: PbtLite| {
        OnlineTuner::builder()
            .cluster("lr", values)
            .policy(policy)
            .build()
            .unwrap()
    };
    let pbt_blob = pbt_tuner(&[1e-4, 3e-4, 1e-3], PbtLite::new(4))
        .snapshot()
        .unwrap();
    let _ = pbt_tuner(&[1e-4, 3e-4, 1e-3], PbtLite::new(4).factors(0.5, 2.0))
        .restore(&pbt_blob)
        .expect_err("a factor mismatch is refused");
    let _ = pbt_tuner(&[1e-5, 3e-4, 1e-3], PbtLite::new(4))
        .restore(&pbt_blob)
        .expect_err("a bound mismatch is refused");
    pbt_tuner(&[1e-4, 3e-4, 1e-3], PbtLite::new(4))
        .restore(&pbt_blob)
        .expect("the same PBT-lite policy restores");

    // Same shape restores fine (idempotent), leaving the tuner usable.
    tuner.restore(&blob).unwrap();
}

fn state_test_mabc() -> OnlineTuner {
    OnlineTuner::builder()
        .cluster("lr", &[1.0, 2.0])
        .policy(Mabc::new_with_ucb(2))
        .build()
        .unwrap()
}

#[test]
fn restore_rejects_mabc_arms_that_do_not_match_candidates_atomically() {
    let mut source = state_test_mabc();
    let _ = source.suggest();
    source.observe(4.0);
    let mut blob = source.snapshot().unwrap();
    blob.data["engine"]["Mabc"]["clusters"][0]["arms"] = serde_json::json!([]);

    let mut restored = state_test_mabc();
    let before = restored.snapshot().unwrap();
    assert!(matches!(
        restored.restore(&blob),
        Err(error::Error::Storage(_))
    ));
    assert_eq!(restored.snapshot().unwrap(), before);
}

#[test]
fn restore_rejects_mabc_ring_capacity_mismatch_atomically() {
    let source = state_test_mabc();
    let mut blob = source.snapshot().unwrap();
    blob.data["engine"]["Mabc"]["clusters"][0]["ring"]
        .as_array_mut()
        .unwrap()
        .pop();

    let mut restored = state_test_mabc();
    let before = restored.snapshot().unwrap();
    assert!(matches!(
        restored.restore(&blob),
        Err(error::Error::Storage(_))
    ));
    assert_eq!(restored.snapshot().unwrap(), before);
}

#[test]
fn restore_rejects_mabc_ring_head_outside_window_atomically() {
    let mut source = state_test_mabc();
    for reward in [1.0, 2.0] {
        let _ = source.suggest();
        source.observe(reward);
    }
    let mut blob = source.snapshot().unwrap();
    blob.data["engine"]["Mabc"]["clusters"][0]["ring_head"] = serde_json::json!(999);

    let mut restored = state_test_mabc();
    let before = restored.snapshot().unwrap();
    assert!(matches!(
        restored.restore(&blob),
        Err(error::Error::Storage(_))
    ));
    assert_eq!(restored.snapshot().unwrap(), before);
}

#[test]
fn restore_rejects_mabc_ring_arm_out_of_range_atomically() {
    let mut source = state_test_mabc();
    let _ = source.suggest();
    source.observe(1.0);
    let mut blob = source.snapshot().unwrap();
    blob.data["engine"]["Mabc"]["clusters"][0]["ring"][0][0] = serde_json::json!(2);

    let mut restored = state_test_mabc();
    let before = restored.snapshot().unwrap();
    assert!(matches!(
        restored.restore(&blob),
        Err(error::Error::Storage(_))
    ));
    assert_eq!(restored.snapshot().unwrap(), before);
}

#[test]
fn restore_rejects_mabc_arm_counts_that_disagree_with_ring_atomically() {
    let mut source = state_test_mabc();
    let _ = source.suggest();
    source.observe(1.0);
    let mut blob = source.snapshot().unwrap();
    blob.data["engine"]["Mabc"]["clusters"][0]["arms"][0]["win_count"] = serde_json::json!(0);

    let mut restored = state_test_mabc();
    let before = restored.snapshot().unwrap();
    assert!(matches!(
        restored.restore(&blob),
        Err(error::Error::Storage(_))
    ));
    assert_eq!(restored.snapshot().unwrap(), before);
}

#[test]
fn restore_accepts_valid_incremental_sum_rounding_after_eviction() {
    let build = || {
        OnlineTuner::builder()
            .cluster("lr", &[1.0])
            .policy(Mabc::new_with_ucb(2))
            .build()
            .unwrap()
    };
    let mut source = build();
    for reward in [1.0e16, 1.0, 1.0] {
        let _ = source.suggest();
        source.observe(reward);
    }

    let blob = source.snapshot().unwrap();
    let cluster = &blob.data["engine"]["Mabc"]["clusters"][0];
    assert_eq!(cluster["arms"][0]["win_sum"], 1.0);
    assert_eq!(cluster["ring"][0][1], 1.0);
    assert_eq!(cluster["ring"][1][1], 1.0);

    let mut restored = build();
    restored.restore(&blob).unwrap();
    assert_eq!(restored.snapshot().unwrap(), blob);
}

#[test]
fn restore_rejects_pbt_current_outside_bounds_atomically() {
    let build = || {
        OnlineTuner::builder()
            .cluster("lr", &[1.0, 2.0, 4.0])
            .policy(PbtLite::new(2))
            .build()
            .unwrap()
    };
    let mut blob = build().snapshot().unwrap();
    blob.data["engine"]["PbtLite"]["clusters"][0]["current"] = serde_json::json!(999.0);

    let mut restored = build();
    let before = restored.snapshot().unwrap();
    assert!(matches!(
        restored.restore(&blob),
        Err(error::Error::Storage(_))
    ));
    assert_eq!(restored.snapshot().unwrap(), before);
}

#[test]
fn restore_rejects_pbt_period_count_at_boundary_atomically() {
    let build = || {
        OnlineTuner::builder()
            .cluster("lr", &[1.0, 2.0, 4.0])
            .policy(PbtLite::new(2))
            .build()
            .unwrap()
    };
    let mut blob = build().snapshot().unwrap();
    blob.data["engine"]["PbtLite"]["period_count"] = serde_json::json!(2);

    let mut restored = build();
    let before = restored.snapshot().unwrap();
    assert!(matches!(
        restored.restore(&blob),
        Err(error::Error::Storage(_))
    ));
    assert_eq!(restored.snapshot().unwrap(), before);
}

/// A finite snapshot encodes byte-identically to plain `serde_json` (the
/// non-finite refusal changes no finite blob). The text is pinned from the
/// encoder as it was before that refusal existed.
#[test]
fn a_finite_snapshot_encodes_byte_identically() {
    let mut tuner = OnlineTuner::builder()
        .cluster("lr", &[1e-4, 3e-4])
        .policy(Mabc::new_with_ucb(2))
        .seed(7)
        .flush_every(3)
        .build()
        .unwrap();
    for reward in [0.5, -0.25, 0.1 + 0.2] {
        let _ = tuner.suggest();
        tuner.observe(reward);
    }
    let blob = tuner.snapshot().unwrap();
    let state = super::tuner::OnlineState {
        direction: tuner.direction,
        rounds: tuner.rounds,
        seed: tuner.seed,
        flush_interval: tuner.flush_interval,
        names: tuner.names.clone(),
        engine: tuner.engine.clone(),
    };
    assert_eq!(blob.data, serde_json::to_value(&state).unwrap());
    assert_eq!(
        serde_json::to_string(&blob.data).unwrap(),
        r#"{"direction":"Maximize","engine":{"Mabc":{"c":1.4142135623730951,"clusters":[{"active":0,"arms":[{"win_count":1,"win_sum":0.30000000000000004},{"win_count":1,"win_sum":-0.25}],"ring":[[0,0.30000000000000004],[1,-0.25]],"ring_head":1,"ring_len":2,"values":[0.0001,0.0003]}],"window":2}},"flush_interval":3,"names":["lr"],"rounds":3,"seed":7}"#
    );
}

/// A non-finite return is refused at snapshot time with the JSON Pointer of the
/// first non-finite float, instead of writing a `null` that
/// [`restore`](OnlineTuner::restore) would reject. Once the return has left the
/// window the snapshot is finite again and round-trips.
#[test]
fn snapshot_refuses_a_non_finite_return_naming_its_pointer() {
    let build = || {
        OnlineTuner::builder()
            .cluster("lr", &[1e-4, 3e-4])
            .policy(Mabc::new_with_ucb(2))
            .build()
            .unwrap()
    };
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut tuner = build();
        let _ = tuner.suggest();
        tuner.observe(invalid);
        let error = tuner
            .snapshot()
            .expect_err("a non-finite windowed sum is refused");
        assert!(
            matches!(
                &error,
                error::Error::Storage(message) if message
                    == "state serialization (atune.online, v1): non-finite float at \
                        /engine/Mabc/clusters/0/arms/0/win_sum; persist it through SafeF64"
            ),
            "{invalid}: {error}"
        );

        // Two finite rounds push the invalid return out of the two-round window.
        for reward in [0.5, 0.25] {
            let _ = tuner.suggest();
            tuner.observe(reward);
        }
        let blob = tuner.snapshot().expect("the invalid return has aged out");
        let mut restored = build();
        restored.restore(&blob).unwrap();
        assert_eq!(restored.engine, tuner.engine, "{invalid}: exact round-trip");
        assert_eq!(restored.rounds(), 3);
    }

    // PbtLite carries it in the open period's running sum until the period
    // closes.
    let mut pbt = OnlineTuner::builder()
        .cluster("lr", &[1e-3, 1e-4, 1e-2])
        .policy(PbtLite::new(2))
        .build()
        .unwrap();
    let _ = pbt.suggest();
    pbt.observe(f64::NAN);
    let error = pbt
        .snapshot()
        .expect_err("a non-finite period sum is refused");
    assert!(
        matches!(
            &error,
            error::Error::Storage(message)
                if message.ends_with("non-finite float at /engine/PbtLite/period_sum; persist it through SafeF64")
        ),
        "{error}"
    );
}

/// The `PbtLite` engine round-trips as well: a tuner restored mid-period
/// continues bit-identically (one round-trip test per state-bearing type).
#[test]
fn pbt_lite_snapshot_restore_round_trips_and_continues_identically() {
    let build = || {
        OnlineTuner::builder()
            .cluster("lr", &[1e-3, 1e-4, 1e-2])
            .cluster("clip", &[0.2, 0.1, 0.4])
            .policy(PbtLite::new(3))
            .direction(Direction::Minimize)
            .build()
            .unwrap()
    };
    let bits = |tuner: &mut OnlineTuner| -> Vec<u64> {
        tuner
            .suggest()
            .iter()
            .map(|(_, value)| value.to_bits())
            .collect()
    };
    let rewards: Vec<f64> = (0..20).map(|r| f64::from((r * 5) % 7) / 3.0).collect();
    let mut reference = build();
    let mut snapshot = None;
    let mut reference_tail = Vec::new();
    for (round, &reward) in rewards.iter().enumerate() {
        if round == 7 {
            // Mid-period: one of the period's three returns is in.
            snapshot = Some(reference.snapshot().unwrap());
        }
        let values = bits(&mut reference);
        if round >= 7 {
            reference_tail.push(values);
        }
        reference.observe(reward);
    }

    let mut restored = build();
    restored
        .restore(&snapshot.expect("a snapshot was taken"))
        .unwrap();
    assert_eq!(restored.rounds(), 7);
    let mut restored_tail = Vec::new();
    for &reward in &rewards[7..] {
        restored_tail.push(bits(&mut restored));
        restored.observe(reward);
    }
    assert_eq!(restored_tail, reference_tail, "the restored run continues");
    assert_eq!(
        restored.engine, reference.engine,
        "and ends in the same state"
    );
}

// ---------------------------------------------------------------------------
// Builder validation and the callback shape
// ---------------------------------------------------------------------------

#[test]
fn builder_rejects_malformed_configurations() {
    let _ = OnlineTuner::builder()
        .policy(Mabc::new_with_ucb(8))
        .build()
        .expect_err("no clusters");
    let _ = OnlineTuner::builder()
        .cluster("x", &[])
        .build()
        .expect_err("empty value set");
    let _ = OnlineTuner::builder()
        .cluster("x", &[1.0])
        .cluster("x", &[2.0])
        .build()
        .expect_err("duplicate cluster name");
    let _ = OnlineTuner::builder()
        .cluster("x", &[1.0, f64::NAN])
        .build()
        .expect_err("non-finite value");
    let _ = OnlineTuner::builder()
        .cluster("x", &[1.0])
        .policy(Mabc::new_with_ucb(0))
        .build()
        .expect_err("zero window");
    let _ = OnlineTuner::builder()
        .cluster("x", &[1.0])
        .policy(PbtLite::new(0))
        .build()
        .expect_err("zero period");
    // A valid minimal build works, and an unset policy defaults to Mabc.
    let tuner = OnlineTuner::builder()
        .cluster("x", &[1.0, 2.0])
        .build()
        .unwrap();
    assert_eq!(tuner.clusters(), 1);
    assert_eq!(tuner.direction(), Direction::Maximize);
}

#[test]
fn mabc_builder_checks_window_and_exploration_boundaries() {
    let build_window = |window| {
        OnlineTuner::builder()
            .cluster("x", &[1.0])
            .policy(Mabc::new_with_ucb(window))
            .build()
    };

    let _ = build_window(0).expect_err("a zero window is invalid");
    let _ = build_window(MAX_WINDOW + 1).expect_err("a window above the limit is invalid");
    let _ = build_window(1).expect("the smallest positive window is valid");
    let _ = build_window(MAX_WINDOW).expect("the maximum window is valid");

    let build_exploration = |exploration| {
        OnlineTuner::builder()
            .cluster("x", &[1.0])
            .policy(Mabc::new_with_ucb(1).exploration(exploration))
            .build()
    };

    for exploration in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -f64::EPSILON] {
        let _ = build_exploration(exploration)
            .expect_err("exploration must be finite and non-negative");
    }
    let _ = build_exploration(0.0).expect("zero exploration is valid");
    let _ = build_exploration(1.0).expect("positive finite exploration is valid");
}

#[test]
fn pbt_lite_builder_requires_positive_finite_factors() {
    let build = |down, up| {
        OnlineTuner::builder()
            .cluster("x", &[1.0, 2.0])
            .policy(PbtLite::new(2).factors(down, up))
            .build()
    };

    for invalid in [
        0.0,
        -f64::EPSILON,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let _ = build(invalid, 1.2).expect_err("down factor must be positive and finite");
        let _ = build(0.8, invalid).expect_err("up factor must be positive and finite");
    }
    let _ = build(1.0, 1.0).expect("unit factors are positive and finite");
    let _ = build(1.5, 0.5).expect("any positive finite factors are allowed");
}

#[test]
fn drive_round_equals_manual_suggest_observe() {
    let rewards = [0.3_f64, 0.9, 0.1, 0.7, 0.5, 0.8];

    let mut manual = OnlineTuner::builder()
        .cluster("x", &[10.0, 20.0, 30.0])
        .policy(Mabc::new_with_ucb(8))
        .build()
        .unwrap();
    let mut driven = OnlineTuner::builder()
        .cluster("x", &[10.0, 20.0, 30.0])
        .policy(Mabc::new_with_ucb(8))
        .build()
        .unwrap();

    for (round, &reward) in rewards.iter().enumerate() {
        let manual_value = {
            let choice = manual.suggest();
            choice.value_at(0).unwrap()
        };
        manual.observe(reward);

        let mut driven_value = 0.0;
        driven.drive_round(|choice, _rng| {
            driven_value = choice.value_at(0).unwrap();
            reward
        });
        assert_eq!(
            manual_value, driven_value,
            "round {round} chose the same value"
        );
    }
    assert_eq!(manual.rounds(), driven.rounds());
}

#[test]
fn online_callback_rng_is_golden_and_stable_by_seed_and_round() {
    let mut tuner = OnlineTuner::builder()
        .cluster("x", &[1.0])
        .seed(42)
        .build()
        .unwrap();
    let mut draws = Vec::new();
    for _ in 0..3 {
        tuner.drive_round(|_, rng| {
            draws.push([rng.random::<u64>(), rng.random::<u64>()]);
            0.0
        });
    }
    let actual: Vec<Vec<String>> = draws
        .iter()
        .map(|round| round.iter().map(|draw| format!("{draw:016x}")).collect())
        .collect();
    let fixture: Vec<Vec<String>> =
        serde_json::from_str(include_str!("../../tests/fixtures/online-rng-v1.json")).unwrap();
    assert_eq!(actual, fixture, "Oniro online-RNG contract expected output");

    let trace = |seed| {
        let mut tuner = OnlineTuner::builder()
            .cluster("x", &[1.0])
            .seed(seed)
            .build()
            .unwrap();
        let mut trace = Vec::new();
        for _ in 0..4 {
            tuner.drive_round(|_, rng| {
                trace.push(rng.random::<u64>());
                0.0
            });
        }
        trace
    };
    assert_eq!(trace(42), trace(42), "same seed replays callback draws");
    assert_ne!(trace(42), trace(43), "base seed selects another stream");
    assert_ne!(
        trace(42)[..3],
        trace(42)[1..],
        "rounds use distinct streams"
    );

    let second_round_draw = |first_round_draws| {
        let mut tuner = OnlineTuner::builder()
            .cluster("x", &[1.0])
            .seed(99)
            .build()
            .unwrap();
        tuner.drive_round(|_, rng| {
            for _ in 0..first_round_draws {
                let _ = rng.random::<u64>();
            }
            0.0
        });
        let mut draw = 0;
        tuner.drive_round(|_, rng| {
            draw = rng.random::<u64>();
            0.0
        });
        draw
    };
    assert_eq!(
        second_round_draw(1),
        second_round_draw(7),
        "one round's draw count cannot shift the next round's stream"
    );
}

#[test]
fn callback_rng_snapshot_restore_replays_the_next_round() {
    let build = || {
        OnlineTuner::builder()
            .cluster("x", &[1.0, 2.0])
            .seed(0x1234_5678_9abc_def0)
            .policy(Mabc::new_with_ucb(8))
            .build()
            .unwrap()
    };
    let mut reference = build();
    for _ in 0..5 {
        reference.drive_round(|_, rng| {
            let _ = rng.random::<u64>();
            0.5
        });
    }
    let snapshot = reference.snapshot().unwrap();
    let mut expected = 0;
    reference.drive_round(|_, rng| {
        expected = rng.random::<u64>();
        0.5
    });

    let mut restored = OnlineTuner::builder()
        .cluster("x", &[1.0, 2.0])
        .seed(123)
        .policy(Mabc::new_with_ucb(8))
        .build()
        .unwrap();
    restored.restore(&snapshot).unwrap();
    let mut actual = 0;
    restored.drive_round(|_, rng| {
        actual = rng.random::<u64>();
        0.5
    });
    assert_eq!(actual, expected, "restored callback stream resumes exactly");
}

#[test]
fn callback_rng_restore_defaults_missing_snapshot_seed_to_zero() {
    let build = |seed| {
        OnlineTuner::builder()
            .cluster("x", &[1.0, 2.0])
            .seed(seed)
            .policy(Mabc::new_with_ucb(8))
            .build()
            .unwrap()
    };
    let mut old = build(7);
    old.drive_round(|_, _rng| 0.5);
    let mut snapshot = old.snapshot().unwrap();
    snapshot.data.as_object_mut().unwrap().remove("seed");

    let mut restored = build(99);
    restored.restore(&snapshot).unwrap();
    let mut default_seed = build(0);
    default_seed.drive_round(|_, _rng| 0.5);
    let mut actual = 0;
    let mut expected = 0;
    restored.drive_round(|_, rng| {
        actual = rng.random::<u64>();
        0.5
    });
    default_seed.drive_round(|_, rng| {
        expected = rng.random::<u64>();
        0.5
    });
    assert_eq!(actual, expected, "older snapshots use seed zero");
}

/// A `PbtLite` cluster seeded at exactly `0.0` (its first value) is rejected at
/// `build()` — multiplicative perturbation cannot move a zero knob, so it would
/// silently freeze; the natural ascending ordering of an entropy/weight-decay
/// knob (`[0.0, …]`) hits this. A non-zero start (even on a range that includes
/// 0) is accepted and actually moves.
#[test]
fn pbt_lite_rejects_a_zero_start() {
    // Starts at 0.0 → a clear error, not a silently dead knob.
    let frozen = OnlineTuner::builder()
        .cluster("ent", &[0.0, 0.01, 0.02])
        .policy(PbtLite::new(4))
        .build();
    let _ =
        frozen.expect_err("a PbtLite knob starting at 0.0 must be refused, not silently frozen");

    // A NON-zero start on a range that includes 0 is fine (it drifts within one
    // sign) — this is exactly what the ablation bench uses.
    OnlineTuner::builder()
        .cluster("x", &[0.5, 0.0, 1.0])
        .policy(PbtLite::new(4))
        .build()
        .unwrap();

    // A strictly-positive range builds and the knob actually explores.
    let mut ok = OnlineTuner::builder()
        .cluster("ent", &[0.01, 0.02, 0.04])
        .policy(PbtLite::new(2))
        .build()
        .unwrap();
    let mut seen = BTreeSet::new();
    for round in 0..40 {
        let value = ok.suggest().value_at(0).unwrap();
        seen.insert(value.to_bits());
        ok.observe(if round % 2 == 0 { 1.0 } else { 0.0 });
    }
    assert!(
        seen.len() > 1,
        "a strictly-positive PbtLite knob must move, saw {} distinct values",
        seen.len()
    );
}

#[test]
fn round_rng_is_the_stream_drive_round_hands_its_callback() {
    let build = || {
        OnlineTuner::builder()
            .cluster("x", &[1.0])
            .seed(7)
            .build()
            .unwrap()
    };
    let (mut driven, mut manual) = (build(), build());
    for _ in 0..3 {
        let mut seen = 0;
        driven.drive_round(|_, rng| {
            seen = rng.random::<u64>();
            0.0
        });
        let expected = manual.round_rng().random::<u64>();
        let _ = manual.suggest();
        manual.observe(0.0);
        assert_eq!(seen, expected);
    }
}
