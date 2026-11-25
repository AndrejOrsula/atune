//! Wire protocol tests.
#![allow(clippy::float_cmp, reason = "tests compare exact values")]

use super::representation::{FRAME_RESERVE, MIN_PAGE_BYTES};
use super::{
    ATOMIC_IMPORT_UNKNOWN_PREFIX, AtomicImportResponseEnvelope, AtomicImportV1Response,
    BACKPRESSURE_PREFIX, ChunkWork, ClientHello, ClientRole, DEFAULT_PAGE_BYTES, FrozenTrialRepr,
    LIFECYCLE_VERSION, LifecycleChoicesRepr, LifecycleOperationId, LifecycleOutboxCursorRepr,
    LifecycleOutboxKeyRepr, LifecycleOutboxPageItemRepr, LifecycleOutboxPageRepr,
    LifecycleOutboxPageRequestRepr, LifecycleResponseEnvelope, LifecycleV1Response,
    MAX_FRAME_BYTES, OUTCOME_UNCERTAIN_PREFIX, PageLimit, ParamValueRepr, Payload, Request,
    RequestEnvelope, RequestEnvelopeRef, ResponseEnvelope, ResponseEnvelopeRef, ServerHello,
    WIRE_VERSION, WireError, WireF64, WireResult,
};
use atune_core::error::Error;
use atune_core::id::{StudyId, TrialId, TrialNumber, WorkerId};
use atune_core::seed_protocol::ReplicateResult;
use atune_core::space::{CatChoices, Distribution, ParamValue};
use atune_core::storage::{
    FinalizationIntent, ImportBatchResult, ImportTrialOutcome, OutboxCursor, OutboxKey,
    OutboxPageItem, OutboxPageRequest, OutboxPhase, OutboxRecord, SyncPage, TerminalOutcome,
};
use atune_core::trial::{FrozenTrial, Intermediate, TrialDelta, TrialState};
use atune_core::{UserAttrs, storage};
use std::io::Cursor;
use std::sync::mpsc;
use std::{io, thread};

/// A trial with `reports` intermediate values, the only dimension a study's
/// history — rather than its shape — can grow without bound.
fn dense_trial(id: u64, reports: u64) -> FrozenTrial {
    let mut trial = FrozenTrial::new(TrialId::new(id), TrialNumber::new(id), StudyId::new(1), 0);
    // The step carries the ordering the tests check; the value only has to
    // exist, so it stays a constant rather than a lossy cast of the step.
    trial.intermediates = (0..reports)
        .map(|step| Intermediate {
            step,
            values: vec![0.5],
        })
        .collect();
    trial
}

#[test]
fn encoded_len_measures_without_allocating_the_payload() {
    let trial = FrozenTrialRepr::from(dense_trial(1, 64));
    assert_eq!(
        super::representation::encoded_len(&trial).unwrap(),
        serde_json::to_vec(&trial).unwrap().len()
    );
}

#[test]
fn a_trial_denser_than_one_page_is_split_and_reassembles_whole() {
    const REPORTS: u64 = 500;
    let limit = PageLimit {
        max_intermediates: 32,
        ..PageLimit::default()
    };

    let trial = dense_trial(1, REPORTS);
    let mut collected: Vec<(u64, Vec<WireF64>)> = Vec::new();
    let mut from = 0;
    loop {
        let (chunk, _) = super::representation::chunk_trial(&trial, from, limit, MIN_PAGE_BYTES)
            .expect("chunking must succeed");
        assert_eq!(chunk.total, REPORTS);
        assert_eq!(chunk.from, from);
        assert!(chunk.len() <= 32, "a chunk must honour its bound");
        let complete = chunk.is_complete();
        from = chunk.next_from();
        let (_, window) = chunk.split();
        collected.extend(window);
        if complete {
            break;
        }
    }

    assert_eq!(collected.len() as u64, REPORTS);
    assert!(
        collected
            .iter()
            .enumerate()
            .all(|(index, (step, _))| *step == index as u64),
        "the windows must concatenate in report order"
    );
}

#[test]
fn indexed_continuation_scans_only_the_emitted_window() {
    let trial = dense_trial(1, 10_000);
    let limit = PageLimit {
        max_intermediates: 2,
        ..PageLimit::default()
    };
    let mut work = ChunkWork::default();
    let (chunk, _) = super::representation::chunk_trial_with_work(
        &trial,
        9_000,
        limit,
        MIN_PAGE_BYTES,
        &mut work,
    )
    .expect("the indexed window fits");
    assert_eq!(chunk.from, 9_000);
    assert_eq!(chunk.len(), 2);
    assert_eq!(work.report_rows_cloned, 2);
    assert!(
        work.report_rows_scanned <= 3,
        "continuation work must not rescan the 9,000-row prefix: {work:?}"
    );
    assert_eq!(work.trial_heads_cloned, 1);
}

#[test]
fn full_trial_sizing_matches_the_wire_representation_without_report_cloning() {
    let trial = dense_trial(1, 33);
    let expected =
        super::representation::encoded_len(&FrozenTrialRepr::from(trial.clone())).unwrap();
    assert_eq!(
        super::representation::encoded_len_frozen_trial(&trial).unwrap(),
        expected
    );
}

#[test]
fn full_trial_and_delta_sizing_match_the_wire_for_short_report_histories() {
    for reports in 0..=3 {
        let trial = dense_trial(1, reports);
        assert_eq!(
            super::representation::encoded_len_frozen_trial(&trial).unwrap(),
            super::representation::encoded_len(&FrozenTrialRepr::from(trial.clone())).unwrap(),
            "trial sizing with {reports} reports"
        );
        let delta = TrialDelta::new(7, trial);
        let expected = super::representation::encoded_len(
            &super::conversions::TrialDeltaRepr::from(delta.clone()),
        )
        .unwrap();
        assert_eq!(
            super::representation::encoded_len_trial_delta(&delta).unwrap(),
            expected,
            "delta sizing with {reports} reports"
        );
    }
}

#[test]
fn multi_page_trial_head_identity_preserves_nonfinite_and_signed_zero_bits() {
    let mut trial = dense_trial(1, 97);
    trial.values = Some(vec![f64::NAN, -0.0, f64::INFINITY]);
    trial.constraints = vec![f64::NAN, -0.0, f64::NEG_INFINITY];
    trial.params.insert("float", ParamValue::F64(f64::NAN));
    trial.distributions.insert(
        "float".to_owned(),
        Distribution::try_new_with_float(-0.0, 1.0).expect("finite distribution bounds"),
    );
    let mut replicate = ReplicateResult::new(0, 7, vec![f64::NAN, -0.0]);
    replicate.intermediates = vec![Intermediate {
        step: 1,
        values: vec![f64::INFINITY, -0.0],
    }];
    replicate.constraints = vec![f64::NEG_INFINITY, f64::NAN];
    trial.replicates = vec![replicate];

    let limit = PageLimit {
        max_intermediates: 7,
        ..PageLimit::default()
    };
    let mut from = 0;
    let mut head: Option<FrozenTrialRepr> = None;
    let mut pages = 0;
    loop {
        let (chunk, _) = super::representation::chunk_trial(&trial, from, limit, MIN_PAGE_BYTES)
            .expect("the nonfinite trial must split into bounded pages");
        let (page_head, _) = chunk.clone().split();
        if let Some(expected) = &head {
            assert!(
                expected.same_head(&page_head),
                "all continuation pages must carry the same exact float-bit head"
            );
        } else {
            head = Some(page_head);
        }
        pages += 1;
        if chunk.is_complete() {
            break;
        }
        from = chunk.next_from();
    }
    assert!(
        pages > 1,
        "the regression must exercise a real multi-page walk"
    );

    let mut signed_zero = head.clone().expect("first page head");
    signed_zero.values.as_mut().expect("values")[1] = WireF64(0.0);
    assert!(
        !head
            .as_ref()
            .expect("first page head")
            .same_head(&signed_zero),
        "continuation identity must distinguish -0.0 from +0.0"
    );
    let mut nan = head.expect("first page head");
    nan.params
        .insert("float".to_owned(), ParamValueRepr::F64(WireF64(f64::NAN)));
    let same_nan = nan.clone();
    assert!(
        nan.same_head(&same_nan),
        "the exact same NaN bits must compare equal to itself"
    );
}

/// Continuation identity compares every replicate report: a page head whose
/// replicate reports differ in step, in value bits, or in count is a
/// different head.
#[test]
fn multi_page_trial_head_identity_compares_every_replicate_report() {
    let mut trial = dense_trial(1, 0);
    let mut replicate = ReplicateResult::new(0, 7, vec![0.5]);
    replicate.intermediates = vec![
        Intermediate {
            step: 1,
            values: vec![0.25, -0.0],
        },
        Intermediate {
            step: 2,
            values: vec![0.5, 1.0],
        },
    ];
    trial.replicates = vec![replicate];
    let head = FrozenTrialRepr::from(trial);
    assert!(head.same_head(&head.clone()));

    let changed = |change: fn(&mut Vec<Intermediate>)| {
        let mut other = head.clone();
        change(&mut other.replicates[0].intermediates);
        other
    };
    let differs = [
        ("a later step", changed(|reports| reports[1].step = 3)),
        (
            "a signed zero",
            changed(|reports| reports[0].values[1] = 0.0),
        ),
        ("a missing report", changed(|reports| reports.truncate(1))),
        (
            "an extra report",
            changed(|reports| {
                reports.push(Intermediate {
                    step: 3,
                    values: vec![0.75, 1.0],
                });
            }),
        ),
    ];
    for (what, other) in differs {
        assert!(!head.same_head(&other), "{what} must change the head");
        assert!(!other.same_head(&head), "{what} must change the head");
    }
}

#[test]
fn trial_head_identity_rejects_changed_trial_identity_and_metadata() {
    let mut trial = dense_trial(1, 0);
    trial.state = TrialState::Complete;
    trial.finished_at_millis = Some(10);
    trial.heartbeat_millis = Some(8);
    trial.retries = 2;
    trial.error = Some("failure detail".to_owned());
    trial.worker = Some(WorkerId::new(3));
    trial.parent = Some(TrialId::new(4));
    let head = FrozenTrialRepr::from(trial);
    assert!(head.same_head(&head.clone()));

    let mut changed = head.clone();
    changed.number = TrialNumber::new(2);
    assert!(
        !head.same_head(&changed),
        "trial number is part of identity"
    );
    let mut changed = head.clone();
    changed.study = StudyId::new(2);
    assert!(!head.same_head(&changed), "study is part of identity");
    let mut changed = head.clone();
    changed.state = TrialState::Failed;
    assert!(!head.same_head(&changed), "state is part of identity");

    let mut changed = head.clone();
    changed.finished_at_millis = Some(11);
    assert!(
        !head.same_head(&changed),
        "finish time is immutable metadata"
    );
    let mut changed = head.clone();
    changed.heartbeat_millis = Some(9);
    assert!(!head.same_head(&changed), "heartbeat is immutable metadata");
    let mut changed = head.clone();
    changed.retries = 3;
    assert!(
        !head.same_head(&changed),
        "retry count is immutable metadata"
    );
    let mut changed = head.clone();
    changed.error = Some("different failure".to_owned());
    assert!(!head.same_head(&changed), "error is immutable metadata");
    let mut changed = head.clone();
    changed.worker = Some(WorkerId::new(5));
    assert!(!head.same_head(&changed), "worker is immutable metadata");
    let mut changed = head.clone();
    changed.parent = Some(TrialId::new(6));
    assert!(!head.same_head(&changed), "parent is immutable metadata");
}

#[test]
fn trial_head_identity_compares_distribution_variants_and_float_bits() {
    let mut trial = dense_trial(1, 0);
    trial.distributions.insert(
        "float".to_owned(),
        Distribution::try_new_with_float(0.0, 1.0).expect("valid float bounds"),
    );
    trial.distributions.insert(
        "int".to_owned(),
        Distribution::try_new_with_int(1, 5).expect("valid int bounds"),
    );
    trial.distributions.insert(
        "cat".to_owned(),
        Distribution::Cat {
            choices: CatChoices::try_from(vec!["a".to_owned(), "b".to_owned()])
                .expect("valid categorical choices"),
        },
    );
    trial
        .distributions
        .insert("bool".to_owned(), Distribution::Bool);
    let head = FrozenTrialRepr::from(trial);
    assert!(head.same_head(&head.clone()));

    let mut changed = head.clone();
    changed.distributions.insert(
        "float".to_owned(),
        Distribution::try_new_with_float(-0.0, 1.0).expect("valid float bounds"),
    );
    assert!(
        !head.same_head(&changed),
        "float lower-bound bits are significant"
    );
    let mut changed = head.clone();
    changed.distributions.insert(
        "float".to_owned(),
        Distribution::try_new_with_float(0.0, 2.0).expect("valid float bounds"),
    );
    assert!(
        !head.same_head(&changed),
        "float upper bound is significant"
    );
    let mut changed = head.clone();
    changed.distributions.insert(
        "float".to_owned(),
        Distribution::try_new_with_log_float(0.5, 1.0).expect("valid log float bounds"),
    );
    assert!(!head.same_head(&changed), "float scale is significant");
    let mut changed = head.clone();
    changed.distributions.insert(
        "float".to_owned(),
        Distribution::try_new_with_stepped_float(0.5, 1.0, 0.25)
            .expect("valid stepped float bounds"),
    );
    assert!(!head.same_head(&changed), "float step is significant");

    let stepped = Distribution::try_new_with_stepped_float(0.0, 1.0, 0.25)
        .expect("valid stepped float bounds");
    let mut stepped_trial = dense_trial(1, 0);
    stepped_trial
        .distributions
        .insert("float".to_owned(), stepped);
    let stepped_head = FrozenTrialRepr::from(stepped_trial);
    assert!(stepped_head.same_head(&stepped_head.clone()));
    let mut changed = stepped_head.clone();
    changed.distributions.insert(
        "float".to_owned(),
        Distribution::try_new_with_stepped_float(0.0, 1.0, 0.5)
            .expect("valid stepped float bounds"),
    );
    assert!(
        !stepped_head.same_head(&changed),
        "step bits are significant"
    );

    let mut changed = head.clone();
    changed.distributions.insert(
        "int".to_owned(),
        Distribution::try_new_with_int(1, 6).expect("valid int bounds"),
    );
    assert!(!head.same_head(&changed), "integer bounds are significant");
    let mut changed = head.clone();
    changed.distributions.insert(
        "cat".to_owned(),
        Distribution::Cat {
            choices: CatChoices::try_from(vec!["a".to_owned(), "c".to_owned()])
                .expect("valid categorical choices"),
        },
    );
    assert!(
        !head.same_head(&changed),
        "categorical choices are significant"
    );
    let mut changed = head.clone();
    changed.distributions.insert(
        "bool".to_owned(),
        Distribution::try_new_with_int(0, 1).expect("valid int bounds"),
    );
    assert!(
        !head.same_head(&changed),
        "distribution variants are significant"
    );
}

#[test]
fn trial_head_identity_distinguishes_missing_float_step_from_present_step() {
    let mut unstepped_trial = dense_trial(1, 0);
    unstepped_trial.distributions.insert(
        "float".to_owned(),
        Distribution::Float {
            low: 0.0,
            high: 1.0,
            log: false,
            step: None,
        },
    );
    let unstepped = FrozenTrialRepr::from(unstepped_trial);

    let mut stepped_trial = dense_trial(1, 0);
    stepped_trial.distributions.insert(
        "float".to_owned(),
        Distribution::Float {
            low: 0.0,
            high: 1.0,
            log: false,
            step: Some(0.25),
        },
    );
    let stepped = FrozenTrialRepr::from(stepped_trial);

    assert!(!unstepped.same_head(&stepped));
    assert!(!stepped.same_head(&unstepped));
}

#[test]
fn a_single_report_over_the_page_budget_is_rejected_before_emission() {
    let mut trial = dense_trial(1, 0);
    trial.intermediates = vec![Intermediate {
        step: 0,
        values: vec![0.5; 20_000],
    }];
    let error = super::representation::chunk_trial(&trial, 0, PageLimit::default(), MIN_PAGE_BYTES)
        .expect_err("a report larger than one page must fail closed");
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(error.to_string().contains("page budget"), "{error}");
}

#[test]
fn a_trial_head_over_the_page_budget_is_rejected_before_emission() {
    let mut trial = dense_trial(1, 0);
    trial.user_attrs.insert(
        "large".to_owned(),
        serde_json::Value::String("x".repeat(MIN_PAGE_BYTES)),
    );
    let error = super::representation::chunk_trial(&trial, 0, PageLimit::default(), MIN_PAGE_BYTES)
        .expect_err("a trial head larger than one page must fail closed");
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(error.to_string().contains("page budget"), "{error}");
}

#[test]
fn a_sync_page_over_budget_drops_a_delta_instead_of_covering_it() {
    // Two trials, each far past a minimum page: the second cannot fit, so
    // it must be left *behind the cursor* rather than silently skipped.
    let page = SyncPage {
        deltas: vec![
            TrialDelta::new(10, dense_trial(1, 20_000)),
            TrialDelta::new(20, dense_trial(2, 20_000)),
        ],
        cursor: storage::Cursor::new(20),
        more: false,
    };
    let payload = super::representation::chunk_sync_page(
        page,
        PageLimit {
            max_bytes: 0,
            ..PageLimit::default()
        },
    )
    .expect("chunking must succeed");

    let Payload::Sync {
        deltas,
        cursor,
        more,
        ..
    } = payload
    else {
        panic!("expected a sync payload");
    };
    assert_eq!(deltas.len(), 1, "the second delta must not be transmitted");
    assert!(more, "the reader must be told to come back");
    assert_eq!(
        cursor.get(),
        10,
        "the cursor must stay behind the delta that was dropped"
    );
}

#[test]
fn an_untruncated_sync_page_keeps_the_backend_cursor() {
    let page = SyncPage {
        deltas: vec![TrialDelta::new(7, dense_trial(1, 4))],
        cursor: storage::Cursor::new(9),
        more: false,
    };
    let payload = super::representation::chunk_sync_page(page, PageLimit::default())
        .expect("chunking must succeed");
    let Payload::Sync { cursor, more, .. } = payload else {
        panic!("expected a sync payload");
    };
    assert!(!more);
    assert_eq!(cursor.get(), 9, "nothing was dropped, so the head stands");
}

/// The encoded response stays within the requested budget plus the stated
/// framing reserve, independent of the study behind it.
///
/// What this proves, exactly: the wire accounting path bounds the encoded
/// frame (`encode_frame` serializes once into one `Vec`; every size decision
/// before it goes through [`encoded_len`], which writes into a counter and
/// allocates nothing). It does **not** claim a strict process-memory bound:
/// backend materialization, serde/container allocations, allocator
/// overhead, and framing reserve remain outside this accounting.
///
/// The stated overhead is [`FRAME_RESERVE`] (1 MiB): the payload's own
/// envelope — the `WireResult`/`Payload` tags, the cursor, the `more` flag,
/// and one `TrialDeltaChunkRepr` wrapper plus trial head per delta — sits
/// outside the byte budget the chunker spends on reports. The assertion
/// below is against `budget + FRAME_RESERVE`, and the printed slack shows
/// how much of that reserve any of these cases actually needs.
#[test]
fn a_paged_response_stays_within_encoded_budget_plus_stated_overhead() {
    // Far more history than any budget here can carry: 64 trials of 20k
    // reports encode to tens of megabytes unpaged.
    let whole: Vec<TrialDelta> = (1..=64)
        .map(|id| TrialDelta::new(id * 10, dense_trial(id, 20_000)))
        .collect();
    let unpaged = super::representation::encoded_len(&whole).unwrap();

    for max_bytes in [0_u32, 128 * 1024, 1024 * 1024, DEFAULT_PAGE_BYTES] {
        let limit = PageLimit {
            max_bytes,
            ..PageLimit::default()
        };
        let budget = limit.budget();
        let payload = super::representation::chunk_sync_page(
            SyncPage {
                deltas: whole.clone(),
                cursor: storage::Cursor::new(640),
                more: false,
            },
            limit,
        )
        .expect("chunking must succeed");

        let frame = super::representation::encoded_len(&WireResult::Ok(payload)).unwrap();
        let ceiling = budget + FRAME_RESERVE;
        assert!(
            frame <= ceiling,
            "a {budget}-byte budget produced a {frame}-byte frame, over the {ceiling}-byte \
                 ceiling"
        );
        assert!(
            frame < unpaged,
            "the page must be smaller than the whole feed ({frame} vs {unpaged})"
        );
        // The frame the reader will accept must also fit the hard cap, or
        // the bound would only hold on paper.
        assert!(
            super::framing::encode_frame(&"placeholder", MAX_FRAME_BYTES)
                .unwrap()
                .is_some()
                && frame <= MAX_FRAME_BYTES,
            "a budgeted frame must still fit the transport cap"
        );
        println!(
            "budget {budget} -> frame {frame} ({} of the {FRAME_RESERVE}-byte reserve used)",
            frame.saturating_sub(budget)
        );
    }
}

/// One trial's chunk obeys the same ceiling, at every resume point.
#[test]
fn a_trial_chunk_stays_within_encoded_budget_plus_stated_overhead() {
    let trial = dense_trial(1, 50_000);
    let limit = PageLimit::default();
    let budget = MIN_PAGE_BYTES;

    let mut from = 0;
    let mut walks = 0;
    loop {
        let (chunk, measured) =
            super::representation::chunk_trial(&trial, from, limit, budget).unwrap();
        let frame =
            super::representation::encoded_len(&WireResult::Ok(Payload::Trial(chunk.clone())))
                .unwrap();
        assert!(
            frame <= budget + FRAME_RESERVE,
            "chunk from {from} encoded to {frame}, over the {}-byte ceiling",
            budget + FRAME_RESERVE
        );
        assert!(
            measured <= frame,
            "the chunker's own accounting ({measured}) must not exceed the real frame \
                 ({frame}), or a budget decision was made on a number that was too small"
        );
        let complete = chunk.is_complete();
        from = chunk.next_from();
        walks += 1;
        assert!(walks < 200, "the walk must terminate");
        if complete {
            break;
        }
    }
    assert!(
        walks > 1,
        "a 50k-report trial must actually have been split"
    );
}

/// A restart replacement carries its donor and mode across the wire, and a
/// plain fork or retry replacement keeps its pre-restart bytes.
#[test]
fn a_restart_replacement_round_trips_and_plain_ones_keep_their_bytes() {
    use super::LifecycleOutboxEffectRepr;
    use atune_core::scheduler::RestartMode;
    use atune_core::space::Assignment;
    use atune_core::storage::{OutboxEffect, ReplacementSpec};
    use atune_core::trial::TrialTemplate;

    let plain = ReplacementSpec::new(
        TrialTemplate::new_with_fixed_params(Assignment::new()),
        0,
        None,
    );
    let restart = plain.clone().with_restart(
        TrialId::new(3),
        RestartMode::try_new_with_shrink_perturb(0.5, 0.01).unwrap(),
    );
    for spec in [plain.clone(), restart] {
        let effect = OutboxEffect::CreateReplacement(spec);
        let bytes = serde_json::to_vec(&LifecycleOutboxEffectRepr::from(effect.clone())).unwrap();
        let decoded: LifecycleOutboxEffectRepr = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(OutboxEffect::from(decoded), effect);
    }
    let plain_json = serde_json::to_string(&LifecycleOutboxEffectRepr::from(
        OutboxEffect::CreateReplacement(plain),
    ))
    .unwrap();
    assert!(!plain_json.contains("restart"), "{plain_json}");
}

#[test]
fn a_frame_round_trips() {
    let mut buf = Vec::new();
    super::framing::write_frame(&mut buf, &"hello").unwrap();
    assert_eq!(buf.last(), Some(&b'\n'));
    let mut reader = Cursor::new(buf);
    let frame = super::framing::read_frame(&mut reader, MAX_FRAME_BYTES)
        .unwrap()
        .unwrap();
    let value: String = serde_json::from_slice(&frame).unwrap();
    assert_eq!(value, "hello");
    // A second read at EOF is a clean end of stream.
    assert!(
        super::framing::read_frame(&mut reader, MAX_FRAME_BYTES)
            .unwrap()
            .is_none()
    );
}

/// An oversized line is rejected at the cap, without a huge allocation.
#[test]
fn an_oversized_frame_is_rejected_at_the_cap() {
    // 40 bytes with no newline, against a 16-byte cap.
    let mut reader = Cursor::new(vec![b'x'; 40]);
    let err = super::framing::read_frame(&mut reader, 16).expect_err("must reject");
    assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    assert!(err.to_string().contains("cap"), "{err}");

    // A line exactly at the cap is fine; one byte over is not.
    let mut ok = vec![b'a'; 16];
    ok.push(b'\n');
    assert_eq!(
        super::framing::read_frame(&mut Cursor::new(ok), 16)
            .unwrap()
            .unwrap()
            .len(),
        16
    );
    let mut over = vec![b'a'; 17];
    over.push(b'\n');
    super::framing::read_frame(&mut Cursor::new(over), 16)
        .expect_err("oversized frame must be rejected");
}

/// The write side is capped too: a frame over the cap is never encoded for
/// transmission (`Ok(None)`), so an over-cap frame can never reach — and
/// desync — the peer's capped `read_frame`.
#[test]
fn encode_frame_refuses_to_emit_an_over_cap_frame() {
    // A value serializing to more than the cap yields no bytes to send.
    let big = "x".repeat(64);
    assert!(
        super::framing::encode_frame(&big, 16).unwrap().is_none(),
        "an over-cap frame must not be encoded for the wire"
    );
    // A value within the cap encodes with its terminating newline.
    let encoded = super::framing::encode_frame(&"ok", 64)
        .unwrap()
        .expect("fits the cap");
    assert_eq!(encoded.last(), Some(&b'\n'));
    let value: String = serde_json::from_slice(&encoded[..encoded.len() - 1]).unwrap();
    assert_eq!(value, "ok");
}

/// The server substitutes a *small* aligned error frame for an over-cap
/// response instead of transmitting the giant frame, so the connection stays
/// byte-aligned: a follow-up frame reads back cleanly and in order, never as
/// the capped one.
#[test]
fn write_response_substitutes_a_small_error_frame_over_cap() {
    let mut buf = Vec::new();
    // A tiny cap forces the substitution for an ordinary small response.
    let response = WireResult::Ok(Payload::StudyId(StudyId::new(123_456_789)));
    super::framing::write_response_capped(&mut buf, 7, 0x1_0000_0007, &response, 8).unwrap();
    // A normal follow-up frame written right after must remain readable.
    super::framing::write_frame(&mut buf, &"next").unwrap();

    let mut reader = Cursor::new(buf);
    let first = super::framing::read_frame(&mut reader, MAX_FRAME_BYTES)
        .unwrap()
        .unwrap();
    let envelope: ResponseEnvelope = serde_json::from_slice(&first).unwrap();
    assert_eq!(
        envelope.seq, 7,
        "the substitute answers the same call, so it keeps that call's number"
    );
    assert_eq!(envelope.request_id, 0x1_0000_0007);
    match envelope.result {
        WireResult::Err(WireError::Storage(message)) => {
            assert!(message.contains("frame limit"), "{message}");
        }
        other => panic!("expected a substituted Storage error, got {other:?}"),
    }
    // Alignment held: the follow-up is read as itself, not as the capped one.
    let second = super::framing::read_frame(&mut reader, MAX_FRAME_BYTES)
        .unwrap()
        .unwrap();
    let value: String = serde_json::from_slice(&second).unwrap();
    assert_eq!(value, "next", "the stream must stay aligned after a cap");
}

#[test]
fn atomic_import_over_cap_response_marks_commit_outcome_unknown() {
    let response = WireResult::Ok(Payload::AtomicImport(
        AtomicImportResponseEnvelope::AtomicImportV1(AtomicImportV1Response::Result(
            ImportBatchResult {
                study_ids: Vec::new(),
                outcomes: vec![ImportTrialOutcome::Committed],
            },
        )),
    ));
    let mut buf = Vec::new();
    super::framing::write_response_capped_atomic_import_commit(
        &mut buf,
        7,
        0x1_0000_0007,
        &response,
        8,
    )
    .unwrap();
    let frame = super::framing::read_frame(&mut Cursor::new(buf), MAX_FRAME_BYTES)
        .unwrap()
        .expect("the replacement error frame is present");
    let envelope: ResponseEnvelope = serde_json::from_slice(&frame).unwrap();
    assert!(matches!(
        envelope.result,
        WireResult::Err(WireError::Storage(message))
            if message.starts_with(ATOMIC_IMPORT_UNKNOWN_PREFIX)
    ));
}

#[test]
fn outbox_page_final_wire_size_trims_trailing_items_with_a_cursor() {
    fn item(id: u64) -> LifecycleOutboxPageItemRepr {
        let key = OutboxKey::new(TrialId::new(id), WorkerId::new(1), 0);
        LifecycleOutboxPageItemRepr::from(OutboxPageItem::new(
            OutboxCursor::new(StudyId::new(1), 3, id, key),
            OutboxRecord {
                key,
                terminal: TerminalOutcome::Pruned(None),
                phase: OutboxPhase::Initial,
                intent: FinalizationIntent::new(),
                completed_effects: Vec::new(),
            },
        ))
    }

    let cursor = |id| LifecycleOutboxCursorRepr {
        study: 1,
        horizon: 3,
        position: id,
        key: LifecycleOutboxKeyRepr {
            trial: id,
            worker: 1,
            epoch: 0,
        },
    };
    let page = LifecycleOutboxPageRepr {
        items: vec![item(1), item(2), item(3)],
        next: Some(cursor(3)),
        horizon: 3,
        more: false,
    };
    let full = WireResult::Ok(Payload::Lifecycle(LifecycleResponseEnvelope::LifecycleV1(
        LifecycleV1Response::OutboxPage(page.clone()),
    )));
    let mut two = page;
    two.items.pop();
    two.next = two.items.last().map(|entry| entry.cursor);
    two.more = true;
    let two_response = WireResult::Ok(Payload::Lifecycle(LifecycleResponseEnvelope::LifecycleV1(
        LifecycleV1Response::OutboxPage(two),
    )));
    let cap = super::representation::encoded_len(&ResponseEnvelopeRef {
        seq: 7,
        request_id: 0x1_0000_0007,
        result: &two_response,
    })
    .unwrap();
    let mut trimmed = full;
    super::framing::trim_outbox_page_response(7, 0x1_0000_0007, &mut trimmed, cap).unwrap();
    let WireResult::Ok(Payload::Lifecycle(LifecycleResponseEnvelope::LifecycleV1(
        LifecycleV1Response::OutboxPage(page),
    ))) = &trimmed
    else {
        panic!("expected a trimmed outbox page");
    };
    assert_eq!(page.items.len(), 2);
    assert!(page.more);
    assert_eq!(page.next, page.items.last().map(|entry| entry.cursor));
    assert!(
        super::representation::encoded_len(&ResponseEnvelopeRef {
            seq: 7,
            request_id: 0x1_0000_0007,
            result: &trimmed,
        })
        .unwrap()
            <= cap
    );
}

#[test]
fn v5_transport_request_id_round_trips_independently_of_sequence() {
    let request = Request::CatalogList;
    let request_envelope = RequestEnvelopeRef {
        seq: 7,
        request_id: 0x1_0000_0007,
        request: &request,
    };
    let encoded = serde_json::to_vec(&request_envelope).expect("request envelope serializes");
    let decoded: RequestEnvelope =
        serde_json::from_slice(&encoded).expect("request envelope deserializes");
    assert_eq!(decoded.seq, 7);
    assert_eq!(decoded.request_id, 0x1_0000_0007);

    let result = WireResult::Ok(Payload::Unit);
    let response_envelope = ResponseEnvelopeRef {
        seq: decoded.seq,
        request_id: decoded.request_id,
        result: &result,
    };
    let response = serde_json::to_vec(&response_envelope).expect("response envelope serializes");
    let decoded: ResponseEnvelope =
        serde_json::from_slice(&response).expect("response envelope deserializes");
    assert_eq!(decoded.seq, 7);
    assert_eq!(decoded.request_id, 0x1_0000_0007);
    assert_ne!(decoded.seq, decoded.request_id);
}

/// FIX C: with a socket read timeout set, a silent peer surfaces as a
/// `WouldBlock`/`TimedOut` error rather than blocking `read_frame` forever —
/// which is what lets the client release the connection `Mutex` and poison it.
#[test]
fn read_frame_surfaces_a_socket_timeout_instead_of_hanging() {
    use std::io::BufReader;
    use std::net::{TcpListener, TcpStream};
    use std::time::{Duration, Instant};

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    // Accept, then stay silent — never send a byte — and hold the connection
    // open until the client is done, so a slow client sees its timeout, never
    // the peer's EOF. The hold is bounded: a `read_frame` that ignored the
    // timeout and blocked would otherwise hang the suite instead of failing.
    let (done, wait) = mpsc::channel::<()>();
    let server = thread::spawn(move || {
        let _held = listener.accept().unwrap();
        let _ = wait.recv_timeout(Duration::from_secs(30));
    });

    let stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_millis(100)))
        .unwrap();
    let mut reader = BufReader::new(stream);

    let start = Instant::now();
    let err = super::framing::read_frame(&mut reader, MAX_FRAME_BYTES)
        .expect_err("a silent peer must time out, not hang");
    assert!(
        matches!(
            err.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
        ),
        "expected a timeout error, got {err:?}"
    );
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "read_frame must not have hung"
    );
    drop(done);
    let _ = server.join();
}

/// A stream that ends without a terminator is a torn frame, not a clean EOF.
#[test]
fn a_torn_frame_is_an_error() {
    let mut reader = Cursor::new(b"half a line".to_vec());
    let err = super::framing::read_frame(&mut reader, MAX_FRAME_BYTES).expect_err("torn");
    assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
}

/// The non-finite trio survives a JSON round trip; a finite value stays a
/// bit-exact number.
#[test]
fn non_finite_floats_survive_json() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let json = serde_json::to_string(&WireF64(value)).unwrap();
        let back: WireF64 = serde_json::from_str(&json).unwrap();
        if value.is_nan() {
            assert!(back.0.is_nan(), "{json}");
        } else {
            assert_eq!(back.0, value, "{json}");
        }
    }
    // A finite value serializes as a bare number, not a string.
    assert_eq!(serde_json::to_string(&WireF64(0.5)).unwrap(), "0.5");
    // -0.0 keeps its sign, and 17-digit values round-trip exactly.
    for value in [-0.0_f64, 1.0 / 3.0, 1.234_567_890_123_456_7e-17] {
        let json = serde_json::to_string(&WireF64(value)).unwrap();
        let back: WireF64 = serde_json::from_str(&json).unwrap();
        assert_eq!(back.0.to_bits(), value.to_bits(), "{json}");
    }
}

/// A float string other than the three non-finite spellings is refused, in
/// the words of the codec the journal shares, so the two cannot drift.
#[test]
fn an_unknown_float_string_is_refused_as_not_a_json_float() {
    let error = serde_json::from_str::<WireF64>(r#""nan""#).unwrap_err();
    assert!(
        error.to_string().contains(r#"not a JSON float: "nan""#),
        "{error}"
    );
}

/// The typed-error variants the conformance suite matches survive the wire.
#[test]
fn wire_error_preserves_the_matched_variants() {
    let cases = [
        Error::NotFound("gone".into()),
        Error::Conflict("finished".into()),
        Error::Incompatible {
            param: "lr".into(),
            reason: "kind changed".into(),
        },
        Error::InvalidSpace("bad".into()),
        Error::Backpressure("full".into()),
        Error::OutOfRange {
            param: "x".into(),
            detail: "nope".into(),
        },
        Error::Unsupported("capability".into()),
        Error::LeaseLost,
        Error::OutcomeUncertain("commit".into()),
        Error::Storage("io".into()),
    ];
    for original in cases {
        let wire = WireError::from_error(&original);
        let json = serde_json::to_string(&wire).unwrap();
        let back: WireError = serde_json::from_str(&json).unwrap();
        let rebuilt = back.into_error();
        match (&original, &rebuilt) {
            (Error::NotFound(_), Error::NotFound(_))
            | (Error::Conflict(_), Error::Conflict(_))
            | (Error::InvalidSpace(_), Error::InvalidSpace(_))
            | (Error::Storage(_), Error::Storage(_))
            | (Error::Unsupported(_), Error::Unsupported(_))
            | (Error::Backpressure(_), Error::Backpressure(_))
            | (Error::LeaseLost, Error::LeaseLost) => {}
            (Error::Incompatible { param: a, .. }, Error::Incompatible { param: b, .. }) => {
                assert_eq!(a, b, "the offending parameter must survive");
            }
            (Error::OutOfRange { param: a, .. }, Error::OutOfRange { param: b, .. }) => {
                assert_eq!(a, b);
            }
            (Error::OutcomeUncertain(a), Error::OutcomeUncertain(b)) => {
                assert_eq!(a, b, "the uncertain operation's description must survive");
            }
            other => panic!("variant not preserved: {other:?}"),
        }
    }
}

/// an uncertain outcome rides the existing `Storage` arm, so the v5
/// grammar is unchanged. A peer built before the variant existed has no arm
/// for it; a new arm would fail that peer's response decode and poison its
/// connection, whereas this frame still decodes there as `Error::Storage`
/// text that names the uncertainty.
#[test]
fn outcome_uncertain_keeps_the_v5_storage_grammar() {
    let description = "sqlite: atomic import commit failed: disk I/O error";
    let original = Error::OutcomeUncertain(description.to_owned());
    let json = serde_json::to_string(&WireError::from_error(&original)).unwrap();
    assert_eq!(
        json,
        format!(r#"{{"Storage":"{OUTCOME_UNCERTAIN_PREFIX}{description}"}}"#)
    );
    let back: WireError = serde_json::from_str(&json).unwrap();
    assert!(
        matches!(back.into_error(), Error::OutcomeUncertain(ref rebuilt) if rebuilt == description),
        "{json}"
    );
}

#[test]
fn negotiated_storage_escaping_is_injective_and_preserves_typed_errors() {
    let literal_messages = [
        format!("{BACKPRESSURE_PREFIX}literal backend refusal"),
        format!("{OUTCOME_UNCERTAIN_PREFIX}literal backend state"),
        format!("remote storage literal escape v1: {BACKPRESSURE_PREFIX}nested"),
        "\0atune-internal-storage-literal-v1\0 literal backend marker".to_owned(),
        "ordinary storage error".to_owned(),
    ];
    for message in literal_messages {
        let mut wire = WireError::from_error(&Error::Storage(message.clone()));
        wire.encode_storage_literal_for_connection(true);
        let json = serde_json::to_string(&wire).unwrap();
        let decoded: WireError = serde_json::from_str(&json).unwrap();
        assert!(
            matches!(decoded.into_error_with_storage_escaping(true), Error::Storage(ref received) if received == &message),
            "literal message changed: {json}"
        );

        let mut legacy = WireError::from_error(&Error::Storage(message.clone()));
        legacy.encode_storage_literal_for_connection(false);
        let decoded: WireError =
            serde_json::from_str(&serde_json::to_string(&legacy).unwrap()).unwrap();
        if message.starts_with(BACKPRESSURE_PREFIX) {
            assert!(matches!(decoded.into_error(), Error::Backpressure(_)));
        } else if message.starts_with(OUTCOME_UNCERTAIN_PREFIX) {
            assert!(matches!(decoded.into_error(), Error::OutcomeUncertain(_)));
        } else {
            assert!(matches!(decoded.into_error(), Error::Storage(ref value) if value == &message));
        }
    }

    for original in [
        Error::Backpressure("typed pressure".to_owned()),
        Error::OutcomeUncertain("typed uncertainty".to_owned()),
    ] {
        let mut wire = WireError::from_error(&original);
        wire.encode_storage_literal_for_connection(true);
        let decoded: WireError =
            serde_json::from_str(&serde_json::to_string(&wire).unwrap()).unwrap();
        let rebuilt = decoded.into_error_with_storage_escaping(true);
        assert!(matches!(
            (&original, &rebuilt),
            (Error::Backpressure(_), Error::Backpressure(_))
                | (Error::OutcomeUncertain(_), Error::OutcomeUncertain(_))
        ));
    }
}

#[test]
fn v5_page_and_replay_errors_remain_typed_after_round_trip() {
    let cases = [
        WireError::PageRestart("expired".to_owned()),
        WireError::PageTooLarge("bounded".to_owned()),
        WireError::ReplayUnavailable("evicted".to_owned()),
        WireError::ObserverReadOnly,
    ];
    for wire in cases {
        let json = serde_json::to_string(&wire).unwrap();
        let rebuilt: WireError = serde_json::from_str(&json).unwrap();
        let error = rebuilt.into_error();
        match error {
            Error::Storage(message)
                if message.contains("remote: page session restart required")
                    || message.contains("remote: page item is too large") => {}
            Error::Unsupported(message) if message.contains("remote") => {}
            other => panic!("v5 wire error lost its typed remote meaning: {other:?}"),
        }
    }
}

#[test]
fn newer_lifecycle_categorical_schema_is_incompatible() {
    let error = CatChoices::try_from(LifecycleChoicesRepr {
        version: 99,
        choices: Vec::new(),
    })
    .unwrap_err();
    assert!(matches!(
        error,
        Error::Incompatible { param, reason }
            if param == "<categorical>" && reason.contains("schema version 99")
    ));
}

#[test]
fn remote_outbox_page_rejects_limits_above_server_budget() {
    let request = LifecycleOutboxPageRequestRepr {
        study: 1,
        after: None,
        max_records: u64::MAX - 1,
        max_bytes: u64::MAX - 1,
    };
    let error = OutboxPageRequest::try_from(request)
        .expect_err("the remote must not forward near-unbounded page limits");
    assert!(matches!(error, Error::ResourceLimit { .. }), "{error:?}");
}

#[test]
fn lifecycle_telemetry_identity_keeps_client_namespace() {
    let first = LifecycleOperationId::new(11, 7).telemetry_operation().get();
    let other_client = LifecycleOperationId::new(12, 7).telemetry_operation().get();
    let other_sequence = LifecycleOperationId::new(11, 8).telemetry_operation().get();
    assert_ne!(first, 0);
    assert_ne!(first, other_client, "sequence alone is not a correlation");
    assert_ne!(
        first, other_sequence,
        "each operation remains distinguishable"
    );
}

#[test]
fn user_attrs_are_explicitly_versioned_and_old_trial_frames_default_empty() {
    assert_eq!(WIRE_VERSION, 5);
    assert_eq!(LIFECYCLE_VERSION, 4);

    let mut trial = FrozenTrial::new(TrialId::new(9), TrialNumber::new(2), StudyId::new(1), 7);
    trial.user_attrs.insert(
        "metadata".into(),
        serde_json::json!({"nested": [true, null, 3]}),
    );
    let encoded = serde_json::to_string(&FrozenTrialRepr::from(trial)).unwrap();
    let decoded: FrozenTrial = serde_json::from_str::<FrozenTrialRepr>(&encoded)
        .unwrap()
        .into();
    assert_eq!(
        decoded.user_attrs["metadata"],
        serde_json::json!({"nested": [true, null, 3]})
    );

    let mut old = serde_json::from_str::<serde_json::Value>(&encoded).unwrap();
    old.as_object_mut().unwrap().remove("user_attrs");
    let decoded: FrozenTrial = serde_json::from_value::<FrozenTrialRepr>(old)
        .unwrap()
        .into();
    assert!(decoded.user_attrs.is_empty());
}

/// v4 payload vectors remain decodable for diagnostics and golden-file
/// coverage. The v5 handshake still refuses a peer that does not negotiate
/// the pinned-session capability, but missing additive fields never turn a
/// valid old frame into a panic or an untyped decode failure.
#[test]
fn v4_read_frames_default_the_v5_metadata() {
    let payload: Payload =
        serde_json::from_str(r#"{"Sync":{"deltas":[],"cursor":0,"more":false}}"#)
            .expect("the v4 sync vector remains readable");
    let Payload::Sync { session, .. } = payload else {
        panic!("expected a sync payload");
    };
    assert!(session.is_none());

    let request: Request = serde_json::from_str(
            r#"{"GetTrial":{"trial":1,"from":0,"limit":{"max_trials":1,"max_intermediates":1,"max_bytes":65536}}}"#,
        )
        .expect("the v4 trial vector remains readable");
    let Request::GetTrial { session, .. } = request else {
        panic!("expected a trial request");
    };
    assert!(session.is_none());

    let hello: ClientHello =
        serde_json::from_str(r#"{"atune_wire":4}"#).expect("the v4 hello remains readable");
    assert_eq!(hello.role, ClientRole::Writer);
    let server: ServerHello = serde_json::from_str(r#"{"atune_wire":4,"accepted":false}"#)
        .expect("the v4 server hello remains readable");
    assert_eq!(server.server_incarnation, 0);
    assert!(!server.page_tokens);
}

#[test]
fn v5_handshake_matches_the_checked_in_compatibility_fixture() {
    use super::{
        AtomicImportCapability, FinalizationOwnershipCapability, LifecycleCapability,
        OutboxPagesCapability,
    };

    let client = ClientHello {
        atune_wire: WIRE_VERSION,
        lifecycle: Some(LifecycleCapability::CURRENT),
        outbox_pages: Some(OutboxPagesCapability::CURRENT),
        atomic_import: Some(AtomicImportCapability::V1),
        finalization_ownership: Some(FinalizationOwnershipCapability::CURRENT),
        storage_error_escaping: None,
        role: ClientRole::Writer,
    };
    let server = ServerHello {
        atune_wire: WIRE_VERSION,
        accepted: true,
        lifecycle: Some(LifecycleCapability::CURRENT),
        outbox_pages: Some(OutboxPagesCapability::CURRENT),
        atomic_import: Some(AtomicImportCapability::V1),
        finalization_ownership: Some(FinalizationOwnershipCapability::CURRENT),
        storage_error_escaping: None,
        error: None,
        server_incarnation: 1,
        role: ClientRole::Writer,
        page_tokens: true,
    };
    let actual = format!(
        "{}\n{}\n",
        serde_json::to_string(&client).expect("client hello serializes"),
        serde_json::to_string(&server).expect("server hello serializes")
    );
    assert_eq!(
        actual,
        include_str!("../../../tests/fixtures/remote-handshake-v5.jsonl")
    );
}

#[test]
fn value_less_pruning_keeps_remote_v5_lifecycle_and_import_bytes() {
    use super::atomic_import::{AtomicImportToken, AtomicImportV1Request};
    use super::lifecycle::LifecycleTerminalOutcomeRepr;
    use atune_core::storage::{ImportOutcome, ImportTrial};
    let terminal = LifecycleTerminalOutcomeRepr::try_from(TerminalOutcome::Pruned(None)).unwrap();
    assert_eq!(serde_json::to_vec(&terminal).unwrap(), br#""Pruned""#);
    let decoded: TerminalOutcome = terminal.into();
    assert_eq!(decoded, TerminalOutcome::Pruned(None));
    let chunk = AtomicImportV1Request::Chunk {
        session: AtomicImportToken::new(1, 2),
        studies: vec![],
        trials: vec![ImportTrial {
            study: 0,
            params: vec![],
            intermediates: vec![],
            user_attrs: UserAttrs::new(),
            constraints: None,
            outcome: ImportOutcome::Pruned(None),
        }],
    };
    let bytes = serde_json::to_vec(&chunk).unwrap();
    assert_eq!(bytes, br#"{"Chunk":{"session":{"server_incarnation":1,"sequence":2},"studies":[],"trials":[{"study":0,"params":[],"intermediates":[],"user_attrs":{},"constraints":null,"outcome":"Pruned"}]}}"#);
    let decoded: AtomicImportV1Request = serde_json::from_slice(&bytes).unwrap();
    let AtomicImportV1Request::Chunk { trials, .. } = decoded else {
        panic!("chunk")
    };
    assert_eq!(trials[0].outcome, ImportOutcome::Pruned(None));
    assert_eq!(WIRE_VERSION, 5);
}

#[test]
fn v1_atomic_import_frames_match_legacy_outcome_goldens() {
    use super::{AtomicImportRequestEnvelope, AtomicImportToken, AtomicImportV1Request};
    use atune_core::storage::{ImportOutcome, ImportTrial};
    let cases = [
        (ImportOutcome::Complete(vec![0.5]), r#"{"Complete":[0.5]}"#),
        (
            ImportOutcome::Failed("failed".to_owned()),
            r#"{"Failed":"failed"}"#,
        ),
        (ImportOutcome::Unfinished, r#""Unfinished""#),
        (ImportOutcome::Pruned(None), r#""Pruned""#),
    ];
    for (outcome, expected) in cases {
        let request = RequestEnvelope {
            seq: 7,
            request_id: 9,
            request: Request::AtomicImport {
                request: AtomicImportRequestEnvelope::AtomicImportV1(
                    AtomicImportV1Request::Chunk {
                        session: AtomicImportToken::new(1, 2),
                        studies: Vec::new(),
                        trials: vec![ImportTrial {
                            study: 0,
                            params: Vec::new(),
                            intermediates: Vec::new(),
                            user_attrs: UserAttrs::new(),
                            constraints: None,
                            outcome,
                        }],
                    },
                ),
            },
        };
        let expected = format!(
            r#"{{"seq":7,"request_id":9,"request":{{"AtomicImport":{{"request":{{"AtomicImportV1":{{"Chunk":{{"session":{{"server_incarnation":1,"sequence":2}},"studies":[],"trials":[{{"study":0,"params":[],"intermediates":[],"user_attrs":{{}},"constraints":null,"outcome":{expected}}}]}}}}}}}}}}}}"#
        ) + "\n";
        assert_eq!(
            super::encode_frame(
                &RequestEnvelopeRef {
                    seq: request.seq,
                    request_id: request.request_id,
                    request: &request.request
                },
                MAX_FRAME_BYTES
            )
            .unwrap()
            .unwrap(),
            expected.as_bytes()
        );
    }
}

#[test]
fn v2_atomic_import_keeps_special_pruned_values() {
    use super::{AtomicImportRequestEnvelope, AtomicImportToken, AtomicImportV1Request};
    use atune_core::storage::{ImportOutcome, ImportTrial};
    let values = vec![
        -0.0,
        f64::MIN_POSITIVE,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    let request = AtomicImportV1Request::Chunk {
        session: AtomicImportToken::new(1, 2),
        studies: Vec::new(),
        trials: vec![ImportTrial {
            study: 0,
            params: Vec::new(),
            intermediates: Vec::new(),
            user_attrs: UserAttrs::new(),
            constraints: None,
            outcome: ImportOutcome::Pruned(Some(values.clone())),
        }],
    };
    let bytes = serde_json::to_vec(&AtomicImportRequestEnvelope::new(request, 2)).unwrap();
    let decoded: AtomicImportRequestEnvelope = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(decoded.version(), 2);
    let AtomicImportV1Request::Chunk { trials, .. } = decoded.into_request().unwrap() else {
        panic!("chunk")
    };
    let ImportOutcome::Pruned(Some(actual)) = &trials[0].outcome else {
        panic!("kept vector")
    };
    assert_eq!(
        actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn atomic_import_selects_overlapping_ranges_and_refuses_invalid_ranges() {
    use super::AtomicImportCapability;
    for (json, expected) in [
        (r#"{"version":1}"#, Some(1)),
        (r#"{"version":2}"#, Some(2)),
        (r#"{"version":1,"max_version":2}"#, Some(2)),
        (r#"{"version":1,"max_version":99}"#, Some(2)),
        (r#"{"version":0,"max_version":2}"#, None),
        (r#"{"version":2,"max_version":1}"#, None),
        (r#"{"version":3}"#, None),
    ] {
        let capability: AtomicImportCapability = serde_json::from_str(json).unwrap();
        assert_eq!(
            capability.negotiate().map(|v| v.version),
            expected,
            "{json}"
        );
    }
}

#[test]
fn storage_trio_wire_frames_match_golden_bytes() {
    use atune_core::storage::Scope;
    let get_state_req = Request::GetState {
        scope: Scope::Sampler(StudyId::new(3)),
    };
    let get_state_json = serde_json::to_string(&get_state_req).unwrap();
    assert_eq!(get_state_json, r#"{"GetState":{"scope":{"Sampler":3}}}"#);
    let get_state_decoded: Request = serde_json::from_str(&get_state_json).unwrap();
    assert!(matches!(
        get_state_decoded,
        Request::GetState {
            scope: Scope::Sampler(s)
        } if s == StudyId::new(3)
    ));

    let write_params_req: Request = serde_json::from_str(
        r#"{"WriteParams":{"trial":5,"batch":[{"name":"lr","dist":{"Float":{"low":0.0,"high":1.0,"log":false,"step":null}},"value":{"F64":0.25}}]}}"#,
    )
    .unwrap();
    assert_eq!(
        serde_json::to_string(&write_params_req).unwrap(),
        r#"{"WriteParams":{"trial":5,"batch":[{"name":"lr","dist":{"Float":{"low":0.0,"high":1.0,"log":false,"step":null}},"value":{"F64":0.25}}]}}"#
    );

    let sync_payload: Payload =
        serde_json::from_str(r#"{"Sync":{"deltas":[],"cursor":9,"more":false}}"#).unwrap();
    assert_eq!(
        serde_json::to_string(&sync_payload).unwrap(),
        r#"{"Sync":{"deltas":[],"cursor":9,"more":false}}"#
    );
}
