# Resume and scale a study

**Goal: survive an interrupted run, and add workers — threads, processes or
machines — without a coordinator.**

Both halves follow from one idea, explained in [Storage](../concepts/storage.md):
a study lives in storage, so a file outlives the process and workers sharing it
are one study.

## Give the study a file

An in-memory study dies with the process. A journal-backed one does not: it
records every operation since its last compaction (a compaction folds the
history into one base record), so a later handle re-reads it,
continues the trial numbering, restores whatever state the sampler and scheduler
persisted, and carries on.

{{ code_block("resume", section="resume") }}

That is the whole of resuming from the caller's side — open the same storage, keep
going. In Rust the trial budget counts trials *in the study*, so a study of 100
trials that stopped at 60 needs the same budget of 100, not 40; Python's
`optimize(n_trials=…)` counts the trials *that call* runs, so the resumed handle
asks for the 40 that are left. Python can also leave the count out entirely —
`optimize(objective, n_trials=None, timeout=1800)` runs for half an hour and then
stops, and `Study.stop()` from inside an objective or an
`optimize(callbacks=…)` callback ends the run at the trial that decides it has
seen enough. Both mean "start no new trial after this": the trial in flight
always finishes and is recorded, so a resumed study never inherits a half-written
one.

!!! note "Reopening it, in either language"
    Rust reopens with `open_storage(spec)` + `builder().load(id)` — the listing
    passes the constant id `0` a single-study journal always has, and
    `StudyLocator` is the lookup for storages that hold more; Python with
    `atune.load_study(spec)`, or `create_study(..., load_if_exists=True)` when the
    same script both creates and resumes. Both adapters keep
    [one study per spec](../concepts/storage.md#one-storage-spec-one-study).

## Prove the resume was exact

A resume that silently loses state is worse than a crash, because you keep the
number. So the example does not illustrate resuming — it *checks* it, by running
the same study both ways and comparing:

{{ code_block("resume", section="check") }}

Twenty trials, reopen, twenty more, against forty uninterrupted in memory. The
comparison is on `f64::to_bits`, not `==`: two numbers that print identically can
still differ in the last place, and "agrees to six decimals" is not the claim.

This is worth stealing for your own storage backend. If you implement `Storage`,
the [conformance suite](../concepts/storage.md) is the real test — but a
resume-equals-uninterrupted check is a small sanity assertion on top of it.

## Add workers

Three levels, in increasing order of how much can go wrong:

**Threads in one process.** `parallelism(n)` on the builder. Same storage, same
process, `n` objectives evaluated at once; [Determinism](../concepts/determinism.md)
says when the result is still reproducible trial for trial.

**Processes on one machine.** Point each at the same journal file. Trial numbers
are assigned race-safely by storage, so two workers never claim the same number.
The CLI does this natively — several `atune run` invocations against one `--study`
path are one study.

**Machines.** One process runs `atune serve --storage <spec>`, and the others use
an `atune://host:port` storage spec — in Python,
`atune.create_study(storage="atune://host:port", load_if_exists=True)` or
`atune.load_study("atune://host:port")`. The wire protocol mirrors the `Storage` trait
operation for operation, and the proof it does is that the same conformance suite
that tests the local backends passes over TCP unchanged.

`atune serve` is plaintext TCP with **no authentication and no TLS**; a peer
that can reach it can read and modify every study. Bind beyond loopback
only on a trusted network or through an authenticated tunnel. The [feature reference](../reference/features.md)
describes the `remote` feature.

## Structural costs to plan for

Journal write amplification and observer refresh costs are covered in
[Storage](../concepts/storage.md#the-backends).

Finalization recovery has a separate rule: it may reclaim a held claim only
after the exact claim remains unchanged for three seconds of local monotonic
observation, with nominal 100 ms polling. This recovery grace does not use
Journal's heartbeat setting or wall-clock timestamps. Direct finalizer
admission remains nonblocking; a terminal call's pending-work drain can invoke
the same recovery path. A live but stalled callback can lose its ownership
fence after the grace; its later guarded writes are rejected. Recovery does not
retry a failed acquisition. If it returns `LeaseLost`, recovery reads the claim
once more and reports `Backpressure` only when that read confirms a different,
held claim. An unchanged or vacant claim, or a failed read-back, preserves
`LeaseLost`; other acquisition errors remain unchanged. In builds without `system`,
including browser builds, recovery leaves a held claim in place and fails
closed.

A writable `load` treats that confirmed live owner differently: when the claim
changes during the grace, or another handle acquires it between the load's
observation and its acquisition, `load` returns the opened study and leaves the
outbox drain to that owner instead of reporting `Backpressure`. The owner
drains the outboxes it committed; other pending outboxes wait for a later
recovery, such as the next `load`. The new handle's first `ask` then takes the
claim through the same recovery acquisition and restores the stored sampler
and scheduler state before it samples; while the owner still holds the claim,
that `ask` returns `Backpressure` without sampling, and `optimize` retries it.
A claim already held at the first observation in a build without `system`
still fails the `load`.

Finalization callback effects may run more than once across a crash or claim
takeover. Give external effects stable identities and make them idempotent;
exactly-once external effects are not promised.

## What breaks when you scale

- [Determinism](../concepts/determinism.md#where-determinism-stops) explains
  history-dependent sampling under parallel workers.
- **A lost worker leaves its in-flight trials `Running`** until a caller runs
  `fail_over_stale`, which marks them `Failed` and, when the policy enables
  requeue, enqueues a `Waiting` replacement.
- **`atune serve` is a single point of failure** while it is up. It is a
  convenience for sharing a study, not a replicated store.

## Next

- [Storage](../concepts/storage.md) — the five duties every study backend must meet.
- [Inspect a study](inspect-a-study.md) — reading a study back while it runs.
- [Tune any program](tune-any-program.md) — the CLI path, which resumes by default.
