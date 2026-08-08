# Resume and scale a study

**Goal: survive an interrupted run, and add workers — threads, processes or
machines — without a coordinator.**

Both halves of this page are the same idea: a study lives in *storage*, not in the
handle that created it. Point a study at a file and it outlives the process. Point
several workers at the same storage and they are the same study. There is no
scheduler daemon and no server to stand up — [storage](../concepts/storage.md) is
the only thing workers coordinate through.

## Give the study a file

An in-memory study dies with the process. A journal-backed one does not: it is an
append-only file that records every operation, so a later handle re-reads it,
continues the trial numbering, restores whatever state the sampler and scheduler
persisted, and carries on.

{{ code_block("resume", section="objective") }}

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
    Rust reopens with `open_storage(spec)` + `StudyLocator` +
    `builder().load(id)`; Python with
    `atune.load_study(spec)`, or `create_study(..., load_if_exists=True)` when the
    same script both creates and resumes. Core storage can contain multiple studies;
    these adapters enforce one study per spec through the atomic catalog. They never
    probe a guessed numeric ID, and `create_study` without `load_if_exists` still
    **raises** on a non-empty storage rather than quietly starting a second study.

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
resume-equals-uninterrupted check is a cheap sanity assertion on top of it.

## Add workers

Three levels, in increasing order of how much can go wrong:

**Threads in one process.** `parallelism(n)` on the builder. Same storage, same
process, `n` objectives evaluated at once. For a stateless sampler the study is
still reproducible trial-for-trial: the worker count is not an input to which
configurations get evaluated.

**Processes on one machine.** Point each at the same journal file. Trial numbers
are assigned race-safely by storage, so two workers never claim the same number.
The CLI does this natively — several `atune run` invocations against one `--study`
path are one study.

**Machines.** One process runs `atune serve --storage <spec>`, and the others use
an `atune://host:port` storage spec. The wire protocol mirrors the `Storage` trait
operation for operation, and the proof it does is that the same conformance suite
that tests the local backends passes over TCP unchanged.

`atune serve` defaults to loopback and warns loudly if you bind it anywhere else,
because it has **no authentication**. It is a tool for a trusted network — a
tailscale interface, a VPN, a private LAN — not for the internet. See the
[CLI reference](../reference/cli.md) for the flags and the
[feature reference](../reference/features.md) for the `remote` feature that
provides it.

## What breaks when you scale

- **A history-dependent sampler or scheduler stops being reproducible
  trial-for-trial.** TPE, DEHB, NSGA-II and every pruner see a different history
  under a different interleaving. The parameters of trial *n* are still a pure
  function of the seed for a *stateless* sampler; with a stateful one, what changes
  is which trials the model was fitted to.
  [Determinism](../concepts/determinism.md) is precise about the boundary.
- **A journal grows without bound.** It is append-only by design — that is what
  makes it crash-safe and readable by another tool — but a very long study is
  better served by the `sqlite` backend.
- **A lost worker costs its trials in flight**, not the study. Those trials are
  left `Running`; nothing else is affected.
- **`atune serve` is a single point of failure** while it is up. It is a
  convenience for sharing a study, not a replicated store.

## Next

- [Storage](../concepts/storage.md) — the four duties every backend must meet.
- [Inspect a study](inspect-a-study.md) — reading a study back while it runs.
- [Tune any program](tune-any-program.md) — the CLI path, which resumes by default.
