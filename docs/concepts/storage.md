# Storage

A study lives in storage, not in the handle you built it with. That is the
single idea this page exists to install, because almost everything else follows
from it: a study survives the process that created it, several workers can drive
one study at once, and there is **no coordinator process** — storage is the only
thing workers coordinate through.

## What storage is responsible for

Storage is not a passive log. Four of its duties are correctness requirements
that every backend must meet, and they are what make coordinator-free workers
safe:

- **Trial numbers.** Storage assigns them: contiguous from 0, per study, race
  safe. Two workers asking for a trial at the same instant get two different
  numbers with no gap and no duplicate. Seeds are derived from the number, so a
  gap or a repeat would break reproducibility, not just tidiness.
- **Study identity, and the configuration under it.** The seed, the directions,
  the declared space, the resource unit and the metric names come back exactly
  as they went in — which is what lets a second process reproduce the first
  one's sampling.
- **Exactly one winner per state change.** A trial moves state through a
  compare-and-set. A worker that loses that race is told it lost; it is not an
  error, and it is not two workers both believing they own the trial.
- **A finished trial is immutable.** Values are written *before* the state
  becomes final, error text before the state becomes failed. After that, nothing
  can change.

Storage also never reads a clock. Timestamps are handed to it by the caller,
which is what lets a test drive a time-bounded study deterministically.

Two things storage is deliberately *not* responsible for: unique study names —
there is no lookup by name, and consumers such as the CLI adopt their own
convention of one study per file — and durability guarantees beyond what the
backend you chose provides.

## The backends

Every backend answers the same questions the same way — the conformance suite
further down this page is what holds them to it — so the choice between them is
operational, never semantic. No backend gives you a different study; each gives
you a different set of costs. The
[storage catalogue](../reference/catalog.md#storage-backends) names each one's
Rust type and the cargo feature that gates it, and not all of them are on in a
default build. What it cannot tell you is which one you want:

| Backend | Reach | What it buys | What it costs |
|---|---|---|---|
| In memory | Threads in one process | Nothing to configure, nothing left behind, and it is the reference the others are calibrated against | The study dies with the process |
| Journal file | Processes on a shared filesystem | Resume is replay; no daemon; a study you can `grep`; crash tolerance by construction; works over NFS | Reading costs a replay of the log, and there are no indexed queries |
| SQLite | Many workers on **one host** | Indexed queries, a long study that stays cheap to read, real SQL for tooling | Does not work over NFS, and the bundled engine costs a C compile |
| Remote | Many machines, no shared filesystem | Wraps *any* other backend and serves it over TCP | A round trip per operation, and **no authentication and no encryption** — it binds to localhost unless you say otherwise |

The remote backend wrapping any other is worth a second look: remote-over-journal
and remote-over-SQLite are both valid stacks, so "which backend" and "how do
workers reach it" are independent choices.

## Naming one

Every one of them is named by a single string, and the same string works from
Rust, from Python's `create_study(storage=…)` and from any CLI command that takes
a `--storage` spec:

| Spec | Backend |
|---|---|
| `:memory:` | In memory. This is the default when you say nothing. |
| `study.atj` | A journal file — the extension is what selects it |
| `study.db`, `study.sqlite`, `study.sqlite3` | SQLite |
| `atune://host:port` | A remote server |

Naming a backend your build does not have is a clear error saying which cargo
feature is missing, not a mysterious failure — and never a silent fallback.

## Resuming a study

Because the study is in storage, stopping is not losing. A later handle opens
the same file, loads the study by id, and continues: the trial numbering carries
on where it left off, the seed and the space come back out of storage, and
whatever state the sampler or scheduler persisted is restored.

The example below does exactly that, and then proves it. It runs one study in
two halves across two handles on a journal file, runs the same study once
uninterrupted in memory as a control, and requires the two to agree on the best
trial's number, its value **and every parameter, to the bit**. "Resume works" is
easy to demonstrate and easy to get subtly wrong — a resumed study that quietly
restarts its seed still *looks* right — so the example asserts rather than
prints:

{{ code_block("resume", section="resume") }}

That block has one tab rather than two, and the reason is a gap rather than a
design decision: **the Python binding cannot reopen a study.** `create_study` is
its only entry point and it always creates, so pointing two Python runs at one
journal file produces two studies in it, with the trial numbering starting again
— not a resume. Give the binding a load operation and this example gains a
Python arm.

## Several workers, one study

**In one process**, threads share a handle and are serialised inside it.

**Across processes on a shared filesystem**, the journal backend serialises
writers with a lock file — built from an atomic exclusive create, not from
`flock`, because POSIX record locks are unreliable over NFS. Readers never take
the lock. The lock carries its owner and the time it was taken, so a worker that
dies holding it does not wedge the study: after a grace period any other worker
may break it. Correctness rests on three primitives NFS does guarantee — atomic
exclusive create, atomic rename, and newline framing — and never on atomic
append.

**Across machines without a shared filesystem**, the remote backend is the
answer, and SQLite is not: its write-ahead log is a shared-memory protocol and
does not work over NFS. That is why both file backends exist. The server side of
it is [`atune serve`](../reference/cli.md#atune-serve), which takes a spec of its
own — so what the workers talk to and what actually holds the study stay two
separate decisions.

Whichever you pick, running trials write **heartbeats**, and a trial whose
heartbeat has gone stale can be failed over — returned to the pool and picked up
by a living worker. A dead node costs the trials it had in flight, not the
study.

[Resume and scale](../howto/resume-and-scale.md) is the recipe.

## Writing your own backend

The storage seam is a trait with thirteen methods and a written contract, and
the contract is not left as prose: a **conformance suite** ships behind a cargo
feature, and running it against your backend produces one test per invariant, so
a failure names the invariant you broke rather than saying that the suite
failed. It covers numbering under real thread contention, the transition matrix,
immutability, the parameter-write gate, report ordering, state blobs and the
synchronisation cursor.

Two backends in this repository are themselves customers of it, and one of them
runs the whole suite over TCP. [Extending: storage](../extending/storage.md)
walks through it.

## Where to go next

| If you want to | Go to |
|---|---|
| Keep a study across runs and machines | [Resume and scale](../howto/resume-and-scale.md) |
| Read a stored study | [Inspect a study](../howto/inspect-a-study.md) |
| Look a backend up by type, with its feature gate | [Storage catalogue](../reference/catalog.md#storage-backends) |
| Know what is written into a journal file, record by record | [Journal format](../reference/journal-format.md#the-operations) |
| Open a study in Optuna's dashboard | [Optuna interop](../howto/optuna-interop.md) |
| Implement the trait yourself | [Extending: storage](../extending/storage.md) |
| Understand what resuming preserves, and why | [Determinism](determinism.md) |
