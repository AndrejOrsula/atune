# Storage

Storage holds a study's configuration and trial history. Handles and workers
coordinate through storage, so a study can outlive a process and run across
workers without a coordinator. Durability and multi-worker support depend on
the backend you choose.

## What storage is responsible for

A backend used by a `Study` must preserve these invariants:

- Assign unique, contiguous trial numbers safely across workers; seeds use the
  number.
- Return the study's seed, directions, declared space, resource unit and metric
  names unchanged.
- Give one worker ownership of a running trial. Normal study execution needs
  atomic lifecycle operations and fenced writes; separate CRUD calls cannot
  safely emulate a claim.
- Commit terminal results and retry intent durably and idempotently.
- Enforce `max_trials` atomically across handles and processes. A created trial
  record consumes a slot even if startup fails.

Storage uses an injected `Clock` for its own timestamps; it does not read the
operating-system clock implicitly. Backends may also provide `StudyCatalog` for
atomic creation and lookup by name. A custom backend can omit that optional
capability, but consumers that need it fail explicitly. Storage cannot promise
more durability than its backend provides.

## One storage spec, one study

The CLI and Python binding treat a storage spec as one study: `atune run
--study s.atj` needs no study name. Creating in non-empty storage fails
atomically. Reopen with Python `load_study(...)` or `create_study(...,
load_if_exists=True)`, or with Rust `StudyLocator` and `builder.load(id)`.
A supplied name checks the stored study's identity; it is not a lookup. The
file is the study, so removing it removes the study. At the trait level storage
can hold multiple studies, addressed by `StudyId`; the one-study rule belongs
to these adapters. See [Migrate from Optuna](../howto/migrate-from-optuna.md).

## The backends

The backends share study semantics, but differ in reach, persistence and cost.
The [storage catalogue](../reference/catalog.md#storage-backends) lists types
and required features.

| Backend | Reach and use | Limits |
|---|---|---|
| In memory | Threads in one process; simplest for short runs and tests | Study disappears with the process |
| Journal file | Processes on a shared filesystem; log replay, no daemon, online compaction | Reads replay history; broad summaries materialize it; no indexed queries. NFS support depends on mount-specific testing. |
| SQLite | Workers on one host; indexed queries and SQL tooling | Not for NFS; bundled SQLite requires a C compile; broad summaries may still materialize history. |
| Remote | Workers on separate machines without shared storage; TCP server wraps another backend | Network round trip per operation; no authentication or encryption. Binds to localhost unless configured otherwise. |

Journal files use a canonical head and a sibling `<journal>.d/` data directory;
keep both when copying or deleting a study. Journal caps and format versions
affect append, compaction and compatibility; see the
[journal format](../reference/journal-format.md) and `JournalOptions` before
changing them. A replay applies committed records but still rejects broken
sequences, checksums and invalid state transitions. It does not repeat every
validation a live write performed, so do not hand-edit a journal.

## Naming one

Rust, the CLI and Python select built-in backends with these spec strings:

| Spec | Backend |
|---|---|
| `:memory:` | In memory; default when unspecified |
| `study.atj` | Journal file |
| `study.db`, `study.sqlite`, `study.sqlite3` | SQLite |
| `atune://host:port` | Remote server started with `atune serve` |

A build without the requested backend feature reports an error; it does not
fall back silently. Custom backends can be passed directly to Rust but are not
selected by these CLI or Python spec strings. The remote server command is
[`atune serve`](../reference/cli.md#atune-serve).

## Resuming a study

Open the same durable storage with a later handle to continue trial numbering,
seed and persisted sampler or scheduler state. The
[resume example](../howto/resume-and-scale.md) compares a resumed run with an
uninterrupted run.

## Several workers, one study

Threads sharing one handle are serialized inside it. Across processes, the
journal uses renewable fenced leases; readers do not take the writer lease.
The lease protocol is designed for shared filesystems, but a live NFS test is
the evidence for a particular mount. Old lock files or incomplete lease
revocation may require coordinated cleanup; the journal guide describes these
failure cases.

SQLite is limited to one host and does not work over NFS. For machines without
a shared filesystem, use the remote backend and configure the server's own
storage spec. Remote is a transport layer: its wrapped backend still determines
where the study is stored. Remote atomic imports negotiate V1 or V2 within wire
v5. V2 preserves objective vectors on value-bearing pruned trials; importing
those trials requires a peer with atomic-import V2, while V1-only peers reject
the batch before staging. Lifecycle V4 cannot carry these vectors: terminal
writes return `Unsupported`, and outbox reads report plain `Pruned` while the
trial record retains its values.

A remote `sync` reads bounded pages at a sequence-bound epoch. It is not one
atomic snapshot: pages can represent different points in the study history.
Changes after the pinned epoch are deferred until the next `sync`, which then
returns their latest state.

Built-in backends use heartbeats and ownership epochs for failover. A stale
trial is marked failed and, when requeue is enabled, a replacement may be
created. Memory, Journal and SQLite provide consistent snapshots; a remote
wrapper retains that guarantee when its wrapped backend does. A custom backend
using the default `read_snapshot` may return a best-effort view during
concurrent writes.

## Writing your own backend

The `Storage` trait's conformance suite checks numbering, transitions,
immutability, parameter writes, reports, state and synchronization. A backend
that runs `Study` also needs atomic lifecycle and outbox capabilities; see the
[storage extension guide](../extending/storage.md) for the required suites and
limits of their coverage.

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
