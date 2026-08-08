# Storage

A study lives in storage, not in the handle you built it with. That is the
single idea this page exists to install, because almost everything else follows
from it: a study survives the process that created it, several workers can drive
one study at once, and there is **no coordinator process** — storage is the only
thing workers coordinate through.

## What storage is responsible for

Storage is not a passive log. Five of its duties are correctness requirements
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
- **Exactly one owner per running trial.** Study execution uses the atomic
  lifecycle capability: reserve, claim, and renew return an owner/epoch token,
  and every ownership-scoped write checks that token. Raw CRUD retains its
  compare-and-set interface for compatibility, but Study never emulates an
  atomic claim with separate raw writes.
- **Terminal work is recoverable.** Terminal outcome, error text, seam state,
  and retry/requeue intent are committed with a durable idempotent outbox.
  Replaying completed work is a no-op.
- **Trial budgets are global.** Reserving and creating a trial under
  `max_trials` is one atomic storage operation. The limit counts durable trial
  records across handles and processes, including a record whose later startup
  fails.

Storage never reads the operating-system clock implicitly. Backends use an
injected `Clock` for storage-owned timestamps, while caller timestamps remain
explicit. Tests can therefore drive time deterministically. Lease expiry never
compares wall-clock readings from two different workers.

Study names are deliberately not unique. Built-in backends expose the optional
`StudyCatalog` capability for atomic create-if-empty, deterministic listing,
and exact-name lookup; duplicate names return a typed conflict rather than an
arbitrary identity. Consumers such as the CLI and Python layer their
one-study-per-spec policy on that catalog. A third-party backend may omit the
capability, but adapters then fail explicitly instead of probing numeric IDs.
Storage also cannot promise durability beyond what the chosen backend provides.

## One storage spec, one study

**A storage spec names exactly one study.** That is the rule the CLI and the Python
binding hold you to, and it is worth stating on its own because a reader arriving
from a tool whose storage is a *registry* of studies will otherwise assume the wrong
model and find out by miscounting trials.

There is no registry because nothing needs one. A study's identity is the spec you
opened, so `atune tune --study s.atj` needs no `--study-name`, an
`atune://host:port` worker needs no lookup step, and there is no name to collide
over. Four things follow, and each is a promise rather than a limitation:

- **Creating a study in a non-empty storage is an error**, not a second study.
  The empty check and the insertion are one atomic operation, so two processes
  racing to create cannot both win — and neither gets a study that renumbers its
  trials from zero while looking like a resume.
- **Reopening is a separate verb**: `atune.load_study(spec)` from Python,
  `create_study(..., load_if_exists=True)` for a script that both creates and
  resumes, `StudyLocator` plus `builder().load(id)` from Rust.
- **A name is a check, not a lookup.** Passing one verifies that the study in the
  spec is the study you meant, and mismatching says which name is actually there.
- **There is no `get_all_study_names` and no `delete_study`**, because there is
  nothing to enumerate and the file is the study. Removing a study is removing its
  storage.

**What is true one layer down**, since the two are easy to conflate: the `Storage`
trait itself is a **multi-study** CRUD seam and always was — a `StudyId` addresses a
study, and a backend may hold several. The one-study rule is an *adapter* policy
layered on the optional `StudyCatalog` capability described above, which is what
makes the empty check atomic and the name lookup exact. A backend that holds several
studies is legal, and the Python binding refuses it explicitly rather than choosing
one; a backend that omits the catalog fails with a typed unsupported error rather
than probing `StudyId(0)`. Migrating from a tool with a study registry starts at
[Migrate from Optuna](../howto/migrate-from-optuna.md).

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

Both tabs do the same thing, and neither names a study id: the spec is the
identity, exactly as [above](#one-storage-spec-one-study).

## Several workers, one study

**In one process**, threads share a handle and are serialised inside it.

**Across processes on a shared filesystem**, the journal backend serialises
writers with a renewable fenced directory lease, not `flock`, because POSIX
record locks are unreliable over NFS. Readers never take the lease. A claim
contains a nonce and renewable epoch; a contender may reclaim it only after the
same complete claim stays unchanged for one grace period on the contender's
local monotonic clock. A generation-bound append ticket prevents a late old
writer from publishing after takeover. Pre-lease lock files are diagnosed but
never auto-broken; coordinated cleanup is required before mixing old and new
writers. The real-NFS ignored test is the evidence boundary for a mount's
exclusive-create and atomic-rename behavior.

**Across machines without a shared filesystem**, the remote backend is the
answer, and SQLite is not: its write-ahead log is a shared-memory protocol and
does not work over NFS. That is why both file backends exist. The server side of
it is [`atune serve`](../reference/cli.md#atune-serve), which takes a spec of its
own — so what the workers talk to and what actually holds the study stay two
separate decisions.

Whichever you pick, running trials write **heartbeats**. Failover requires the
same owner/epoch/heartbeat observation to remain unchanged for one sweeper-local
grace period, then atomically records one failed outcome and durable replacement
intent when requeue is enabled. A renewal racing that commit leaves either the
live owner intact or exactly one complete stale failure.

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
