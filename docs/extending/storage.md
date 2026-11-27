# Write a storage backend

Workers coordinate through storage. Run the conformance suites used by the
built-in memory, journal, SQLite, and TCP backends against yours.

## What you are signing up to

The base CRUD/read-model contract requires contiguous race-safe trial numbers,
exact configuration round-trips, single-winner state changes, immutable terminal
trials, cursor-based reads, and typed, versioned side-channel state. Atomic
lifecycle and study-catalog behavior are separate capabilities.

Two read methods have correct but unbounded defaults:
`sync_limited` (one bounded page of changed trials) and `sync_head` (the cursor
a full `sync` would return) both fall back to reading the whole feed. A backend
that keeps a per-study head should override both, because `atune serve` pins
`sync_head` as the read epoch of a paged walk and then calls `sync_limited`
once per page.

**Study-driven trials require `TrialLifecycleStorage` as well as `Storage`.**
The capability comes from `Storage::trial_lifecycle`; without it, `ask` and
`optimize` return `Error::Unsupported`. Do not rebuild reserve, claim, renew, or
fenced writes from separate CRUD calls.

If essential backend state is protected by a mutex and that mutex is poisoned,
return a typed error. Do not inspect or repair the protected state, or substitute
an empty or default value.

Lifecycle writes and staged imports use `ParamWrite` with named `name`,
`distribution`, and `value` fields. This changes Rust construction from a tuple
to a struct literal, but its serialized form remains the historical three-item
tuple. The base `Storage::write_params` method remains tuple-based. Match
`FencedMutation` with a wildcard arm: if an adapter cannot represent a future
operation, return `Error::Unsupported` before changing state.

**Storage never reads the operating-system clock implicitly.** Use timestamps
from the caller or generate them with the supplied `Clock`. See
[Storage](../concepts/storage.md) for the user-facing model.

### Snapshot compatibility

Implementing existing methods without overriding `Storage::read_snapshot`
remains source-compatible. The default is `SnapshotConsistency::BestEffort`, not
an atomic observation. Each pass reads the trial list once with `sync`, calls
`get_state` for each concrete requested scope, and, when requested and supported,
pages the outbox then calls `get_trial` for each record. Unsupported paging or a
record over the page budget falls back to `list_outbox`, which can be unbounded.
This fallback cannot enumerate named-prefix state. `StudySnapshot` makes at most
one additional pass when trial parameters reveal policy names absent from the
immutable configuration.

Exact built-in backends (Memory, Journal, and SQLite) provide the one-epoch
`Atomic` result. A remote wrapper can retain that guarantee only when it wraps
an exact backend; a custom backend using the fallback remains `BestEffort`.
`StudyReader::user_attrs()` is a separate metadata read and is not covered by
the snapshot epoch.

Writable study load and finalization recovery require finalization claim
operations (observe, acquire, renew, release), guarded lifecycle operations, and
bounded outbox paging. Recovery fails closed on unsupported paging or oversized
records. It never falls back to unbounded `list_outbox`. The full-snapshot
fallback above remains a separate best-effort observation path.

Finalization effects are at-least-once across crashes or claim takeover. Make
external effects idempotent using stable effect identities. A live but stalled
owner can lose its fence after recovery observes an unchanged claim for the
recovery grace, so later guarded writes from that owner are rejected.

## The suite is the guide

The repository compiles the suite from
[`crates/atune_core/src/storage/conformance.rs`](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_core/src/storage/conformance.rs).
Add `atune_core` with the `conformance` feature under `[dev-dependencies]`, so
the suite is not included in release builds. Use a path or git dependency until
the first release, as [Install](../tutorial/install.md) explains:
`atune_core = { version = "0.1", features = ["conformance"] }`.

Depend on `atune_core` even if your crate also uses the facade. The facade's
`conformance` feature re-exports `run_all` and individual checks as
`atune::storage::conformance`, but not the root-exported macros. Therefore
`atune::storage_conformance_tests!` does not resolve; the facade's SQLite suite
also names `atune_core`.

Pass a factory returning a *fresh, empty* `Box<dyn Storage>` to
`atune_core::storage_conformance_tests!(factory)`. The macro expands to thirty-six
tests named for their invariants; put it in its own module because it defines
fixed item names. Each check gets a fresh backend and reports the invariant and
observed result on failure. `run_all` runs the same checks in one test.

## A full `Study` backend runs four suites

`storage_conformance_tests!` checks only the base `Storage` trait. A backend
driven by `Study` must also return its `TrialLifecycleStorage` from
`Storage::trial_lifecycle`, and three more macros, defined in
[`crates/atune_core/src/storage/lifecycle_conformance.rs`](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_core/src/storage/lifecycle_conformance.rs),
check that capability. They come from the same `conformance` feature and are
exported at `atune_core`'s root as well. The facade re-exports neither these
macros nor the `lifecycle_conformance` module, so name `atune_core` here too.
Every lifecycle check panics at its first call if `trial_lifecycle` returns
`None`.

| Capability | Suite | Tests |
|---|---|---|
| The base trait: CRUD, contiguous numbering, cursor reads, state blobs, and `StudyCatalog` when present | `atune_core::storage_conformance_tests!` | 36 |
| Budgeted reservation, claim and heartbeat renewal, abandon, `fail_stale`, fenced mutations, terminal writes, pause and epoch-advancing reclaim, and the state-compatibility matrix | `atune_core::lifecycle_conformance_tests!` | 11 |
| Pause that atomically replaces sampler and scheduler state (`FencedMutation::PauseWithState`) | `atune_core::lifecycle_state_conformance_tests!` | 1 |
| The terminal-finalization outbox: `terminal_with_intent`, `advance_outbox`, outbox reads, `create_replacement`, `put_finalized_state`, and `fail_stale` outbox atomicity | `atune_core::outbox_conformance_tests!` | 4 |

Every built-in backend runs all four suites plus backend-specific tests. A
backend without outbox support cannot complete a `Study`. The lifecycle macros
can share a module, and
`atune_core::storage::lifecycle_conformance::run_all` runs all sixteen lifecycle
checks in one test.

The suites do not call finalization claim operations
(`observe_finalization`, `acquire_finalization`,
`renew_finalization`, `release_finalization`), the owned and operation-tagged
writes the study loop issues (`terminal_with_intent_owned`, `mutate_owned`,
`advance_outbox_owned`, and the `*_with_operation` methods), or bounded
`list_outbox_page` reads. A `Study` acquires a finalization claim before it
finalizes a trial, and recovery needs paging, so cover those methods with your
backend's own tests, as each built-in backend does.

## A backend with a location runs two more

A backend whose handles share a *location* (file, database, server) must keep a
study usable across processes and coordinate workers through storage. Two opt-in
macros check this, from the same
`conformance` feature and exported at `atune_core`'s root:

| Promise | Suite | Tests |
|---|---|---|
| An acknowledged write survives a reopen unchanged, a refused one leaves nothing, live handles see each other's commits, and racing handles keep numbering, transitions and catalog creation exact | `atune_core::storage_location_conformance_tests!` | 6 |
| The trial budget and trial ownership hold across handles | `atune_core::lifecycle_location_conformance_tests!` | 2 |

Their factory returns an *opener* for a fresh, empty location,
`Box<dyn Fn() -> Box<dyn Storage>>`, and every call of the opener opens one
more independent handle on it, as a restarted process or a second worker
would. The journal, SQLite and remote backends run both; the in-memory backend
has no location, since its study dies with its handle. Where there are no
threads the racing checks run their handles one after another, so unlike the
base suite's concurrent checks they are never no-ops.

<a id="four-backends-already-run-it"></a>

## The concurrent checks, and how to know they ran

Four checks exercise concurrent catalog creation (when supported), trial
numbering, transitions, and cursor reads with deterministic barriers. They are
no-ops on `wasm32` and in
`--no-default-features` builds; assert `runs_concurrent_checks()` in any build
where concurrency is part of your release checks.

## What the suite deliberately does not check

The suites do not cover crash recovery or visibility between OS processes. All
handles run in the test process. These need backend-specific checks. The journal
backend has separate tests. The suites also do not require unique study names.
If the backend opts into `StudyCatalog`, it
must return a typed conflict for duplicates and atomically create into an empty
catalog. Consumers such as the CLI can then enforce their own one-study-per-file
convention without guessing an ID.

## How a user reaches your backend

By handing it over directly: the study builder takes an `Arc<dyn Storage>`, and
yours goes exactly where a built-in would.

What will *not* pick it up is a spec string. `:memory:`, `study.atj`,
`study.db`/`study.sqlite`/`study.sqlite3` and `atune://host:port` are matched by a closed
function in the facade. The CLI's `--study` flag goes through that function;
Python's `create_study(storage=…)` accepts the same four forms. So an
out-of-tree backend is
usable from Rust and is not reachable from the CLI or from Python — worth
knowing before you plan a deployment around it.

## Where to go next

| If you want to | Go to |
|---|---|
| Understand what storage is responsible for | [Storage](../concepts/storage.md) |
| See what the built-in backends buy and cost | [Storage](../concepts/storage.md), and [Resume and scale](../howto/resume-and-scale.md) |
| Know what is written into a journal file | [Journal format](../reference/journal-format.md) |
| Know which feature carries which backend | [Feature reference](../reference/features.md) |
| Ship it as a crate someone can depend on | [Publish a plugin crate](publishing-a-plugin-crate.md) |
| Read the trait, method by method | [Rust API](../api/rust.md) |
