# Resume and scale a study

Reopen the file to continue a study after its process exits. Workers on the same storage share trials; a shared journal needs no coordinator.

## Give the study a file

{{ code_block("resume", section="resume") }}

Open the same storage and study to resume. Rust's budget counts all trials. If
60 of 100 are done, set the limit to 100. Python's `optimize(n_trials=...)`
counts only the current call, so request 40. A timeout or `Study.stop()` blocks
new trials; in-flight trials finish and are recorded.

Rust reopens with `open_storage(spec)` and `builder().load(id)`. A single-study
journal uses id `0`. Python uses `atune.load_study(spec)` or
`create_study(..., load_if_exists=True)`. In both adapters, each spec identifies
[one study](../concepts/storage.md#one-storage-spec-one-study).

## Prove the resume was exact

{{ code_block("resume", section="check") }}

The example compares twenty resumed trials with forty uninterrupted trials
using `f64::to_bits`, so it catches last-bit differences. Storage implementers
should use the [conformance suite](../concepts/storage.md).

## Add workers

- **Threads:** set `parallelism(n)` on the builder. History-dependent samplers or schedulers may then produce different trials. See [Determinism](../concepts/determinism.md).
- **Processes:** run multiple `atune run` commands against the same journal. Storage assigns trial numbers safely.
- **Machines:** run `atune serve --storage <spec>` and connect clients using `atune://host:port`. Python can use `atune.create_study(storage="atune://host:port", load_if_exists=True)` or `atune.load_study(...)`.

`atune serve` uses plaintext TCP without authentication or TLS. Any reachable
peer can read and modify every study. Bind beyond
loopback only on a trusted network or through an authenticated tunnel. The [feature reference](../reference/features.md)
documents `remote`.

With `system`, recovery may reclaim a held finalization claim after its exact
observation stays unchanged for three seconds of local monotonic time. It polls
nominally every 100 ms. A live but stalled callback can lose its write fence;
later guarded writes are rejected. Finalization callbacks may run more than
once after a crash or takeover. Give external effects stable identities and
make them idempotent; exactly-once effects are not guaranteed.

## Structural costs to plan for

See [Storage](../concepts/storage.md#the-backends) for journal write amplification and observer refresh costs.

## What breaks when you scale

- A lost worker leaves its in-flight trials `Running` until `fail_over_stale` marks them `Failed` and may enqueue replacements, depending on policy.
- `atune serve` is a single point of failure. It is not a replicated store.

## Next

- [Storage](../concepts/storage.md): backend requirements.
- [Inspect a study](inspect-a-study.md): read results while workers run.
- [Tune any program](tune-any-program.md): run or resume from the CLI.
