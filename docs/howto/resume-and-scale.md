# Resume and scale a study

A file-backed study survives process exit. Workers using the same storage participate in the same study; no separate coordinator is needed for a shared journal.

## Give the study a file

{{ code_block("resume", section="resume") }}

Resume by opening the same storage and study. Rust's trial budget counts all trials in the study: if 60 of 100 ran, keep the budget at 100. Python's `optimize(n_trials=...)` counts trials for that call, so request the 40 remaining. A timeout or `Study.stop()` starts no new trial; an in-flight trial finishes and is recorded.

Rust reopens with `open_storage(spec)` and `builder().load(id)`; a single-study journal uses id `0`. Python uses `atune.load_study(spec)` or `create_study(..., load_if_exists=True)`. Both adapters keep [one study per spec](../concepts/storage.md#one-storage-spec-one-study).

## Prove the resume was exact

{{ code_block("resume", section="check") }}

The example compares twenty resumed trials with forty uninterrupted trials using `f64::to_bits`, so it detects last-bit differences. Storage implementers should use the [conformance suite](../concepts/storage.md).

## Add workers

- **Threads:** use `parallelism(n)` on the builder. History-dependent samplers or schedulers may no longer reproduce trial-for-trial; see [Determinism](../concepts/determinism.md).
- **Processes:** run multiple `atune run` commands against the same journal. Storage assigns trial numbers safely.
- **Machines:** run `atune serve --storage <spec>` and connect clients using `atune://host:port`. Python can use `atune.create_study(storage="atune://host:port", load_if_exists=True)` or `atune.load_study(...)`.

`atune serve` uses plaintext TCP with no authentication or TLS. Any reachable peer can read and modify every study. Bind beyond loopback only on a trusted network or through an authenticated tunnel. See the [feature reference](../reference/features.md) for `remote`.

With `system`, recovery may reclaim a held finalization claim only after its exact observation stays unchanged for three seconds of local monotonic time (nominal 100 ms polling). A live but stalled callback can then lose its write fence; later guarded writes are rejected. Finalization callbacks may run more than once after a crash or takeover, so give external effects stable identities and make them idempotent; exactly-once effects are not guaranteed.

## Structural costs to plan for

See [Storage](../concepts/storage.md#the-backends) for journal write amplification and observer refresh costs.

## What breaks when you scale

- [Determinism](../concepts/determinism.md#where-determinism-stops) explains history-dependent sampling.
- A lost worker leaves its in-flight trials `Running` until `fail_over_stale` marks them `Failed` and may enqueue replacements, depending on policy.
- `atune serve` is a single point of failure, not a replicated store.

## Next

- [Storage](../concepts/storage.md) — backend requirements.
- [Inspect a study](inspect-a-study.md) — read results while workers run.
- [Tune any program](tune-any-program.md) — run or resume from the CLI.
