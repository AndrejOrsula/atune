# Contributing

This page is the operational half of the project: the gates a change has to
pass, how to run each one, and what to do when one of them reddens. It assumes
you have a clone; [Install](../tutorial/install.md) covers getting one and what
toolchain it needs.

Everything here is runnable locally. There is no gate that only exists in CI.

## Core project rules

1. **No new unreviewed `unsafe`.** Workspace crates forbid it except
   `atune_py`, which sets `unsafe_code = "deny"` and documents its two binding
   invariants at the operation sites. Any widening needs a soundness argument
   and focused tests.
1. **No panics on library paths.** `Result` and `thiserror`; `unwrap`/`expect`
   only in tests or provably-infallible spots that carry a comment saying why.
1. **`atune_core` stays browser-clean.** No clock, no filesystem, no threads in
   what compiles for `wasm32`; everything that needs an operating system sits
   behind the `system` feature.
1. **Determinism is a feature.** Every source of randomness is seeded and
   derived, every iteration order is stable.
1. **Public items are documented**, and doc examples compile.
1. **No gate is weakened to make a change pass.** Not with an `#[allow]`, not
   with an `#[ignore]`, not with a wildcard that hides a difference. A gate that
   cannot go red is a gate nobody reads.

## The gates

Run all of these before proposing a change. They are ordinary commands, in the
order that fails fastest.

| # | What it checks | Command |
|---|---|---|
| 1 | Formatting | `cargo fmt --all --check` |
| 2 | Lints, warnings as errors | `cargo clippy --workspace --all-targets --all-features -- -D warnings` |
| 3 | Tests, excluding doctests | `cargo test --workspace --all-targets` |
| 4 | Doctests | `cargo test --workspace --doc` |
| 5 | The core without its default features | `cargo test -p atune_core --all-targets --no-default-features` |
| 6 | The storage conformance guide's own examples | `cargo test -p atune_core --features conformance --doc` |
| 7 | The browser target | `cargo check -p atune_core --target wasm32-unknown-unknown --no-default-features` |
| 8 | Rustdoc, both feature sets | `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`, then the same with `--all-features` |
| 9 | Generated reference pages are current | `cargo dev generate-all --mode check` |
| 10 | Every Rust example runs | `cargo dev run-examples` |
| 11 | Every Python example runs | `pytest examples/python`, after `maturin develop --release -m crates/atune_py/Cargo.toml` |
| 12 | Every CLI documentation block runs | `cargo test -p atune_cli --test cli_docs` |
| 13 | Rust and Python agree, bit for bit | `cargo dev check-parity` |
| 14 | The site builds with no warning | `uv run --with-requirements docs/requirements.txt mkdocs build --strict` |
| 15 | The `docs.rs` build succeeds | `CARGO_TARGET_DIR=target/docsrs RUSTDOCFLAGS='--cfg docsrs' cargo +nightly doc -p atune_core -p atune_derive -p atune -p atune_cli --all-features --no-deps` |

Four traps in that list, each of which has cost this project a bug:

- **`--all-targets` excludes doctests.** Gates 3 and 4 are two commands because
  one of them cannot do both jobs.
- **`--no-default-features` must be per package.** Workspace-wide, feature
  unification through another member turns the flag into a no-op.
- **A doctest inside a feature-gated module is invisible without the feature**,
  which is why gate 6 exists as its own line.
- **All-on and all-off do not cover the single-feature combinations.** A bug can
  live in exactly one feature set; CI runs the combinations individually, and so
  should you if you touched feature-gated code.

Gate 14 has a precondition: the Python API reference is produced by *importing*
the module, so the build needs an activated virtual environment with the wheel in
it. Without one it fails on that page rather than skipping it.

### Three tiers, and which one you owe

The fifteen gates above are the **fast tier**: everything a change is expected
to pass before it is proposed, on any machine, with no special hardware. Two
more tiers exist, and confusing them is how a suite ends up either
untrustworthy or unrunnable.

| Tier | What is in it | Who runs it, and when | What a failure means |
|---|---|---|---|
| **fast** | the fifteen gates above | every change, locally and in the `release_gate` and `wasm` CI jobs | a regression; fix before proposing |
| **slow** | the `#[ignore]`d GP sweep and the heavy benchmark oracles — kept out of the fast loop by their *cost*, not by their prerequisites | the `slow` CI job, on every push to `main` and on demand; locally with `cargo test -p atune_bench --release -- --ignored` | a real regression: nothing here depends on a machine outside the runner |
| **live** | the environment-gated suites — the journal's real shared filesystem case (`ATUNE_NFS_DIR`) and the four real-Oniro cases (`ONIRO_CLI`) | the `live` CI job, dispatched manually onto a runner that actually has both; never on a schedule | either a real regression *or* a changed external contract — read the retained logs before deciding which |

The live tier is manual on purpose. A hosted runner has neither a shared
filesystem nor an Oniro binary, so a scheduled run would fail for the wrong
reason every time and teach everyone to ignore it. The job refuses to start
without both prerequisites rather than reporting a pass it did not earn, and it
retains its logs for ninety days — an environment-gated claim is only worth the
evidence that survives the machine that produced it.

Gate 15 deliberately does not pass `-D warnings`: `docs.rs` reports warnings and
publishes anyway, so the question is whether the build succeeds. It needs a
nightly toolchain at or above the workspace's Rust version.

## The parity gate

Gate 13 is the one that is unusual enough to need its own instructions.

**What it asserts.** Each pair listed in `examples/parity.toml` has a Rust arm
and a Python arm. Both print a canonical `atune-parity/1` block at the end of the
run — study, seed, trial count, sampler, and the winning trial's number, value
and parameters. The gate runs both and requires the blocks to match: the header
byte-equal, the same keys in ascending order, string fields byte-equal, and float
fields **equal as raw `f64` bits** after parsing. That is atune's determinism
contract, asserted across the binding boundary.

**How to run it.**

- `cargo dev check-parity` runs both arms of every pair. It needs the wheel
  built, so run `maturin develop --release -m crates/atune_py/Cargo.toml` first.
- `cargo dev check-parity --rust-golden` runs only the Rust arms and compares
  each against a committed golden file. No Python needed, which is why this half
  runs in the fast per-push gate.
- `cargo dev run-examples` runs every example, paired or not.

**When it reddens.** The failure names the pair, the first differing key, and
both values with their bit patterns. Work through these in order:

1. **You changed one arm of a pair.** Change the other. The two programs are
   idiomatic in their own language but arithmetically identical: same operation
   order, and no fused multiply-add on either side, because `f64::mul_add` has no
   pre-3.13 Python counterpart and the fused and unfused spellings agree only for
   particular inputs.
1. **You changed a sampler, scheduler or seed derivation on purpose.** Then every
   pair's numbers move together, and the Rust goldens are stale by design.
   Re-bless them with `ATUNE_BLESS_PARITY=1 cargo dev check-parity --rust-golden`
   and **read the diff** — that file is the record of the change in behaviour.
   Never bless without reading it.
1. **Only `best.value` differs, in the last bits, and you changed neither arm.**
   Check that both arms ran on the same machine. `f64::cos` and `math.cos` both
   defer to the platform's C library, which is not required to be correctly
   rounded, so a cross-machine comparison is a statement about libm rather than
   about atune. The goldens name the platform they were blessed on.
1. **The trial count differs.** Something is history-dependent and running in
   parallel. A parity example that uses a history-dependent sampler or scheduler
   must run with a parallelism of one: the interleaving decides the history, and
   the history decides the answer.
1. **Neither arm changed and neither of the above applies.** That is a real
   determinism bug, and it is the outcome the gate exists for. Do not paper over
   it.

**What you may not do.** Do not add a tolerance to make a comparison pass. Do not
delete a pair to make the gate quiet: every example under `examples/` must appear
in `examples/parity.toml`, either as a `[[pair]]` or as an `[[unpaired]]` entry
**with a reason**, and a file in neither is a parse error. If an objective
genuinely cannot be spelled identically in both languages, the pair downgrades to
`compare = "params-only"` — parameters and trial number still bit-equal, the value
to a declared tolerance — and that mode requires a reason too, which is rendered
on the example's own page.

## Generated pages are not edited

Seven pages under `reference/` and the Python type stub are written by
`cargo dev generate-all`, from the code's own registries: the `clap` command
tree, the `[features]` tables, the error enum, the sampler and scheduler
catalogues. They carry begin/end pragmas, and gate 9 fails when a checked-in file
has drifted.

So: never hand-edit a generated page. Change the code, then run
`cargo dev generate-all --mode write` and commit both. Adding a new generated
page is one `GeneratedDoc` implementation plus one line in the driver — no
documentation edit is needed for a new sampler, flag or feature, which is the
point.

## Documentation rules

The guide is held to five rules, and they are what keep it from rotting:

1. **No page over 200 lines of hand-written source.** A page that outgrows it
   splits, or delegates to a reference page.
1. **No code block in a page.** Every fenced block is a macro call that pulls a
   real file out of `examples/`, so a page cannot contain code that CI does not
   run. Short literals — `cargo add atune`, a manifest line — go in a code span
   instead.
1. **Adding a page is one file plus one `nav:` line** in `mkdocs.yml`. A page
   that is not in the nav fails the build, and so does a nav entry with no page.
1. **Adding an example is one file per language**, plus its `parity.toml` entry.
1. **`docs/requirements.txt` names four direct dependencies, and that is a cap.**
   Every addition is a maintenance liability and a supply-chain edge.

Build the site with `uv run --with-requirements docs/requirements.txt mkdocs serve` from an environment that has the wheel installed. The internal design
corpus under `earlier design notes/` is excluded from the site on purpose: it is written
for implementers, and no published doc comment or crate front page may cite it,
because a reader of `docs.rs` or PyPI cannot open it.

A crate's `README.md` and its `//!` header are different documents on purpose.
The README is the crate's shop window on crates.io; the `//!` header is the entry
point to its API reference. The one part that would drift — the quickstart — is a
shared snippet included by both.

## Commits, and reporting things

Commit messages follow the repository's existing convention: a type and scope,
then what changed — `docs(guide): …`, `feat(core): …`, `fix(cli): …`.

Report a bug as a GitHub issue with the smallest reproduction you can manage,
including the version or commit, the platform, and whether it reproduces with a
single thread. Report a suspected vulnerability
privately through [GitHub security advisories](https://github.com/AndrejOrsula/atune/security/advisories/new).

## Where to go next

| If you want to | Go to |
|---|---|
| What a version number promises | [Versioning and stability](versioning-and-stability.md) |
| What changed | [Changelog](changelog.md) |
| To write a sampler, scheduler or storage backend | [Extending](../extending/sampler.md) |
| To publish your own as a crate | [Publishing a plugin crate](../extending/publishing-a-plugin-crate.md) |
| The determinism contract the parity gate asserts | [Determinism](../concepts/determinism.md) |
