# Contributing

This page is the operational half of the project: the gates a change has to
pass, how to run each one, and what to do when one of them reddens. It assumes
you have a clone; [Install](../tutorial/install.md) covers getting one and what
toolchain it needs.

Everything here is runnable locally. There is no gate that only exists in CI.

## Core project rules

1. **No new unreviewed `unsafe`.** Workspace crates forbid it except
   `atune_py`, which sets `unsafe_code = "deny"` and documents its four
   hand-written binding operations at the operation sites. Any widening needs a
   soundness argument and focused tests.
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

## Dependency changes

Every direct dependency needs either a compiled source use or a written reason
in its manifest covering a build script, procedural macro, generated surface,
target-specific path, example, test, or optional feature. Before adding or
removing an edge, inspect the package in its native, WASM, no-default, and
relevant solo-feature configurations; workspace feature unification is not
proof that the edge is necessary or unnecessary.

Pinned `cargo-machete 0.9.2` is the supported inventory and a protected Rust
gate. A reported edge is a review prompt, not automatic deletion: verify the
cases above, make the smallest manifest change, update `Cargo.lock`, then rerun
the affected isolated checks and `cargo machete`. Put a narrowly explained
`package.metadata.cargo-machete.ignored` entry beside a proven false positive;
never silence a whole class. Do not make `cargo udeps` a required gate until the
project has an explicit false-positive policy for build scripts, proc macros,
examples, tests, target dependencies, and optional features. Transitive version
duplicates are upstream graph facts unless a first-party edge can remove them
without changing behavior.

CI actions use reviewed full commit SHAs; tool and interpreter inputs use exact
versions. Automated update proposals still require review of the upstream diff
and the affected workflow before the pin moves. Python documentation inputs are
declared in `docs/requirements.in`; the universal, hash-checked
`docs/requirements.txt` and its freshness check own the resolved graph.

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
| 15 | The `docs.rs` build succeeds | `CARGO_TARGET_DIR=target/docsrs RUSTDOCFLAGS='--cfg docsrs' cargo +nightly doc -p <crate> --all-features --no-deps`, once per published crate (`atune_core`, `atune_derive`, `atune`, `atune_cli`) — **one invocation each, not one over four**: docs.rs builds crates alone, and a unified build is strictly weaker than the thing this gate predicts |

Four traps in that list, each of which has cost this project a bug:

- **`--all-targets` excludes doctests.** Gates 3 and 4 are two commands because
  one of them cannot do both jobs.
- **`--no-default-features` must be per package.** Workspace-wide, feature
  unification through another member turns the flag into a no-op.
- **A doctest inside a feature-gated module is invisible without the feature**,
  which is why gate 6 exists as its own line.
- **All-on and all-off do not cover the single-feature combinations.** A bug can
  live in exactly one feature set; CI runs the combinations individually — ten
  solo-feature test runs today — and so should you if you touched feature-gated
  code.

The fast tier is slightly wider than the table: CI's per-push jobs also run
`cargo dev check-api-links` (after a fresh `cargo doc`), `cargo dev
check-lints`, `cargo dev check-guide-links`, `cargo deny check advisories bans
licenses sources` (pinned `cargo-deny`), the facade's no-default leg, and the
GUI's `wasm32` check. Every one is an ordinary local command; they sit outside
the table only because the fifteen above are the ones every change owes, while
these fire on the subsystems they guard.

One more layer exists beside the gates: **pre-commit hooks**
(`.pre-commit-config.yaml` is the authority; `pre-commit install` turns them
on). They are optional automation, not additional obligations — most mirror
gates 1–4 and 8 — but a few checks live *only* there: the Miri target,
`codespell`, and `mdformat` over the non-`docs/` markdown. The Miri hook runs
the 20-test `atune_core` `snapshot` integration target with
`--no-default-features` and strict provenance on pinned
`nightly-2026-07-26`; install it with
`rustup component add --toolchain nightly-2026-07-26 miri`. It does not claim
workspace, OS-backed Journal, `faer`, or PyO3 coverage; the ordinary backend
suite, targeted sanitizer, and free-threaded-runtime evidence own those
surfaces. Nothing in this table silently depends on the optional hooks.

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
| **fast** | the fifteen gates above, plus the CI extras listed after the traps | every change, locally and in the `release_gate` and `wasm` CI jobs | a regression; fix before proposing |
| **slow** | the `#[ignore]`d GP sweep and the heavy benchmark oracles — kept out of the fast loop by their *cost*, not by their prerequisites | the `slow` CI job, on every push to `main` and on demand; locally with `cargo test -p atune_bench --release -- --ignored` | a real regression: nothing here depends on a machine outside the runner |
| **live** | the environment-gated suites — the journal's real shared filesystem case (`ATUNE_NFS_DIR`) and the four real-Oniro cases (`ONIRO_CLI`) | the `live` CI job, dispatched manually onto a runner that actually has both; never on a schedule | either a real regression *or* a changed external contract — read the retained logs before deciding which |

The live tier is manual on purpose. A hosted runner has neither a shared
filesystem nor an Oniro binary, so a scheduled run would fail for the wrong
reason every time and teach everyone to ignore it. The job refuses to start
without both prerequisites rather than reporting a pass it did not earn. The
self-hosted runner supplies `ATUNE_NFS_DIR`, `ONIRO_CLI`, `ONIRO_REPO`, and
`GYMNASIUM_RS_REPO`; the dispatch supplies the full expected Oniro and
gymnasium_rs commits. The preflight requires a Linux `nfs` or `nfs4` mount and
clean sibling trees at those commits, then retains the environment manifest,
explicit exit codes, logs, and Oniro run roots for ninety days. An
environment-gated claim is only worth the evidence that survives the machine
that produced it.


## Evidence outside local gates

Local green output does not prove these surfaces:

| Surface | Prerequisite | Required evidence |
|---|---|---|
| Real NFS | Linux; readable `/proc/self/mountinfo`; an absolute, canonicalizable, writable `ATUNE_NFS_DIR` whose filesystem type is exactly `nfs` or `nfs4` | Mount identity, commit, six-worker × 25-trial ignored-test log, explicit exit code |
| Real Oniro | Unix; executable `ONIRO_CLI`; clean Oniro and gymnasium_rs trees at explicitly expected commits | Binary SHA-256, sibling commits/status, schema-1 four-test log, explicit exit code, retained roots |
| Hosted platform matrix | Linux x86_64/aarch64, macOS x86_64/aarch64, and Windows x86_64 native runners | Full gate logs, five native wheel installs, and production `manylinux_2_17` proof |
| Hosted CI/Pages | Maintainer-enabled protected runs; registered workflows; `gh-pages` deployment configured for the repository's final name and site URL | Run IDs, immutable artifacts, deployment commit, and public URL checks |
| Fresh advisories | An online isolated advisory index | Exact cargo-deny version, index revision, lockfile, and full standard-fetch report; protected rerun remains a release gate |
| Crate/wheel/sdist artifacts | Locally buildable artifacts | Isolated consumer installs/imports and a deterministic manifest |
| Publication/signing/rollback | Explicit maintainer authorization | Registry receipts, signatures or provenance, and a staging rollback rehearsal |

Gate 15 needs a nightly toolchain at or above the workspace's Rust version,
and runs **without** `-D warnings` deliberately (decided 2026-08-26): docs.rs
reports warnings and publishes anyway, so the gate asserts what docs.rs will
actually do — the build succeeds — and adding the flag would couple it to
nightly's evolving lint set. Lint enforcement lives in gate 8, whose stable
rustdoc runs `-D warnings` on both feature sets.

## The parity gate

Gate 13 is unusual enough to need its own page:
[the parity gate](parity-gate.md) — what bit-for-bit equality asserts, how to
run both halves, the five causes of a red in the order to check them, and what
you may not do to make it quiet.

## Generated pages are not edited

Seven pages under `reference/`, the three Python type stubs, and `docs/api_links.yml`
are written by `cargo dev generate-all`, from the code's own registries: the `clap` command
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
