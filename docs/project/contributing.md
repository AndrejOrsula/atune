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
| 11 | Every Python example runs | `python -m pytest examples/python`, after `maturin develop --release -m crates/atune_py/Cargo.toml` |
| 12 | Every CLI documentation block runs | `cargo test -p atune_cli --test cli_docs` |
| 13 | Rust and Python agree, bit for bit | `cargo dev check-parity` |
| 14 | The site builds with no warning | `uv run --with-requirements docs/requirements.txt mkdocs build --strict` |
| 15 | The `docs.rs` build succeeds | `CARGO_TARGET_DIR=target/docsrs RUSTDOCFLAGS='--cfg docsrs' cargo +nightly doc -p <crate> --all-features --no-deps`, once per published crate (`atune_core`, `atune_derive`, `atune`, `atune_cli`) — **one invocation each, not one over four**: docs.rs builds crates alone, and a unified build is strictly weaker than the thing this gate predicts |

Also run `cargo check --workspace --all-targets --all-features` as the
workspace-wide all-feature compilation check. Do not run
`cargo test --workspace --all-features`: `atune_py/extension-module` makes the
test binary un-linkable; Clippy and this check cover all-feature compilation.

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

### Numerical validation

For numerical work, pin each non-trivial algorithm with a multi-step exact
golden computed independently in the test body, and inject equation errors to
prove the test catches them. A quality claim needs a 64-or-more seed sweep with
headroom below the measured rate; lead ignored demonstrations with a
seed-independent structural claim. Put a compared optimum off every warmup or
QMC point, and give each “beats baseline” oracle a differential arm and a
regression bite. Test sign invariance by comparing `Maximize(v)` with
`Minimize(-v)` for bit-identical decisions. Study harnesses must call
`Sampler::after_trial` for complete, failed, and pruned trials. Pair benchmark
tables by seed, compare only problems every arm ran, share ranks on ties, and
exclude reparameterized duplicates. Preserve valid evaluation order and RNG
draws; a changed seeded trajectory needs review, and regenerating a golden is
not a repair.

When fixing a lint, check Clippy on stable, 1.98.0, and the 1.92 MSRV. A stable
suggestion may exceed the MSRV, and a lint expectation may stop firing on one
toolchain; restructure the code when the fix is not portable.

### Command environment

Three command-use traps apply across local runs:

- If an ambient `LD_PRELOAD` interferes with a command, run it with
  `env -u LD_PRELOAD`.
- Give concurrent Cargo sweeps separate `CARGO_TARGET_DIR` values.
- Read the test summary for filtered or ignored runs and confirm the expected
  cases actually ran; zero matching tests can still exit successfully.

### CI and hooks

The Rust workflow's `release_gate` and `wasm` jobs run the Rust checks, including
the per-push extras `cargo dev check-lints`, `cargo dev check-guide-links`, the
facade's no-default leg, and the GUI's `wasm32` check; its `deny` job runs
`cargo deny check advisories bans licenses sources` (pinned `cargo-deny`). The
documentation workflow owns Python examples, both arms of parity,
`cargo dev check-api-links` (after a fresh `cargo doc`), the strict site build,
and the per-crate `docs.rs` builds. Run the full gate list locally; CI jobs split those checks
across their required build artifacts.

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

Hook revisions in `.pre-commit-config.yaml` are frozen to full upstream commit
IDs; the comments retain the approved release labels. To refresh one, select
the approved release tag and inspect its first-party ref before editing:

```console
git ls-remote --tags <repository-url> refs/tags/<tag> 'refs/tags/<tag>^{}'
```

Use the tag line for a lightweight tag or the `^{}` line for an annotated tag,
then corroborate the resulting commit on the repository's release or commit
page. Update only that `rev` and its release comment, and run
`pre-commit validate-config` plus the affected hooks on disposable fixture
files, using a read-only/check mode where the hook supports one. Do not run
`pre-commit autoupdate`, choose a newer release, or change hook entries as part
of a pin refresh; a version or behavior change needs separate review.

Gate 14 has a precondition: the Python API reference is produced by *importing*
the module, so the build needs an activated virtual environment with the wheel in
it. Without one it fails on that page rather than skipping it.

The installed-wheel Python regression gate covers active-run ownership and
canonical constrained analysis. After building and installing the candidate
wheel into the current environment, run from the repository root with that same
interpreter:

`PYTHONPATH= python -m pytest crates/atune_py/tests/test_installed_wheel.py crates/atune_py/tests/test_canonical_analysis.py -q`

`python -m pytest` keeps collection and the tests' isolated child processes on
the wheel interpreter, and a package-location assertion rejects a source-tree
import.

### Python ownership safety runtimes

Release evidence only: these runs complement the installed-wheel gate and add
no supported wheel. Record the source identity, interpreter and toolchain
versions, exact command, test count, and diagnostics; keep evidence outside the
checkout. A successful `--no-run` build is preparation, not evidence. Never set
`LSAN_OPTIONS=exitcode=0` (with this runtime it also makes an address error exit
zero), never suppress a whole library, and never subtract aggregate leak totals.

**Embedded Rust tests under AddressSanitizer** (Linux x86_64; pinned
`nightly-2026-07-26` with `rust-src`; a CPython with its development library and
the declared NumPy). This instruments Rust only, not CPython or NumPy, so it is
complementary evidence, not whole-process proof; keep `extension-module` off:

```sh
env -u LD_PRELOAD CARGO_TARGET_DIR=target/python-asan CARGO_BUILD_JOBS=2 \
  PYO3_PYTHON=/absolute/path/to/python RUSTFLAGS=-Zsanitizer=address \
  cargo +nightly-2026-07-26 test --locked -Zbuild-std \
  --target x86_64-unknown-linux-gnu -p atune_py --lib -- --test-threads=1
```

**Installed-wheel lifecycle probe**
(`crates/atune_py/tests/safety/lifecycle.py`): fixed-work create/run/drop
cycles covering callback and objective failures, stop, abandoned trials, queue
ownership, parallel workers, and NumPy exports, with bounded post-warmup growth.
Run it from a disposable directory with absolute paths:

```sh
env -u LD_PRELOAD -u PYTHONHOME -u PYTHONPATH -u PYTHONMALLOC \
  OPENBLAS_NUM_THREADS=1 timeout 120 /absolute/path/to/wheel-venv/bin/python -I \
  /absolute/path/to/atune/crates/atune_py/tests/safety/lifecycle.py --allocator pymalloc --cycles 64 --warmup 8 \
  --output /absolute/path/to/evidence/lifecycle.json
```

Keep both `--negative-control` and `--negative-growth-control` results; each
must exit nonzero for its own reason. Repeat with `PYTHONMALLOC=malloc`,
`--allocator malloc`, and `-s` instead of `-I` (isolated mode ignores
`PYTHONMALLOC`). Under the sanitizer interpreter use `--allocator sanitizer
--memory-observer none`; traced growth is then unavailable, so both traced runs
stay required.

**Sanitizer interpreter.** `.github/release/build_python_safety_runtime.sh`
builds an isolated ASan CPython (`--without-pymalloc`) without touching the host
Python. Select a matching Clang with `--cc`/`--cxx`, a dedicated compiler library
directory with `--compiler-library-path` (not `LD_LIBRARY_PATH`), and an absent
or empty `--output`. Its exit proves preparation and native controls only.
`--disable-float-freelist` is for allocation-origin investigation and needs
fresh captures and controls.

**Classify captures** with the actual captured exit status:

```sh
python .github/release/check_python_safety.py \
  --log /absolute/path/to/evidence/raw.stderr --exit-status 1 \
  --identity /absolute/path/to/evidence/identity.json \
  --baseline /absolute/path/to/evidence/reviewed-baseline.json \
  --completion /absolute/path/to/evidence/completion.json \
  --stdout /absolute/path/to/evidence/raw.stdout
```

A clean report needs status zero. A leak-only report may keep status one only
with a reviewed exact-stack baseline and identity-bound completion evidence; the
checker never writes a baseline, and an empty one accepts no leaks. Acceptance
runs use
`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:abort_on_error=0:fast_unwind_on_malloc=0`
with `LSAN_OPTIONS` unset (record `null` in `runtime.options`); slow unwinding
is required to resolve frames through NumPy. Unresolved signatures cannot enter
a baseline.

**Free-threaded ownership run.** Build a `cp314-cp314t-*` safety wheel (not
`cp310-abi3-*`; this does not change the release matrix):

```sh
env -u LD_PRELOAD CARGO_BUILD_JOBS=2 maturin build --locked --manifest-path crates/atune_py/Cargo.toml \
  --interpreter /absolute/path/to/python3.14t --compatibility linux --target-dir target/python-free-threaded \
  --out /absolute/path/to/empty-wheel-output
```

Confirm `cp314-cp314t-*` in the wheel's `WHEEL` metadata, install that exact
artifact with `--no-deps` into a disposable free-threaded environment, and check
`sysconfig.get_config_var("Py_GIL_DISABLED") == 1`, that `atune` imports from
inside that environment, and, after the import, `not sys._is_gil_enabled()`.
Then run the ownership scenarios (no
NumPy) from any pytest environment:

```sh
env -u LD_PRELOAD PYTHONPATH= ATUNE_TEST_PYTHON=/absolute/path/to/free-threaded-venv/bin/python \
  /absolute/path/to/pytest-venv/bin/python -m pytest crates/atune_py/tests/test_installed_wheel.py -q
```

### Three tiers, and which one you owe

The fifteen numbered gates above are the **fast tier**: what every change passes
before it is proposed, on any machine, with no special hardware. The additional
workspace-wide all-feature check is also required.

| Tier | What is in it | Who runs it, and when | What a failure means |
|---|---|---|---|
| **fast** | the fifteen numbered gates above, the all-feature compilation check, and the CI extras above | locally for every change; Rust checks in `release_gate`/`wasm` and Python, parity, site, and `docs.rs` checks in the documentation workflow | a regression; fix before proposing |
| **slow** | the `#[ignore]`d GP sweep and the heavy benchmark oracles — kept out of the fast loop by their *cost*, not by their prerequisites | the `slow` CI job on every non-PR Rust workflow event (pushes to `main` and `dev`, and manual dispatch); locally with `cargo test -p atune_bench --release -- --ignored` | a real regression: nothing here depends on a machine outside the runner |
| **live** | the environment-gated suites — the journal's real shared filesystem case (`ATUNE_NFS_DIR`) and the four real-Oniro cases (`ONIRO_CLI`) | the `live` CI job, dispatched manually onto a runner that actually has both; never on a schedule | either a real regression *or* a changed external contract — read the retained logs before deciding which |

The live tier is manual on purpose: a scheduled run on a runner without those
prerequisites would fail for the wrong reason. The job refuses to start without
a Linux `nfs`/`nfs4` mount and clean Oniro and gymnasium_rs trees at the
dispatched commits, and retains manifests, exit codes, logs, and run roots for
ninety days. The commands are `ATUNE_NFS_DIR=/absolute/nfs/scratch cargo test
--locked -p atune_core --test journal_nfs -- --ignored --nocapture` and
`ONIRO_CLI=/absolute/oniro cargo test --locked -p atune_oniro --test
oniro_spike -- --ignored --nocapture`; local substitutes do not close these
evidence rows.

## Evidence outside local gates

Local green output does not prove these surfaces:

| Surface | Prerequisite | Required evidence |
|---|---|---|
| Real NFS | Linux; readable `/proc/self/mountinfo`; an absolute, canonicalizable, writable `ATUNE_NFS_DIR` whose filesystem type is exactly `nfs` or `nfs4` | Mount identity, commit, six-worker × 25-trial ignored-test log, explicit exit code |
| Real Oniro | Unix; executable `ONIRO_CLI`; clean Oniro and gymnasium_rs trees at explicitly expected commits | Binary SHA-256, sibling commits/status, supported schema-1/schema-2 four-test log, explicit exit code, retained roots |
| Self-hosted platform matrix | Linux x86_64/aarch64, macOS x86_64/aarch64, and Windows x86_64 native self-hosted runners | Full gate logs, five native wheel installs, and production `manylinux_2_17` proof |
| Hosted CI/Pages | Maintainer-enabled protected runs; final repository/site identity; Pages source set to GitHub Actions; `github-pages` environment allows the authorized default branch or release tag | Run IDs, immutable complete-version artifact, deployment commit, and public URL checks |
| Fresh advisories | An online isolated advisory index | Exact cargo-deny version, index revision, lockfile, and full standard-fetch report; protected rerun remains a release gate |
| Crate/wheel/sdist artifacts | Locally buildable artifacts | Isolated consumer installs/imports and a deterministic manifest |
| Publication/signing/rollback | Explicit maintainer authorization | Registry receipts, signatures or provenance, and a staging rollback rehearsal |

All CI execution requires explicit self-hosted routing. Native jobs retain
their OS/architecture requirements; missing runners are unavailable evidence,
not permission to fall back to GitHub-hosted machines or Linux-only checks.
Cross-compilation proves a target build, not native wheel imports or platform
permissions. Linux manylinux wheel jobs additionally require `docker-build`
and a successful Docker preflight. Fork pull requests cannot execute on these
persistent runners. Canonical Pages deployment still requires an eligible
runner and workflow in the canonical repository.

Gate 15 needs a nightly toolchain at or above the workspace's Rust version and
runs **without** `-D warnings` on purpose: docs.rs publishes despite warnings,
so the gate asserts only that the build succeeds. Gate 8 enforces rustdoc lints
on stable.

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

1. **Guide pages stay short.** Aim for 200 lines of hand-written source; a page
   that grows well past it splits, or delegates to a reference page.
1. **No hand-written program code in a guide page.** Every code example is a
   macro call that pulls a real file out of `examples/`, so a page cannot
   contain code that CI does not run. Short literals — `cargo add atune`, a
   manifest line — go in a code span; shell sessions may be fenced.
1. **Adding a page is one file plus one `nav:` line** in `mkdocs.yml`. A page
   that is not in the nav fails the build, and so does a nav entry with no page.
1. **Adding an example is one file per language**, plus its `parity.toml` entry.
1. **`docs/requirements.in` names four direct dependencies, and that is a cap.**
   Every addition is a maintenance liability and a supply-chain edge.

Build the site with `uv run --with-requirements docs/requirements.txt mkdocs serve` from an environment that has the wheel installed. Internal design notes are excluded from the site. Published guides should link only to sources readers can access.

A crate's `README.md` and its `//!` header are different documents on purpose.
The README is the crate's shop window on crates.io; the `//!` header is the entry
point to its API reference. The one part they share — the quickstart — is two copies
kept in sync by hand.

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
