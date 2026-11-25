# Contributing

Use this page for contribution rules and local gates. [Install](../tutorial/install.md)
covers clone setup and toolchains; [Release evidence](release-evidence.md) covers
checks that cannot be proved locally.

## Core project rules

1. **No new unreviewed `unsafe`.** Workspace crates forbid it except for the
   reviewed operations in `atune_py`.
   Any widening needs a soundness argument and focused tests.
1. **Do not panic to report a library failure.** Return `Result` and use
   `thiserror`; `unwrap`/`expect` only in tests or provably-infallible spots
   that carry a comment saying why. User-provided Rust callbacks may unwind
   through library calls; do not catch them unless a specific boundary requires
   it.
1. **`atune_core` stays browser-clean.** `wasm32` code has no clock,
   filesystem, or threads; OS facilities sit behind `system`.
1. **Determinism is a feature.** Every source of randomness is seeded and
   derived, every iteration order is stable.
1. **Public items are documented**, and doc examples compile.
1. **No gate is weakened to make a change pass.** Not with an `#[allow]`, not
   with an `#[ignore]`, not with a wildcard that hides a difference. A gate that
   cannot go red is a gate nobody reads.

Rust follows the [Google Rust Style Guide](https://google.github.io/styleguide/rustguide.html);
automated gates enforce its machine-checkable rules.

## Dependency changes

Every direct dependency needs either a compiled source use or a written reason
in its manifest covering a build script, procedural macro, generated surface,
target-specific path, example, test, or optional feature. Before adding or
removing an edge, inspect the package in its native, WASM, no-default, and
relevant solo-feature configurations; workspace feature unification is not
proof that the edge is necessary or unnecessary.

Pinned `cargo-machete 0.10.1` is the supported inventory and a protected Rust
gate. A reported edge is a review prompt, not automatic deletion: verify the
cases above, make the smallest manifest change, update `Cargo.lock`, then rerun
the affected isolated checks and `cargo machete`. Put a narrowly explained
`package.metadata.cargo-machete.ignored` entry beside a proven false positive;
never silence a whole class. Do not make `cargo udeps` a required gate until the
project has an explicit false-positive policy for build scripts, proc macros,
examples, tests, target dependencies, and optional features. Transitive version
duplicates are upstream graph facts unless a first-party edge can remove them
without changing behavior.

CI actions use reviewed full commit SHAs and exact tool/interpreter versions.
`.github/release/install_pinned_tool.sh` pins upstream release URLs and
SHA-256 digests for `cargo-deny`, `cargo-audit`, `cargo-machete`,
`cargo-llvm-cov` and `trunk` by version and X64/ARM64 architecture, checks the
digest and reported version, then installs into a job-owned `GITHUB_PATH`.
Update proposals require upstream diff and workflow review; version changes
update both workflow variables and helper rows, checking published checksums.
Python docs dependencies start in `docs/requirements.in`; the universal
hash-checked `docs/requirements.txt` and freshness check own resolution.

## The gates

Run all of these before proposing a change. They are ordinary commands, in the
order that fails fastest.

| # | What it checks | Command |
|---|---|---|
| 1 | Formatting, then the style guide's nightly-only import, hex-literal and macro-matcher rules | `cargo fmt --all --check`, then `cargo +nightly-2026-11-24 fmt --all --check -- --config imports_granularity=Module,hex_literal_case=Lower,format_macro_matchers=true` |
| 2 | Lints, warnings as errors | `cargo clippy --workspace --all-targets --all-features -- -D warnings` |
| 3 | Tests, excluding doctests | `cargo test --workspace --all-targets` |
| 4 | Doctests | `cargo test --workspace --doc` |
| 5 | The core without its default features | `cargo test -p atune_core --all-targets --no-default-features` |
| 6 | The storage conformance guide's own examples | `cargo test -p atune_core --features conformance --doc` |
| 7 | The browser target | `cargo check -p atune_core --target wasm32-unknown-unknown --no-default-features`, then the same with `--all-features`, then `cargo check -p atune --target wasm32-unknown-unknown --no-default-features --features remote` |
| 8 | Rustdoc, both feature sets | `RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps`, then the same with `--all-features` |
| 9 | Generated reference pages are current | `cargo dev generate-all --mode check` |
| 10 | Every Rust example runs | `cargo dev run-examples` |
| 11 | Every Python example runs | With the installed wheel, run `python -m pytest examples/python -k 'not cpu_training_example'` in the CPython 3.10 adoption environment and `python -m pytest examples/python -k cpu_training_example` in the CPython 3.12 CPU training environment described below. |
| 12 | Every CLI documentation block runs | `cargo test -p atune_cli --test cli_docs` |
| 13 | Rust and Python agree, bit for bit | `cargo dev check-parity` |
| 14 | The site builds with no warning | `uv run --with-requirements docs/requirements.txt mkdocs build --strict` |
| 15 | The `docs.rs` build succeeds | `CARGO_TARGET_DIR=target/docsrs RUSTDOCFLAGS='--cfg docsrs' cargo +nightly doc -p <crate> --all-features --no-deps`, once per published crate (`atune_core`, `atune_derive`, `atune`, `atune_cli`) — **one invocation each, not one over four**: docs.rs builds crates alone, and a unified build is strictly weaker than the thing this gate predicts |
| 16 | The docs build's own tests pass | `ATUNE_TEST_PYTHON="$VIRTUAL_ENV/bin/python" uv run --with-requirements docs/requirements.txt pytest docs/_build -q`, inside the venv where gate 11's wheel is installed by `maturin build --release` and `uv pip install` (the lifecycle probes refuse a source-checkout import, so `maturin develop` does not suffice) |

The Rust workflow also runs these checks, which are not numbered local gates:

- the `rust_current` job: `cargo fmt`, Clippy and `cargo doc` on Rust 1.100.0,
  plus gate 1's nightly style-guide check
- `git diff --check` against the empty tree, and `cargo package --list` for the
  published crates
- the `secret_scan` job: a checksum-pinned gitleaks over the full history
- `cargo test --locked -p atune_core --doc --no-default-features`
- `cargo clippy --locked -p atune_core --all-targets --no-default-features -- -D warnings`
- `cargo check --locked -p atune --all-targets --no-default-features`
- `cargo clippy --locked -p atune_core --all-targets --target x86_64-pc-windows-msvc -- -D warnings`
  and the same for `-p atune`, then the same two with
  `--target aarch64-apple-darwin`: default features, so the `system` platform
  `cfg` paths, tests included, compile and lint clean for Windows and macOS
  (neither crate enables `sqlite` by default)
- `cargo audit --deny warnings --ignore RUSTSEC-2024-0436 --ignore RUSTSEC-2026-0542`,
  over every package in `Cargo.lock` (`cargo deny` sees only its configured
  targets; the ignores are `deny.toml`'s reviewed advisories), with the
  pinned `cargo-audit` in the workflow's `CARGO_AUDIT`
- `pip-audit --strict --no-deps --disable-pip -r <view>` over all committed Python
  locks. CI audits the Python 3.10.22 and 3.12.16 views of the universal
  locks. It audits the CPU training lock on its only target, Linux X64
  CPython 3.12.16. The PyTorch CPU wheel keeps its upstream SHA-256 install
  pin. Its advisory lookup uses the corresponding public PyTorch release.
  The scanner runs on CPython 3.12.16 from the hash-locked
  `.github/release/pip-audit-requirements.txt`.
- `cargo llvm-cov --locked --workspace --all-features --summary-only --no-fail-fast`
  on `GUI_RUST`, with the pinned `cargo-llvm-cov` in `CARGO_LLVM_COV`: the
  `coverage` job writes the line, region and function totals to the run's step
  summary and never fails the run, because coverage has no floor; read a drop
  there, since no gate catches it. When no totals appear, nothing was
  measured, and the job (never the run) fails to say so

CI checks lock freshness with
`python3 docs/_build/check_requirements_lock.py` (`docs.yml`) and
`python3 .github/release/check_python_locks.py` (`release-staging.yml`).
Both use the UTC cutoff in
`.github/release/python-lock-exclude-newer`, recorded in every lock header.
Advance it in a separate change and regenerate every lock with its recorded
command; a new advisory still fails `deny`.

Also run `cargo check --workspace --all-targets --all-features` as the
workspace-wide all-feature compilation check (with the two GUI exclusions on
1.92.0, as below). PyO3's deprecated
`extension-module` feature is not forwarded through Cargo: maturin sets
`PYO3_BUILD_EXTENSION_MODULE` only for wheel builds, leaving Rust test binaries
able to link libpython.

Keep these distinctions when selecting gates:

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

### Two toolchain lines

Published crates and other workspace members use Rust 1.92 (MSRV). The
unpublished `atune_gui` and `atune_showcase` require Rust 1.95 because egui and
eframe 0.37 do. On 1.92.0, exclude both GUI crates from workspace gates
2, 3, 4, 8 and the all-feature check, then run their checks on 1.95.0:

```sh
cargo +1.92.0 clippy --locked --workspace --exclude atune_gui --exclude atune_showcase --all-targets --all-features -- -D warnings
cargo +1.95.0 clippy --locked -p atune_gui -p atune_showcase --all-targets --all-features -- -D warnings
cargo +1.95.0 test --locked -p atune_gui -p atune_showcase --all-targets
cargo +1.95.0 check --locked -p atune_gui --target wasm32-unknown-unknown --no-default-features
cargo +1.95.0 check --locked -p atune_showcase --target wasm32-unknown-unknown --all-targets
```

CI's `MSRV` jobs exclude them; `rust.yml`'s `gui` job runs their Clippy, tests,
doctests, rustdoc and wasm builds, while `docs.yml` builds the wasm demo on
1.95. Shared dependencies must still build on 1.92: for lockfile changes run
`cargo +1.92.0 check --locked --workspace --exclude atune_gui --exclude
atune_showcase --all-targets --all-features` and gate 7 on 1.92.0.

For the Optuna interop gate, install the isolated CPython 3.10 environment with
`python -m pip install --require-hashes --only-binary=:all: -r .github/release/python-interop-requirements.txt`.
Set `ATUNE_OPTUNA_PYTHON` to its interpreter and run:

```sh
ATUNE_OPTUNA_PYTHON=/path/to/venv/bin/python cargo test --locked -p atune_cli --test optuna_export --test optuna_import --test optuna_rdb -- --ignored
ATUNE_OPTUNA_PYTHON=/path/to/venv/bin/python cargo test --locked -p atune --features optuna-compat,optuna-rdb --lib optuna_compat -- --ignored
ATUNE_OPTUNA_PYTHON=/path/to/venv/bin/python cargo test --locked -p atune --features importance --lib importance::tests::cross_check_against_live_optuna -- --ignored
```

These tests require Optuna 5.1.0 and its import. CI runs them in an owned venv
on the self-hosted release runner. The benchmark guide records the version used
for each published comparison. Refresh locks with
`python3 .github/release/check_python_locks.py`; universal locks record their
Python floor (3.10 unless `PYTHON_FLOORS` raises it).

The CPython 3.10.22 adoption gate installs `python-adoption-requirements.txt`
(Optuna, pandas, Plotly, default importance evaluator, pytest) and runs the
installed wheel against `test_optuna_adapter.py`, `test_optuna_dropin.py` and
`test_optuna_corpus.py` in `crates/atune_py/tests/`.

The three [CPU training examples](../howto/training-callbacks.md) run in Linux
X64 CPython 3.12.16 with the wheel and
`.github/release/python-callback-requirements.txt` (Lightning,
Stable-Baselines3, Gymnasium, CPU PyTorch and plotting dependencies). Both
example environments use hash-locked binary distributions.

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

When fixing a lint, check Clippy on stable, 1.100.0, and the crate's MSRV line:
1.92 for the published crates, 1.95 for `atune_gui` and `atune_showcase`. A
stable suggestion may exceed the MSRV, and a lint expectation may stop firing
on one toolchain; restructure the code when the fix is not portable. The 1.95
Clippy run also lints the workspace crates the GUI crates depend on.

### Command environment

Match CI's toolchain and code generation for comparable results: Rust 1.92.0
(`MSRV`) and 1.95.0 for GUI crates (`GUI_RUST`), without compiler wrappers or
extra `rustflags` (except self-hosted runners sharing Cargo config).
No `rust-toolchain.toml` is checked in, so pin the toolchain and clear
host flags before running gates:

```sh
export RUSTUP_TOOLCHAIN=1.92.0     # or prefix each command: cargo +1.92.0 ...
                                   # (cargo +1.95.0 ... for the GUI crates)
export RUSTFLAGS=                  # set but empty: host-wide rustflags no longer apply
export CARGO_BUILD_RUSTC_WRAPPER=  # no sccache or other compiler wrapper
unset RUSTC_WRAPPER LD_PRELOAD
export CARGO_TARGET_DIR=target
```

Empty `RUSTFLAGS` overrides Cargo's configured `build.rustflags` and
`target.<triple>.rustflags`, removing host codegen flags such as
`-Ctarget-cpu=native`. Link-only flags such as `-Clink-arg=-fuse-ld=mold` may
remain; codegen flags (`-Ctarget-cpu`, `-Ctarget-feature`, `-Copt-level`) may
not. Do not use mold for coverage: its binaries omit profile data, and CI sets the
coverage environment itself. Check Clippy on stable, 1.100.0, and the
crate MSRV (1.92 or 1.95).

On shared or hybrid-core hosts, bound parallelism; `available_parallelism()`
counts SMT siblings and efficiency cores:

```sh
export CARGO_BUILD_JOBS=8   # 8 to 16 on a 32-thread host; fewer under load
export RUST_TEST_THREADS=8
```

Unset interfering `LD_PRELOAD`, use separate `CARGO_TARGET_DIR` values for
concurrent Cargo sweeps, and confirm filtered or ignored runs executed the
expected tests (zero matches can exit successfully). Report timing-test flakes
with their panic text; do not rerun until they pass. Prefer marker files,
events or injected clocks over elapsed-time assertions in new tests.

### CI and hooks

CI splits release checks between `release_gate` (X64 parity and seven sampler
bit pins) and `release_portable` (other portable checks). The `wasm` job checks
the browser target; `gui` checks GUI crates, including wasm32, on 1.95.0; `deny`
runs `cargo deny check advisories bans licenses sources`. `docs.yml` owns Python
examples, both parity arms, `cargo dev check-api-links` (after fresh `cargo
doc`), strict site and per-crate `docs.rs` builds. Locally run the full gate
list; CI splits it across artifacts. Site builds support either Linux CPU
architecture; deploy uses the wheel's architecture.

CI's Python interpreter is CPython 3.10.22, the final 3.10 release and the
`abi3-py310` floor, in every workflow and in the sanitizer build. The
macOS ARM64 and Windows wheel legs use 3.10.11, the last 3.10 release with a
`setup-python` asset for those platforms. The documentation workflow's
`python-3-12` job reruns the installed-wheel regressions on CPython 3.12. It
is optional: `continue-on-error` reports its failure without failing the run,
and no other job waits on it.

One more layer exists beside the gates: **pre-commit hooks**
(`.pre-commit-config.yaml` is the authority; `pre-commit install` turns them
on). They are optional automation, not additional obligations — most mirror
gates 1–4 and 8 — but a few checks live *only* there: the Miri target,
`codespell`, and `mdformat` over the non-`docs/` markdown. The Miri hook runs
the 20-test `atune_core` `snapshot` integration target with
`--no-default-features` and strict provenance on pinned
`nightly-2026-11-24` (rustc 1.102.0-nightly, LLVM 23.1.6); install it with
`rustup component add --toolchain nightly-2026-11-24 miri`. It does not claim
workspace, OS-backed Journal, `faer`, or PyO3 coverage; the ordinary backend
suite, targeted sanitizer, and free-threaded-runtime evidence own those
surfaces. Nothing in this table silently depends on the optional hooks.
The Cargo hooks build, lint, and test the whole workspace on the active
toolchain, so they need Rust 1.95 or newer, and a commit that touches Rust
takes as long as gates 2–4 and 8 together, tens of minutes on a loaded host.
`pre-commit` stashes unstaged changes while it runs: leave tracked files alone
until it finishes, and after a failure check what it left staged before
committing again.
Format Markdown outside `docs/` with the hook's own pinned `mdformat`
(`pre-commit run mdformat --files <file>`): newer `mdformat` releases escape
brackets differently, so a file a newer release accepts can still fail the
hook. `mdformat` never reflows paragraphs; wrap lines by hand.

Hook revisions in `.pre-commit-config.yaml` are frozen to full upstream commit
IDs, with the approved release label in a comment. To refresh one, resolve the
approved tag with `git ls-remote --tags <repository-url> refs/tags/<tag>
'refs/tags/<tag>^{}'` (the `^{}` line for an annotated tag), corroborate the
commit upstream, change only that `rev` and comment, and run
`pre-commit validate-config` plus the affected hooks. Never run
`pre-commit autoupdate`; a version or behavior change needs its own review.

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

### Slow tests

The `slow` CI job runs ignored GP sweeps and heavy benchmark oracles on every
non-PR Rust workflow event. Locally run `cargo test -p atune_bench --release -- --ignored`;
a failure is a regression. See [Release evidence](release-evidence.md) for live
and release-only checks.

Gate 15 needs a nightly toolchain at or above the workspace's Rust version and
runs **without** `-D warnings` on purpose: docs.rs publishes despite warnings,
so the gate asserts only that the build succeeds. Gate 8 enforces rustdoc lints
on stable.

## The parity gate

Gate 13 runs the Rust and Python arms of every pair in `examples/parity.toml`.
Each prints a canonical `atune-parity/1` block (study, seed, trial count,
sampler, and the winning trial's number, value, and parameters); the header and
strings must be byte-equal, keys in the same ascending order, and floats equal as
raw `f64` bits. A failure names the pair, the first differing key, and both bit
patterns. In order:

1. **One arm of a pair changed.** Change the other to the same operation order,
   with no fused multiply-add on either side (`f64::mul_add` has no pre-3.13
   Python counterpart).
1. **A sampler, scheduler, or seed derivation changed on purpose.** Re-bless with
   `ATUNE_BLESS_PARITY=1 cargo dev check-parity --rust-golden` and read the
   golden diff; it is the record of the behavior change.
1. **Only `best.value` differs in the last bits.** Run both arms on one machine:
   `f64::cos` and `math.cos` use the platform libm, and the goldens name the
   platform they were blessed on.
1. **The trial count differs.** A history-dependent sampler or scheduler is
   running in parallel; parity examples using one run with parallelism one.
1. **None of the above.** A real determinism bug; fix it.

Never add a tolerance or delete a pair to quiet the gate. Every Rust and Python
example under `examples/` appears in `examples/parity.toml` as a `[[pair]]` or
an `[[unpaired]]` entry with a reason; an objective that cannot be spelled
identically in both languages may use `compare = "params-only"` (parameters and
trial number bit-equal, value within a declared tolerance), also with a reason.

## Generated pages are not edited

See [`atune_dev`'s generator guide](https://github.com/AndrejOrsula/atune/blob/main/crates/atune_dev/README.md#where-the-sources-of-truth-live)
for output ownership and regeneration. Never hand-edit generated pages.

## Documentation rules

1. Keep guide pages to about 200 hand-written lines; split longer ones.
1. Examples use macros over files in `examples/`; literals may be inline and
   shell sessions fenced.
1. Add a page and its `nav:` entry together; add each example and its
   `parity.toml` entry together.
1. Cap `docs/requirements.in` at four direct dependencies; constrain
   transitive packages in `docs/requirements-constraints.txt`.

Build the site with `uv run --with-requirements docs/requirements.txt mkdocs serve` from an environment that has the wheel installed. Public documentation should cite sources its readers can access.

A crate's `README.md` and its `//!` header are different documents on purpose.
The README is the crate's shop window on crates.io; the `//!` header is the entry
point to its API reference. The one part they share — the quickstart — is two copies
kept in sync by hand.

## Commits, and reporting things

Commit subjects are one imperative sentence saying what changed, such as
`Compact the journal online at format v7` or `Run the coverage job in the guide's command environment`.

Report a bug as a GitHub issue with the smallest reproduction you can manage,
including the version or commit, platform, and whether it reproduces with a
single thread. Report a suspected vulnerability
privately through [GitHub security advisories](https://github.com/AndrejOrsula/atune/security/advisories/new).

## Where to go next

| If you want to | Go to |
|---|---|
| Release-only evidence | [Release evidence](release-evidence.md) |
| What a version number promises | [Versioning and stability](versioning-and-stability.md) |
| What changed | [Changelog](changelog.md) |
| To write a sampler, scheduler or storage backend | [Extending](../extending/sampler.md) |
| To publish your own as a crate | [Publishing a plugin crate](../extending/publishing-a-plugin-crate.md) |
| The determinism contract the parity gate asserts | [Determinism](../concepts/determinism.md) |
