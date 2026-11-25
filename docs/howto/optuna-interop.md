# Interoperate with Optuna

atune imports and exports Optuna storage formats in either direction. This page
covers moving studies; for source-code changes, see
[Migrate from Optuna](migrate-from-optuna.md).

| Format | What it is | atune direction |
|---|---|---|
| **Journal file** | Optuna append-only JSON operation log | read and write |
| **RDB-sqlite** | Optuna relational database | write only |

## Export an atune study to Optuna

### In Python: an in-memory reading snapshot

Install `atune[optuna]` (Optuna 5), then call
{{ api("atune.optuna.to_optuna_study") }}. It returns an independent
`optuna.Study` backed by `InMemoryStorage`; writes to it do not flow back to
atune. Importing atune does not import Optuna, and calling the adapter without
the extra raises `ImportError`.

{{ code_block("migrate", section="snapshot", languages=["python"]) }}

Optuna history, importance, and Pareto plotting accept the copy. Default
plotting needs Plotly; default importance evaluation needs scikit-learn.

Trials retain order, numbers, distributions, directions, values, user attrs,
and constraints. Categorical choices preserve bool/int/float/string types,
except Python-equal values such as `1` and `True`, which use string labels;
boolean distributions remain boolean. Paused trials map to `RUNNING`;
multi-objective intermediate reports retain objective zero. Timestamps are
fresh; worker, retry, checkpoint, lineage, and per-seed data are omitted. NaN
objectives map to `FAIL` with `atune:original_state` and
`atune:objective_not_finite` attrs. Stop concurrent writers for a consistent
snapshot. Use the file converters for persistent storage.

### File converters

Use `atune export`: `--optuna PATH` writes a journal; `--optuna-rdb PATH`
writes SQLite. With neither, the journal goes to stdout. Both may be given at
once. See the [CLI reference](../reference/cli.md) for the generated command
surface.

Python's {{ api("atune.Study.export_optuna_journal") }} and
{{ api("atune.Study.export_optuna_rdb") }} write the same formats. Both refuse
the study's own files and publish only completed output; neither needs Optuna.

Use RDB output for the dashboard:
`optuna-dashboard sqlite:///PATH` and `optuna.load_study(storage="sqlite:///PATH")`
open it. atune writes Optuna schema 12 (Alembic head `v3.2.0.a`, library stamp
`5.0.0`); Optuna 5.1.0 opens it. Journal timestamps are UTC-aware with six
fractional digits; Optuna 5 loads them as local naive datetimes for the same
instant. RDB stores naive UTC, also converted to local naive datetimes on load.

## Constraints

A trial's canonical vector exports as the Optuna system attr `constraints` in
both formats. Optuna 5 exposes entries through `trial.constraints` as keys
`"0"`, `"1"`, etc.; per-replicate constraints remain in fan payloads.

Import reads this list and Optuna 5's `constraints:<key>` system attrs. Named
entries override matching indices. Decimal keys sort numerically (lexical
ties), then other keys lexically. All non-empty declarations in a study must
have the same key set; inconsistent keys or widths fail with
`Error::Incompatible` before destination mutation. Empty declarations mean
unconstrained. Names become vector positions and are not retained. Legacy
`atune:constraints` user attrs are read when system constraints are absent;
other system attrs are skipped and counted.

## Import an Optuna study into atune

`atune import <journal> --storage <spec>` rebuilds a study through atune
storage. It parses distributions by parameter, retains categorical JSON types
and Python `str()` labels, decodes Optuna's non-finite string tokens, and
reports imported/skipped counts.

Python's {{ api("atune.import_optuna_journal") }} takes a path and storage spec;
{{ api("atune.OptunaImportReport") }} returns the counts and skip notes.
Keyword-only `max_source_bytes`, `max_line_bytes`, `max_operations`, and
`max_model_entries` set import limits (`None` keeps defaults).
`journal_max_records` and `journal_max_bytes` set destination journal caps
and reject non-journal storage. Reopen with `atune.load_study(storage)`, passing
the caps again if the journal exceeds defaults.

The importer also reads **rustuna 0.1.1** journals: `user_attr_str` values stay
strings, decimal `system_attr_str` constraints become numbers, and companion
`{"rustuna": null}` maps are ignored. `DISCARD_TRIALS` (op 10) is validated,
skipped, and counted; discarded trials remain visible as in Optuna 5 and
rustuna's default replay. Malformed operations abort. Empty parameter names
fail with `Error::Incompatible`.

atune writes but does not read Optuna RDB. Export an RDB study to a journal in
Optuna first.

## What does not survive the round trip

Losses are counted where possible:

- **Timestamps:** reset to import time.
- **Pruned values:** retained across backends and exports. An `atune://` server
  with atomic-import V1 refuses a value-bearing pruned batch before writing;
  remote lifecycle writes also refuse it. Remote outbox reads report plain
  `Pruned` while retaining values. See [Storage](../concepts/storage.md).
- **Paused state:** exports as `RUNNING`, the nearest Optuna equivalent.
- **Worker/retry and multi-seed structure:** dropped; Optuna has no counterpart.
- **Wide integers:** Optuna stores parameters as `f64`, so integers above
  `2^53` may change on round trip.
- **Open search-space policy:** each trial's actual distribution exports, but
  open bounds, limits, and growth settings do not. Re-import is a closed study.
- **NaN objectives:** become failed trials with a note attribute. NaN
  intermediate values use Optuna's native encoding. Regression tests load both
  through real Optuna; a naive NaN can make Optuna reject the whole database.

## What verifies this page

Generated CLI docs and integration tests cover import/export with SHA-256-pinned
Optuna 5.0.0 and rustuna 0.1.1 fixtures. The ignored real round-trip gate uses
CPython 3.10 and .github/release/python-interop-requirements.txt; set
`ATUNE_OPTUNA_PYTHON` and run the [interop gate](../project/contributing.md#the-gates).
It requires Optuna 5.1.0 and checks constrained exports and warning-free
NSGA-II/TPE continuation. The Python adapter tests exercise snapshot and
import/export with Optuna 5.1.0. CPU callbacks use a separate CPython 3.12 lock.

## Next

- [Migrate from Optuna](migrate-from-optuna.md) — map the Python APIs.
- [Inspect a study](inspect-a-study.md) — atune's viewers.
- [Feature reference](../reference/features.md) — `optuna-compat` and
  `optuna-rdb`.
- [Storage](../concepts/storage.md) — the import storage seam.
