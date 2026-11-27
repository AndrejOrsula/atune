# Interoperate with Optuna

Use these commands and adapters to move studies between atune and Optuna.
For source-code changes, see
[Migrate from Optuna](migrate-from-optuna.md).

| Format | What it is | atune direction |
|---|---|---|
| **Journal file** | Optuna append-only JSON operation log | read and write |
| **RDB-sqlite** | Optuna relational database | write only |

## Export an atune study to Optuna

### In Python: an in-memory reading snapshot

Install `atune[optuna]` with Optuna 5, then call
{{ api("atune.optuna.to_optuna_study") }} for an independent `optuna.Study`
backed by `InMemoryStorage`. Writes do not flow back to atune. Importing atune
does not import Optuna; calling the adapter without the extra raises
`ImportError`.

{{ code_block("migrate", section="snapshot", languages=["python"]) }}

Use the copy for history, importance, and Pareto plots. Plotting needs Plotly;
default importance evaluation needs scikit-learn.

The copy preserves trial order and numbers, distributions, directions, values,
user attrs and constraints. Categories keep bool/int/float/string types, using
string labels for Python-equal values such as `1` and `True`. Paused trials map
to `RUNNING`. Multi-objective intermediate reports keep objective zero only.
Boolean distributions stay boolean.
Snapshots use fresh timestamps and omit worker, retry, checkpoint, lineage and
per-seed data. NaN objectives map to `FAIL` with `atune:original_state` and
`atune:objective_not_finite` attrs. Stop concurrent writers while taking a
snapshot. Use file converters for persistent storage.

### File converters

Run `atune export --optuna PATH` to write a journal or `--optuna-rdb PATH` to
write SQLite. With neither option, the journal goes to stdout; you can pass both
to write both formats. See the [CLI reference](../reference/cli.md).

Python's {{ api("atune.Study.export_optuna_journal") }} and
{{ api("atune.Study.export_optuna_rdb") }} write the same formats. They refuse
the study's own files and publish only completed output; Optuna is not needed.

Open RDB output with `optuna-dashboard sqlite:///PATH` or
`optuna.load_study(storage="sqlite:///PATH")`. Atune writes Optuna schema 12
(Alembic head `v3.2.0.a`, library stamp `5.0.0`); Optuna 5.1.0 opens it.
Journal timestamps are UTC-aware with six fractional digits; Optuna 5 loads
them as local naive datetimes for the same instant. RDB stores naive UTC, also
converted to local naive datetimes on load.

## Constraints

A trial's canonical constraint vector exports as the `constraints` system attr
in both formats. Optuna 5 exposes entries as `trial.constraints` keys `"0"`,
`"1"`, etc.; per-replicate constraints remain in fan payloads.

Import reads this list and Optuna 5's `constraints:<key>` system attrs. Named
entries override matching indices. Decimal keys sort numerically (lexical
ties), then other keys lexically. Non-empty declarations must share a key set;
inconsistent keys or widths fail with `Error::Incompatible` before mutation.
Empty declarations mean unconstrained. Names become vector positions and are
discarded. If system constraints are absent, legacy `atune:constraints` user
attrs are read; other system attrs are skipped and counted.

## Import an Optuna study into atune

Run `atune import <journal> --storage <spec>` to rebuild the study in atune
storage. The importer parses distributions by parameter, preserves categorical
JSON types and Python `str()` labels, decodes Optuna's non-finite tokens, and
reports imported and skipped trial counts.

Python's {{ api("atune.import_optuna_journal") }} takes a path and storage spec;
{{ api("atune.OptunaImportReport") }} returns counts and skip notes. Set
keyword-only `max_source_bytes`, `max_line_bytes`, `max_operations`, and
`max_model_entries` to change import limits (`None` keeps defaults).
`journal_max_records` and `journal_max_bytes` set destination caps and reject
non-journal storage. Reopen with `atune.load_study(storage)` and pass the caps
again if the journal exceeds defaults.

The importer reads **rustuna 0.1.1** journals: `user_attr_str` values stay
strings, decimal `system_attr_str` constraints become numbers, and companion
`{"rustuna": null}` maps are ignored. It validates, skips, and counts
`DISCARD_TRIALS` (op 10); discarded trials remain visible as in Optuna 5 and
rustuna's default replay. Malformed operations abort, and empty parameter
names fail with `Error::Incompatible`.

atune writes but does not read Optuna RDB. Export an RDB study to a journal in
Optuna first.

<a id="what-does-not-survive-the-round-trip"></a>
## Round-trip limits

Where possible, losses are counted:

- **Timestamps:** reset to import time.
- **Pruned values:** retained across backends and exports. An `atune://` server
  with atomic-import V1 refuses a value-bearing pruned batch before writing,
  as do remote lifecycle writes. Remote outbox reads report plain `Pruned`
  while retaining values. See [Storage](../concepts/storage.md).
- **Paused state:** exports as `RUNNING`, the nearest Optuna equivalent.
- **Worker/retry and multi-seed structure:** dropped; Optuna has no counterpart.
- **Wide integers:** Optuna stores parameters as `f64`, so integers above
  `2^53` may change on round trip.
- **Open search-space policy:** each trial's actual distribution exports, but
  open bounds, limits, and growth settings do not. Re-import is a closed study.
- **NaN objectives:** become failed trials with a note attribute. NaN
  intermediate values use Optuna's encoding. Real Optuna tests load both; a
  naive NaN can make Optuna reject the whole database.

<a id="what-verifies-this-page"></a>

## Tested versions

Compatibility tests use pinned Optuna 5.0.0 and rustuna 0.1.1 test data. The
round-trip tests require CPython 3.10, Optuna 5.1.0 and the dependencies in
`.github/release/python-interop-requirements.txt`. Set
`ATUNE_OPTUNA_PYTHON` and run the [Optuna interop checks](../project/contributing.md#checks).
They cover constrained exports and NSGA-II/TPE continuation. Adapter tests
also cover snapshots and import/export with Optuna 5.1.0. CPU callbacks use a
separate CPython 3.12 lock.

## Next

- [Migrate from Optuna](migrate-from-optuna.md)
- [Inspect a study](inspect-a-study.md)
- [Feature reference](../reference/features.md)
- [Storage](../concepts/storage.md)
