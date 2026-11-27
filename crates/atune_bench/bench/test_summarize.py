"""Regression tests for the committed benchmark documentation render."""

import argparse
import copy
import hashlib
import importlib.util
import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("summarize", HERE / "summarize.py")
SUMMARIZE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(SUMMARIZE)


class PublicBenchmarkTableTests(unittest.TestCase):
    def setUp(self):
        self.summary_path = HERE / "summary.json"
        self.docs_path = HERE.parent.parent.parent / "docs/explanation/benchmarks.md"
        self.summary = json.loads(self.summary_path.read_text())

    def expected_block(self, summary=None):
        return SUMMARIZE.render_public_ackley_table(
            summary or self.summary,
            source_digest="artifact-digest",
        )

    def test_round_trip_preserves_narrative_and_check_accepts_generated_block(self):
        document = self.docs_path.read_text()
        generated = self.expected_block()
        rendered = SUMMARIZE.replace_public_ackley_table(document, generated)
        begin = document.index(SUMMARIZE.PUBLIC_ACKLEY_BEGIN)
        end = document.index(SUMMARIZE.PUBLIC_ACKLEY_END, begin)

        self.assertTrue(rendered.startswith(document[:begin]))
        self.assertTrue(
            rendered.endswith(document[end + len(SUMMARIZE.PUBLIC_ACKLEY_END) :])
        )
        self.assertTrue(SUMMARIZE.public_ackley_table_matches(rendered, generated))
        self.assertEqual(
            rendered,
            SUMMARIZE.replace_public_ackley_table(rendered, generated),
        )

    def test_in_memory_artifact_mutation_is_drift(self):
        document = SUMMARIZE.replace_public_ackley_table(
            self.docs_path.read_text(), self.expected_block()
        )
        mutated = copy.deepcopy(self.summary)
        key = "atune-auto\tsigopt/evalset/Ackley(dim=6)"
        mutated["cells"][key]["mean_solver_seconds"] += 1.0
        mutated_block = self.expected_block(mutated)

        self.assertNotEqual(mutated_block, self.expected_block())
        self.assertFalse(SUMMARIZE.public_ackley_table_matches(document, mutated_block))

    def test_write_then_check_round_trip_uses_artifact_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            docs_path = Path(directory) / "benchmarks.md"
            summary_path = Path(directory) / "summary.json"
            document = self.docs_path.read_text()
            start = document.index(SUMMARIZE.PUBLIC_ACKLEY_BEGIN)
            end = document.index(SUMMARIZE.PUBLIC_ACKLEY_END, start)
            table = "\n".join(
                line
                for line in document[start:end].splitlines()
                if not line.startswith("<!--")
            )
            docs_path.write_text(
                document[:start]
                + table
                + document[end + len(SUMMARIZE.PUBLIC_ACKLEY_END) :]
            )
            summary_path.write_bytes(self.summary_path.read_bytes())

            self.assertTrue(
                SUMMARIZE.update_public_ackley_doc(summary_path, docs_path, write=True)
            )
            self.assertTrue(
                SUMMARIZE.update_public_ackley_doc(summary_path, docs_path, write=False)
            )
            self.assertIn(
                hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                docs_path.read_text(),
            )

    def test_unknown_generated_doc_block_is_not_silently_ignored(self):
        document = SUMMARIZE.replace_public_ackley_table(
            self.docs_path.read_text(), self.expected_block()
        )
        document += "\n<!-- BEGIN GENERATED BENCHMARK TABLE: future-block -->\n"

        self.assertFalse(
            SUMMARIZE.public_ackley_table_matches(document, self.expected_block())
        )
        with self.assertRaises(ValueError):
            SUMMARIZE.replace_public_ackley_table(document, self.expected_block())

    def test_empty_generated_doc_label_fails_closed(self):
        source_digest = hashlib.sha256(self.summary_path.read_bytes()).hexdigest()
        generated = SUMMARIZE.render_public_ackley_table(
            self.summary,
            source_digest=source_digest,
        )
        document = self.docs_path.read_text() + (
            "\n<!-- BEGIN GENERATED BENCHMARK TABLE: -->\n"
        )

        self.assertFalse(SUMMARIZE.public_ackley_table_matches(document, generated))
        with self.assertRaises(ValueError):
            SUMMARIZE.replace_public_ackley_table(document, generated)

    def test_cross_problem_table_is_derived_and_mutation_drifts(self):
        source_digest = hashlib.sha256(self.summary_path.read_bytes()).hexdigest()
        generated = SUMMARIZE.render_public_cross_problem_table(
            self.summary,
            source_digest=source_digest,
        )
        document = self.docs_path.read_text()
        self.assertTrue(
            SUMMARIZE.public_benchmark_tables_match(
                document,
                SUMMARIZE.render_public_benchmark_blocks(
                    self.summary,
                    source_digest=source_digest,
                ),
            )
        )

        mutated = copy.deepcopy(self.summary)
        key = "atune-auto\tsigopt/evalset/Ackley(dim=2)"
        mutated["cells"][key]["finals"][0] += 100.0
        mutated_block = SUMMARIZE.render_public_cross_problem_table(
            mutated,
            source_digest=source_digest,
        )

        self.assertNotEqual(generated, mutated_block)
        self.assertFalse(
            SUMMARIZE.public_benchmark_tables_match(
                document,
                SUMMARIZE.render_public_benchmark_blocks(
                    mutated,
                    source_digest=source_digest,
                ),
            )
        )

    def test_provenance_collection_uses_injected_commands_and_environment(self):
        sha = "a" * 40
        python_probe = {
            "executable": "/opt/bench/bin/python",
            "version": "3.10.12",
            "cmaes": "0.13.0",
            "kurobako": "0.2.1",
            "numpy": "2.2.6",
            "optuna": "4.9.0",
            "scipy": "1.15.3",
        }

        def run(command):
            command = tuple(command)
            if command == ("git", "-C", "/tmp/bench", "rev-parse", "HEAD"):
                return sha + "\n"
            if command == ("git", "-C", "/tmp/bench", "status", "--porcelain"):
                return ""
            if command == ("rustc", "--version", "--verbose"):
                return "rustc 1.98.0 (abc 2026-08-01)\nhost: x86_64-unknown-linux-gnu\n"
            if command == ("kurobako", "--version"):
                return "kurobako 0.2.10\n"
            if command[:2] == ("/opt/bench/bin/python", "-c"):
                return json.dumps(python_probe)
            raise AssertionError(f"unexpected command: {command!r}")

        provenance = SUMMARIZE.collect_provenance(
            repo_root=Path("/tmp/bench"),
            run_command=run,
            environment={"PYTHON": "/opt/bench/bin/python"},
            now=datetime(2026, 9, 3, 12, 34, 56, 789000, tzinfo=timezone.utc),
            platform_info={
                "os": "Linux",
                "arch": "x86_64",
                "kernel": "6.8.0-test",
            },
            cpuinfo_text="processor : 0\nmodel name : Test CPU 9000\n",
            cpu_count=16,
        )

        self.assertEqual(provenance["schema"], 1)
        self.assertEqual(provenance["timestamp_utc"], "2026-09-03T12:34:56.789000Z")
        self.assertEqual(provenance["git_sha"], sha)
        self.assertFalse(provenance["git_dirty"])
        self.assertEqual(provenance["os"], "Linux")
        self.assertEqual(provenance["arch"], "x86_64")
        self.assertEqual(provenance["kernel"], "6.8.0-test")
        self.assertEqual(provenance["cpu_model"], "Test CPU 9000")
        self.assertEqual(provenance["cpu_count"], 16)
        self.assertIn("rustc 1.98.0", provenance["rust_toolchain"])
        self.assertEqual(
            provenance["python"],
            {
                "executable": "/opt/bench/bin/python",
                "version": "3.10.12",
            },
        )
        self.assertEqual(provenance["packages"]["optuna"], "4.9.0")
        self.assertEqual(provenance["packages"]["scipy"], "1.15.3")
        self.assertEqual(provenance["packages"]["cmaes"], "0.13.0")
        self.assertEqual(provenance["packages"]["numpy"], "2.2.6")
        self.assertEqual(provenance["packages"]["kurobako"], "0.2.1")
        self.assertEqual(provenance["kurobako_binary"], "0.2.10")

    def test_provenance_absence_is_explicit_and_legacy_render_labels_unavailable(self):
        def unavailable(_command):
            return None

        provenance = SUMMARIZE.collect_provenance(
            repo_root=Path("/tmp/bench"),
            run_command=unavailable,
            environment={},
            now=datetime(2026, 9, 3, tzinfo=timezone.utc),
            platform_info={"os": "", "arch": "", "kernel": ""},
            cpuinfo_text="",
            cpu_count=None,
        )

        self.assertIsNone(provenance["git_sha"])
        self.assertIsNone(provenance["git_dirty"])
        self.assertIsNone(provenance["os"])
        self.assertIsNone(provenance["arch"])
        self.assertIsNone(provenance["kernel"])
        self.assertIsNone(provenance["cpu_model"])
        self.assertIsNone(provenance["cpu_count"])
        self.assertIsNone(provenance["rust_toolchain"])
        self.assertIsNone(provenance["python"]["executable"])
        self.assertTrue(all(value is None for value in provenance["packages"].values()))

        legacy = copy.deepcopy(self.summary)
        legacy["provenance"].pop("environment", None)
        block = SUMMARIZE.render_public_ackley_table(
            legacy,
            source_digest="artifact-digest",
        )
        self.assertIn('"git_sha":"unavailable"', block)
        self.assertIn(
            '"python":{"executable":"unavailable","version":"unavailable"}', block
        )

    def test_provenance_malformed_metadata_stays_unavailable(self):
        def malformed(command):
            if command[:2] == ("/opt/bench/bin/python", "-c"):
                return "[]"
            return None

        provenance = SUMMARIZE.collect_provenance(
            repo_root=Path("/tmp/bench"),
            run_command=malformed,
            environment={},
            now=datetime(2026, 9, 3, tzinfo=timezone.utc),
            platform_info={},
            cpuinfo_text="",
            cpu_count=None,
            python_executable="/opt/bench/bin/python",
            kurobako_version="not-a-version",
        )

        self.assertEqual(
            provenance["python"],
            {
                "executable": None,
                "version": None,
            },
        )
        self.assertTrue(all(value is None for value in provenance["packages"].values()))
        self.assertIsNone(provenance["kurobako_binary"])

    def test_injected_cpu_metadata_does_not_fall_back_to_host(self):
        provenance = SUMMARIZE.collect_provenance(
            repo_root=Path("/tmp/bench"),
            run_command=lambda _command: None,
            environment={},
            now=datetime(2026, 9, 3, tzinfo=timezone.utc),
            platform_info={},
            cpuinfo_text="not a cpuinfo record",
            cpu_count=0,
        )

        self.assertIsNone(provenance["cpu_model"])
        self.assertIsNone(provenance["cpu_count"])

    def test_provenance_marks_nonempty_git_status_dirty(self):
        def status(command):
            if tuple(command) == ("git", "-C", "/tmp/bench", "status", "--porcelain"):
                return " M tracked-file\n"
            return None

        provenance = SUMMARIZE.collect_provenance(
            repo_root=Path("/tmp/bench"),
            run_command=status,
            environment={},
            now=datetime(2026, 9, 3, tzinfo=timezone.utc),
            platform_info={},
            cpuinfo_text="",
            cpu_count=None,
            kurobako_version="0.2.10",
        )

        self.assertTrue(provenance["git_dirty"])

    def test_provenance_can_use_source_snapshot_without_git_commands(self):
        sha = "b" * 40

        def unexpected_git(command):
            if command and command[0] == "git":
                raise AssertionError(f"git command should not run: {command!r}")
            return None

        provenance = SUMMARIZE.collect_provenance(
            repo_root=Path("/tmp/bench"),
            run_command=unexpected_git,
            environment={},
            now=datetime(2026, 9, 3, tzinfo=timezone.utc),
            platform_info={},
            cpuinfo_text="",
            cpu_count=None,
            git_sha=sha,
            git_dirty=False,
            kurobako_version="0.2.10",
        )

        self.assertEqual(provenance["git_sha"], sha)
        self.assertFalse(provenance["git_dirty"])

    def test_legacy_render_does_not_invent_harness_version(self):
        legacy = copy.deepcopy(self.summary)
        legacy["provenance"].pop("environment", None)

        args = type(
            "ReplayArgs",
            (),
            {"kurobako_version": None, "run_date": ""},
        )()

        self.assertEqual(
            SUMMARIZE.build_meta(legacy, args)["kurobako_version"],
            "(unavailable)",
        )

    def test_partial_environment_does_not_invent_harness_version(self):
        partial = copy.deepcopy(self.summary)
        partial["provenance"]["environment"] = {"schema": 1}

        args = type(
            "ReplayArgs",
            (),
            {"kurobako_version": "0.2.10", "run_date": ""},
        )()

        self.assertEqual(
            SUMMARIZE.build_meta(partial, args)["kurobako_version"],
            "(unavailable)",
        )

    def test_summary_authority_checks_all_generated_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary_path = root / "summary.json"
            artifact_dir = root / "artifacts"
            docs_path = root / "benchmarks.md"
            artifact_dir.mkdir()
            shutil.copy2(self.summary_path, summary_path)
            shutil.copy2(summary_path, artifact_dir / "summary.json")
            shutil.copy2(HERE / "benchmark.html", artifact_dir / "benchmark.html")
            shutil.copy2(self.docs_path, docs_path)

            self.assertEqual(
                SUMMARIZE.generated_output_mismatches(
                    summary_path, artifact_dir, docs_path
                ),
                [],
            )

            (artifact_dir / "summary.json").write_text("stale")
            (artifact_dir / "benchmark.html").write_text("stale")
            docs_path.write_text(docs_path.read_text().replace("15.2465", "15.2466"))
            self.assertEqual(
                SUMMARIZE.generated_output_mismatches(
                    summary_path, artifact_dir, docs_path
                ),
                ["summary.json", "benchmark.html", "benchmarks.md"],
            )


class AggregateTests(unittest.TestCase):
    def test_ranks_use_only_seeds_completed_by_every_arm(self):
        summary = {
            "solvers": ["arm-a", "arm-b"],
            "problems": {"hard": {"aggregate": True}},
            "cells": {
                "arm-a\thard": {
                    "solver": "arm-a",
                    "problem": "hard",
                    "seeds": [1, 2],
                    "finals": [100.0, 1.0],
                    "sd_final": 49.5,
                },
                "arm-b\thard": {
                    "solver": "arm-b",
                    "problem": "hard",
                    "seeds": [2],
                    "finals": [2.0],
                    "sd_final": 0.0,
                },
            },
        }

        aggregate, common, _, _ = SUMMARIZE.aggregate(summary)

        self.assertEqual(common, ["hard"])
        self.assertLess(
            aggregate["arm-a"]["mean_rank"], aggregate["arm-b"]["mean_rank"]
        )


def ladder(n):
    """`±0.037·k` for `k = 1..=n`, negative when `k` is a multiple of 3."""
    return [round((-1 if k % 3 == 0 else 1) * 0.037 * k, 3) for k in range(1, n + 1)]


# Reference values printed by the Rust implementation
# (`src/bin/atune_mo_suite/stats.rs` `wilcoxon`, copied verbatim into a
# throwaway probe on 2026-11-03 and run with Rust 1.92.0): differences,
# `n_nonzero`, `W⁺`, `W⁻`, p-value, method. The first, second, fourth, fifth
# and sixth rows are also the scipy 1.15.3 cases pinned in
# `src/bin/atune_mo_suite/tests.rs`.
RUST_WILCOXON_REFERENCE = (
    (
        [0.12, -0.35, 0.61, 0.97, -0.08, 0.44, 0.73, -0.21, 0.55, 0.3],
        (10, 46.0, 9.0, 0.064453125, "exact"),
    ),
    ([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], (6, 21.0, 0.0, 0.03125, "exact")),
    (ladder(25), (25, 217.0, 108.0, 0.14847958087921143, "exact")),
    (ladder(26), (26, 243.0, 108.0, 0.0888182832717241, "normal")),
    (
        [0.5, 0.5, -0.5, 1.0, 1.0, 1.5, -0.25, 2.0, 2.0, 2.0, 0.75, -1.0],
        (12, 67.0, 11.0, 0.030211710881074078, "normal"),
    ),
    (
        [0.0, 0.0, 0.3, -0.3, 0.6, 0.6, 0.9, -0.9, 1.2, 1.2, 0.1, 0.2, 0.3, -0.4]
        + [0.5, 0.6, 0.7, -0.8, 0.9, 1.0, 1.1, -1.2, 1.3, 1.4, 1.5, -1.6, 1.7]
        + [1.8, 1.9, -2.0],
        (28, 299.0, 107.0, 0.02957025899065192, "normal"),
    ),
    ([1.0, 1.0, -1.0, -1.0], (4, 5.0, 5.0, 1.0, "normal")),
    ([0.0, 3.0, -1.0, 0.0, 2.0, 5.0, 4.0], (5, 14.0, 1.0, 0.125, "exact")),
    ([0.0, 0.0, 0.0], (0, 0.0, 0.0, 1.0, "none")),
    ([], (0, 0.0, 0.0, 1.0, "none")),
    ([0.4], (1, 1.0, 0.0, 1.0, "exact")),
    (
        [float("nan"), float("inf"), 1.0, -2.0, 3.0],
        (3, 4.0, 2.0, 0.75, "exact"),
    ),
    ([0.3, 0.1], (2, 3.0, 0.0, 0.5, "exact")),
)


class WilcoxonTests(unittest.TestCase):
    """The signed-rank test is a faithful port of the MO suite's."""

    def test_matches_the_rust_implementation(self):
        for diffs, (n, w_plus, w_minus, p_value, method) in RUST_WILCOXON_REFERENCE:
            with self.subTest(diffs=diffs):
                result = SUMMARIZE.wilcoxon(diffs)
                self.assertEqual(
                    list(result),
                    ["n_nonzero", "w_plus", "w_minus", "p_value", "method"],
                )
                self.assertEqual(result["n_nonzero"], n)
                self.assertEqual(result["w_plus"], w_plus)
                self.assertEqual(result["w_minus"], w_minus)
                self.assertEqual(result["method"], method)
                # The exact path is bit-identical; the normal path differs
                # from Rust's `erfcx` only in the last bits of `math.erfc`.
                self.assertAlmostEqual(
                    result["p_value"], p_value, delta=1e-14 * max(1.0, p_value)
                )

    def test_exact_null_distribution_is_symmetric_and_sums_to_one(self):
        self.assertEqual(SUMMARIZE.exact_p(10, 27), 1.0)
        self.assertEqual(SUMMARIZE.exact_p(10, 0), 2.0 / 1024.0)
        self.assertEqual(SUMMARIZE.exact_p(10, 55), 2.0 / 1024.0)
        self.assertEqual(SUMMARIZE.exact_p(3, 1), 0.5)
        self.assertEqual(SUMMARIZE.exact_p(1, 0), 1.0)

    def test_paired_comparison_counts_lower_as_better_and_ties_as_half(self):
        # The Rust suite's `paired` fixture with the values negated: kurobako
        # minimizes, so `opponent - arm` takes the role of Rust's `a - b`.
        result = SUMMARIZE.paired_comparison(
            [-1.0, -2.0, -3.0, -4.0], [0.0, -2.0, -5.0, -1.0]
        )
        self.assertEqual(
            list(result),
            [
                "seeds",
                "wins",
                "losses",
                "ties",
                "win_rate",
                "median_difference",
                "wilcoxon",
                "outcome",
            ],
        )
        self.assertEqual(
            (result["seeds"], result["wins"], result["losses"], result["ties"]),
            (4, 2, 1, 1),
        )
        self.assertEqual(result["win_rate"], 0.625)
        self.assertEqual(result["median_difference"], 0.5)
        self.assertEqual(
            result["wilcoxon"],
            {
                "n_nonzero": 3,
                "w_plus": 4.0,
                "w_minus": 2.0,
                "p_value": 0.75,
                "method": "exact",
            },
        )
        self.assertEqual(result["outcome"], "won")
        empty = SUMMARIZE.paired_comparison([], [])
        self.assertIsNone(empty["win_rate"])
        self.assertIsNone(empty["median_difference"])
        self.assertEqual(empty["outcome"], "neither")


def outcome_of(win_rate, p_value, w_plus, w_minus):
    return SUMMARIZE.problem_outcome(
        {
            "win_rate": win_rate,
            "wilcoxon": {"p_value": p_value, "w_plus": w_plus, "w_minus": w_minus},
        }
    )


class PromotionVerdictTests(unittest.TestCase):
    """Lose no problem; win at least half."""

    def test_a_problem_is_lost_when_significantly_worse_and_won_by_a_majority(self):
        cases = (
            # (win rate, p, W⁺, W⁻) -> outcome
            ((0.0, 0.03125, 0.0, 21.0), "lost"),
            # Significantly worse beats a majority of small seed wins.
            ((0.6, 0.01, 10.0, 40.0), "lost"),
            # α = 0.05 is strict, as in "p < α".
            ((0.0, 0.05, 0.0, 21.0), "neither"),
            # Two seeds can never be significant: the exact minimum p is 0.5.
            ((0.0, 0.5, 0.0, 3.0), "neither"),
            # Significantly *better* is not a loss.
            ((1.0, 0.03125, 21.0, 0.0), "won"),
            ((0.75, 0.5, 9.0, 1.0), "won"),
            ((0.5, 1.0, 5.0, 5.0), "neither"),
            ((0.25, 0.5, 1.0, 9.0), "neither"),
            ((None, 1.0, 0.0, 0.0), "neither"),
        )
        for arguments, expected in cases:
            with self.subTest(arguments=arguments):
                self.assertEqual(outcome_of(*arguments), expected)

    def verdict(self, outcomes):
        return SUMMARIZE.promotion_verdict(
            {problem: {"outcome": outcome} for problem, outcome in outcomes.items()}
        )

    def test_promotes_with_no_loss_and_half_the_problems_won(self):
        result = self.verdict({"b": "won", "a": "won", "c": "neither", "d": "neither"})
        self.assertEqual(
            result,
            {"problems": 4, "won": ["a", "b"], "lost": [], "promoted": True},
        )
        self.assertTrue(self.verdict({"a": "won"})["promoted"])

    def test_one_lost_problem_blocks_promotion(self):
        result = self.verdict({"a": "won", "b": "won", "c": "won", "d": "lost"})
        self.assertEqual(result["lost"], ["d"])
        self.assertEqual(result["won"], ["a", "b", "c"])
        self.assertFalse(result["promoted"])

    def test_fewer_than_half_won_blocks_promotion(self):
        result = self.verdict({"a": "won", "b": "neither", "c": "neither"})
        self.assertEqual((result["problems"], result["won"]), (3, ["a"]))
        self.assertFalse(result["promoted"])

    def test_no_problem_compared_is_not_a_promotion(self):
        self.assertEqual(
            self.verdict({}),
            {"problems": 0, "won": [], "lost": [], "promoted": False},
        )

    def summary(self):
        finals = {
            "arm-a": {"p1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "p2": [1.0] * 6},
            "optuna-tpe": {"p1": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0], "p2": [1.0] * 6},
        }
        return {
            "solvers": sorted(finals),
            "budget": [6],
            "problems": {"p1": {"aggregate": True}, "p2": {"aggregate": True}},
            "cells": {
                f"{solver}\t{problem}": {
                    "solver": solver,
                    "problem": problem,
                    "seeds": list(range(6)),
                    "finals": values,
                    "sd_final": statistics.pstdev(values),
                    "mean_final": statistics.fmean(values),
                    "mean_curve": [statistics.fmean(values)],
                    "repeats": len(values),
                }
                for solver, by_problem in finals.items()
                for problem, values in by_problem.items()
            },
        }

    def test_aggregate_appends_paired_tests_and_verdicts(self):
        aggregate, _, _, _ = SUMMARIZE.aggregate(self.summary())

        arm = aggregate["arm-a"]
        self.assertEqual(
            list(arm),
            [
                "normalized",
                "mean_rank",
                "win_rate",
                "deterministic",
                "paired_tests",
                "promotion",
            ],
        )
        self.assertEqual(arm["win_rate"], {"optuna-tpe": 0.75})
        p1 = arm["paired_tests"]["optuna-tpe"]["p1"]
        self.assertEqual((p1["wins"], p1["outcome"]), (6, "won"))
        self.assertEqual(p1["wilcoxon"]["p_value"], 0.03125)
        self.assertEqual(arm["paired_tests"]["optuna-tpe"]["p2"]["outcome"], "neither")
        self.assertEqual(
            arm["promotion"],
            {
                "optuna-tpe": {
                    "problems": 2,
                    "won": ["p1"],
                    "lost": [],
                    "promoted": True,
                }
            },
        )
        reference = aggregate["optuna-tpe"]
        self.assertEqual(reference["paired_tests"], {})
        self.assertEqual(reference["promotion"], {})

    def test_a_problem_without_shared_seeds_is_not_compared(self):
        summary = self.summary()
        summary["cells"]["arm-a\tp2"]["seeds"] = list(range(10, 16))
        aggregate, _, _, _ = SUMMARIZE.aggregate(summary)
        self.assertEqual(list(aggregate["arm-a"]["paired_tests"]["optuna-tpe"]), ["p1"])
        self.assertEqual(aggregate["arm-a"]["promotion"]["optuna-tpe"]["problems"], 1)

    def test_html_reports_the_verdict_beside_the_win_rates(self):
        summary = self.summary()
        aggregate, common, omitted, tied = SUMMARIZE.aggregate(summary)
        meta = SUMMARIZE.build_meta(summary, argparse.Namespace(run_date="", commit=""))
        page = SUMMARIZE.render_html(summary, aggregate, common, omitted, tied, meta)
        self.assertIn("Paired comparison summary", page)
        self.assertNotIn(" at commit ", page)
        self.assertIn(
            "<tr><td><code>arm-a</code></td><td>—</td>"
            "<td>promote (won 1/2, lost 0)</td></tr>",
            page,
        )
        summary.setdefault("provenance", {})["run"] = {
            "date": "2026-01-02",
            "commit": "public-revision",
        }
        meta = SUMMARIZE.build_meta(summary, argparse.Namespace(run_date="", commit=""))
        page = SUMMARIZE.render_html(summary, aggregate, common, omitted, tied, meta)
        self.assertIn("at commit <code>public-revision</code>", page)


class EmptyResultTests(unittest.TestCase):
    """A run with no studies must not overwrite the committed artifacts."""

    def run_main(self, root, result_text, out):
        result = root / "result.json"
        result.write_text(result_text)
        return subprocess.run(
            [
                sys.executable,
                str(HERE / "summarize.py"),
                "--result",
                str(result),
                "--out",
                str(out),
                "--repo-root",
                str(root),
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_distil_studies_refuses_an_empty_run(self):
        with tempfile.TemporaryDirectory() as directory:
            result = Path(directory) / "result.json"
            result.write_text("[\n]\n")
            with self.assertRaises(SystemExit) as raised:
                SUMMARIZE.distil_studies(result, Path(directory) / "out")
            self.assertIn("no studies", str(raised.exception))

    def test_distil_studies_passes_a_run_with_studies_through(self):
        summary = {"solvers": ["atune-tpe"], "cells": {}}
        with mock.patch.object(SUMMARIZE, "distil", return_value=summary):
            self.assertIs(
                SUMMARIZE.distil_studies(Path("result.json"), Path("out")), summary
            )

    def test_empty_result_exits_nonzero_before_writing_outputs(self):
        # An empty file, and kurobako's empty array form.
        for result_text in ("", "[\n]\n"):
            with self.subTest(
                result_text=result_text
            ), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                fresh_out = root / "fresh"
                completed = self.run_main(root, result_text, fresh_out)

                self.assertNotEqual(completed.returncode, 0, completed.stdout)
                self.assertIn("no studies", completed.stderr)
                self.assertFalse(fresh_out.exists())

                # An existing artifact directory is left byte-for-byte alone.
                committed = root / "committed"
                committed.mkdir()
                (committed / "summary.json").write_text("committed summary")
                (committed / "benchmark.html").write_text("committed page")
                completed = self.run_main(root, result_text, committed)

                self.assertNotEqual(completed.returncode, 0, completed.stdout)
                self.assertEqual(
                    sorted(path.name for path in committed.iterdir()),
                    ["benchmark.html", "summary.json"],
                )
                self.assertEqual(
                    (committed / "summary.json").read_text(), "committed summary"
                )
                self.assertEqual(
                    (committed / "benchmark.html").read_text(), "committed page"
                )


class DistilTests(unittest.TestCase):
    @staticmethod
    def study(solver, seed, values, *, ln=False, version="", budget=3):
        trials = [
            {"evaluations": [{"values": value, "ask_elapsed": 0.5}]} for value in values
        ]
        return {
            "solver": {"spec": {"name": solver, "attrs": {"version": version}}},
            "problem": {
                "spec": {"name": "P", "attrs": {"version": "p1"}, "params_domain": [0]},
                "recipe": {"ln": {}} if ln else {},
            },
            "seed": seed,
            "budget": budget,
            "trials": trials,
        }

    def distil(self, studies):
        with tempfile.TemporaryDirectory() as directory:
            result = Path(directory) / "result.json"
            lines = ["["] + [json.dumps(study) + "," for study in studies] + ["]"]
            result.write_text("\n".join(lines) + "\n")
            return SUMMARIZE.distil(result)

    def test_best_so_far_skips_missing_and_non_finite_values(self):
        study = {
            "trials": [
                {},
                {"evaluations": [{"values": [float("inf")]}]},
                {"evaluations": [{"values": [3.0]}]},
                {"evaluations": [{"values": []}]},
                {"evaluations": [{"values": [5.0]}, {"values": [1.0]}]},
                {"evaluations": [{"values": [2.0]}]},
            ]
        }
        self.assertEqual(SUMMARIZE.best_so_far(study), [None, None, 3.0, 3.0, 1.0, 1.0])

    def test_cells_pair_by_seed_and_count_dropped_studies(self):
        summary = self.distil(
            [
                self.study("a", 2, [[4.0], [1.0], [3.0]], version="a=1"),
                self.study("a", 1, [[2.0], [5.0], [0.5]]),
                self.study("a", 1, [[9.0], [9.0], [9.0]]),
                self.study("a", 3, [[], [], []]),
                self.study("b", 1, [[6.0], [7.0]], budget=2),
                self.study("c", 1, [[1.0], [2.0]]),
                self.study("c", 2, [[1.0]]),
            ]
        )
        cell = summary["cells"]["a\tP"]
        self.assertEqual(cell["seeds"], [1, 2])
        self.assertEqual(cell["finals"], [0.5, 1.0])
        self.assertEqual(cell["repeats"], 2)
        self.assertEqual(cell["mean_curve"], [3.0, 1.5, 0.75])
        self.assertEqual(cell["mean_final"], 0.75)
        self.assertEqual(cell["sd_final"], statistics.stdev([0.5, 1.0]))
        self.assertEqual(cell["mean_solver_seconds"], 1.5)
        self.assertEqual(summary["cells"]["b\tP"]["sd_final"], 0.0)
        self.assertEqual(summary["budget"], [2, 3])
        self.assertEqual(summary["solvers"], ["a", "b", "c"])
        self.assertEqual(summary["cells"]["c\tP"]["mean_curve"], [1.0])
        self.assertEqual(
            summary["problems"], {"P": {"dim": 1, "recipe": {}, "aggregate": True}}
        )
        provenance = summary["provenance"]
        self.assertEqual(provenance["solver_versions"], {"a": "", "b": "", "c": ""})
        self.assertEqual(provenance["problem_versions"], ["p1"])
        self.assertEqual(provenance["seeds"], [1, 2, 3])
        self.assertEqual(provenance["duplicate_seed_studies"], [["a", "P", 1]])
        self.assertEqual(provenance["short_studies"], 1)
        self.assertEqual(provenance["studies_without_a_finite_value"], 1)

    def test_ln_reparameterization_is_excluded_with_measured_agreement(self):
        summary = self.distil(
            [
                self.study("a", 1, [[1.0]]),
                self.study("a", 2, [[2.0]]),
                self.study("a", 1, [[1.0]], ln=True),
                self.study("a", 2, [[2.5]], ln=True),
                self.study("a", 3, [[2.5]], ln=True),
                self.study("b", 1, [[1.0]], ln=True),
            ]
        )
        self.assertTrue(summary["problems"]["P"]["aggregate"])
        excluded = summary["problems"]["ln(P)"]
        self.assertFalse(excluded["aggregate"])
        self.assertIn(
            "a log reparameterization of P", excluded["aggregate_excluded_because"]
        )
        self.assertIn(
            "(measured: 1/2 (arm, seed) cells", excluded["aggregate_excluded_because"]
        )

    def test_ln_label_without_its_base_problem_stays_in_the_aggregate(self):
        problems = {"P": {}, "ln(Q)": {}, "lnP": {}, "ln(P": {}, "ln(Px": {}}
        summary = {"problems": problems, "solvers": [], "cells": {}}
        SUMMARIZE.mark_reparameterizations(summary)
        self.assertEqual(
            summary["problems"], {label: {"aggregate": True} for label in problems}
        )


class BuildMetaTests(unittest.TestCase):
    def meta(self, provenance, args=None):
        summary = {
            "provenance": provenance,
            "cells": {"x": {"repeats": 2}, "y": {"repeats": 5}},
            "budget": [10, 20],
        }
        args = args or argparse.Namespace(run_date="cli-date", commit="cli-commit")
        return SUMMARIZE.build_meta(summary, args)

    def test_seed_range_forms(self):
        for seeds, expected in (([], "?"), ([7], "7"), ([1, 4, 9], "1–9")):
            with self.subTest(seeds=seeds):
                self.assertEqual(self.meta({"seeds": seeds})["seed_range"], expected)

    def test_optuna_version_comes_from_the_first_optuna_bridge(self):
        meta = self.meta(
            {
                "solver_versions": {
                    "atune-tpe": "optuna=0.0",
                    "optuna-cmaes": "kurobako-py=0.3",
                    "optuna-tpe": "kurobako-py=0.3, optuna= 4.1.0 , x=1",
                }
            }
        )
        self.assertEqual(meta["optuna_version"], "4.1.0")
        self.assertEqual(self.meta({})["optuna_version"], "(absent)")

    def test_fields_and_run_stamp_precedence(self):
        meta = self.meta({"run": {"date": "d"}, "environment": {}})
        self.assertEqual(meta["repeats"], 5)
        self.assertEqual(meta["budget"], "10, 20")
        self.assertEqual(meta["problem_versions"], "?")
        self.assertEqual(meta["kurobako_version"], "(unavailable)")
        self.assertEqual(meta["run_date"], "d")
        self.assertEqual(meta["run_commit"], "cli-commit")


class UnmarkedTableBootstrapTests(unittest.TestCase):
    def test_first_table_after_last_heading_is_replaced(self):
        header = "| A | B |"
        document = (
            "## One\n\n| A | B |\n|---|---|\n| 1 | 2 |\n"
            "## Two\n\n| A | B |\n|---|---|\n| 3 | 4 |\nafter\n"
        )
        replaced = SUMMARIZE._replace_public_block(
            document, "GEN", "<!-- B -->", "<!-- E -->", header, ("## One", "## Two")
        )
        self.assertEqual(
            replaced,
            "## One\n\n| A | B |\n|---|---|\n| 1 | 2 |\n## Two\n\nGENafter\n",
        )

    def test_single_newline_after_the_table_is_kept_as_a_separator(self):
        replaced = SUMMARIZE._replace_public_block(
            "# H\n| A |\n| 1 |\n\ntext",
            "GEN",
            "<!-- B -->",
            "<!-- E -->",
            "| A |",
            ("# H",),
        )
        self.assertEqual(replaced, "# H\nGEN\n\ntext")

    def test_missing_table_is_an_error(self):
        with self.assertRaises(ValueError):
            SUMMARIZE._replace_public_block(
                "no table", "GEN", "<!-- B -->", "<!-- E -->", "| A |", ()
            )


class BenchmarkWorkflowContractTests(unittest.TestCase):
    def test_workflow_uploads_the_candidate_generated_set_with_checksums(self):
        workflow = (HERE.parents[2] / ".github/workflows/bench.yml").read_text()
        suite = (HERE / "run_suite.sh").read_text()

        self.assertNotIn('"$PWD/kurobako-out"', workflow)
        self.assertNotIn("candidate=page-out/benchmark.html", workflow)
        self.assertIn('git -C "$REPO_ROOT" rev-parse HEAD', suite)
        self.assertNotIn("rev-parse --short HEAD", suite)
        self.assertIn("$RUNNER_TEMP/atune-benchmark-page", workflow)
        self.assertIn('ARTIFACTS="$RUNNER_TEMP/atune-benchmark-page"', workflow)
        self.assertIn('"$RUNNER_TEMP/atune-benchmark-docs.md"', workflow)
        self.assertIn(
            "name: benchmark-page-${{ github.run_id }}-${{ github.run_attempt }}",
            workflow,
        )
        self.assertIn("path: benchmark-evidence/page/*", workflow)
        self.assertIn(
            "sha256sum summary.json benchmark.html report.md benchmarks.md", workflow
        )
        self.assertIn("if-no-files-found: error", workflow)
        self.assertIn("if-no-files-found: warn", workflow)
        self.assertIn("name: upload page failure diagnostics", workflow)
        for output in ("summary.json", "benchmark.html"):
            self.assertIn(output, workflow)
        self.assertIn('if [[ -s "$candidate_dir/$file" ]]', workflow)
        self.assertIn('cp "$candidate_docs" "$evidence/benchmarks.md"', workflow)
        self.assertIn("docs/explanation/benchmarks.md", workflow)

    def test_provenance_snapshot_precedes_output_creation(self):
        suite = (HERE / "run_suite.sh").read_text()
        summarize = (HERE / "summarize.py").read_text()

        self.assertIn("SOURCE_GIT_SHA=", suite)
        self.assertIn("SOURCE_GIT_DIRTY=", suite)
        self.assertLess(suite.index("SOURCE_GIT_SHA="), suite.index('mkdir -p "$OUT"'))
        self.assertIn("--source-git-sha", suite)
        self.assertIn("--source-git-dirty", suite)
        parsed = SUMMARIZE._argument_parser().parse_args(
            ["--result", "result.json", "--out", "out", "--commit", "public-revision"]
        )
        self.assertEqual(parsed.commit, "public-revision")
        collect_call = summarize.index(
            'summary.setdefault("provenance", {})["environment"] = collect_provenance('
        )
        self.assertLess(
            collect_call,
            summarize.index("args.out.mkdir"),
        )
        self.assertIn("git -C \"$REPO_ROOT\" rev-parse HEAD", suite)
        self.assertNotIn("CI does not run it", suite)
        self.assertNotIn("KUROBAKO_PIN=${KUROBAKO_PIN:-0.2.10}", suite)
        self.assertNotIn("0.2.10", suite)

    def test_reproduction_recipe_lives_in_harness_readme(self):
        readme = (HERE / "README.md").read_text()
        docs = (HERE.parents[2] / "docs/explanation/benchmarks.md").read_text()
        lock_input = (
            HERE.parents[2] / ".github/release/python-benchmark-requirements.in"
        ).read_text()

        self.assertIn("python-benchmark-requirements.txt", readme)
        self.assertIn("--require-hashes", readme)
        recipe = "https://github.com/AndrejOrsula/atune/blob/main/crates/atune_bench/bench/README.md#running-it"
        self.assertIn(f"]({recipe})", docs)
        for pin in (
            "optuna==5.1.0",
            "kurobako==0.2.1",
            "cmaes==0.13.1",
            "scipy==1.15.3",
            "numpy==2.2.6",
        ):
            self.assertIn(pin, lock_input)


if __name__ == "__main__":
    unittest.main()
