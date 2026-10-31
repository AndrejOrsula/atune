"""Regression tests for the committed benchmark documentation render."""

import copy
import hashlib
import importlib.util
import json
import shutil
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
            {"kurobako_version": None, "run_date": "", "commit": ""},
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
            {"kurobako_version": "0.2.10", "run_date": "", "commit": ""},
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


class EmptyResultTests(unittest.TestCase):
    """a run with no studies must not overwrite the committed artifacts."""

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


class BenchmarkWorkflowContractTests(unittest.TestCase):
    def test_workflow_keeps_generated_outputs_outside_checkout_and_reports_all(self):
        workflow = (HERE.parents[2] / ".github/workflows/bench.yml").read_text()
        suite = (HERE / "run_suite.sh").read_text()

        self.assertNotIn('"$PWD/kurobako-out"', workflow)
        self.assertNotIn("candidate=page-out/benchmark.html", workflow)
        self.assertIn('git -C "$REPO_ROOT" rev-parse HEAD', suite)
        self.assertNotIn("rev-parse --short HEAD", suite)
        self.assertIn("$RUNNER_TEMP/kurobako-out", workflow)
        self.assertIn("$RUNNER_TEMP/atune-benchmark-page", workflow)
        self.assertIn('ARTIFACTS="$RUNNER_TEMP/kurobako-out"', workflow)
        self.assertIn('ARTIFACTS="$RUNNER_TEMP/atune-benchmark-page"', workflow)
        self.assertIn('"$RUNNER_TEMP/atune-benchmark-docs.md"', workflow)
        self.assertIn("retain_outputs.sh --allow-missing benchmark-page", workflow)
        for output in ("summary.json", "benchmark.html"):
            self.assertIn(output, workflow)
            self.assertIn(f'cp \\"$candidate_dir/{output}\\"', workflow)
        self.assertIn(
            'cp \\"$candidate_docs\\" docs/explanation/benchmarks.md', workflow
        )
        self.assertIn("docs/explanation/benchmarks.md", workflow)

    def test_provenance_snapshot_precedes_output_creation(self):
        suite = (HERE / "run_suite.sh").read_text()
        summarize = (HERE / "summarize.py").read_text()

        self.assertIn("SOURCE_GIT_SHA=", suite)
        self.assertIn("SOURCE_GIT_DIRTY=", suite)
        self.assertLess(suite.index("SOURCE_GIT_SHA="), suite.index('mkdir -p "$OUT"'))
        self.assertIn("--source-git-sha", suite)
        self.assertIn("--source-git-dirty", suite)
        collect_call = summarize.index(
            'summary.setdefault("provenance", {})["environment"] = collect_provenance('
        )
        self.assertLess(
            collect_call,
            summarize.index("args.out.mkdir"),
        )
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
        self.assertIn("crate benchmark README", docs)
        self.assertIn("#running-it", docs)
        for pin in (
            "optuna==4.9.0",
            "kurobako==0.2.1",
            "cmaes==0.13.0",
            "scipy==1.15.3",
            "numpy==2.2.6",
        ):
            self.assertIn(pin, lock_input)


if __name__ == "__main__":
    unittest.main()
