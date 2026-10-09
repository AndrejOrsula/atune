"""Red-green tests for the offline Python sanitizer report classifier."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / ".github/release/check_python_safety.py"
SPEC = importlib.util.spec_from_file_location("atune_release_python_safety", CHECKER)
assert SPEC and SPEC.loader
safety = importlib.util.module_from_spec(SPEC)
sys.modules["atune_release_python_safety"] = safety
SPEC.loader.exec_module(safety)


IDENTITY: dict[str, Any] = {
    "schema": "atune-python-safety-identity/v2",
    "source_archive": {
        "name": "Python-3.10.12.tar.xz",
        "version": "3.10.12",
        "sha256": "a" * 64,
    },
    "compiler": {
        "name": "clang",
        "version": "22.1.8",
        "sha256": "b" * 64,
    },
    "runtime": {
        "name": "cpython",
        "version": "3.10.12",
        "sha256": "c" * 64,
        "options": {
            "ASAN_OPTIONS": (
                "detect_leaks=1:halt_on_error=1:abort_on_error=0:fast_unwind_on_malloc=0"
            ),
            "LSAN_OPTIONS": None,
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONHASHSEED": "0",
        },
        "build_flags": ["--without-pymalloc", "-fsanitize=address"],
    },
    "wheel": {
        "name": "atune",
        "version": "0.0.0",
        "sha256": "d" * 64,
    },
    "numpy": {
        "name": "numpy",
        "version": "2.2.6",
        "sha256": "e" * 64,
    },
    "workload": {
        "name": "installed-wheel",
        "mode": "numpy-only",
        "cycles": 64,
        "seed": "fixed-seed",
        "attestation_sha256": "f" * 64,
    },
}


def baseline(
    *findings: dict[str, Any], identity: dict[str, Any] = IDENTITY
) -> dict[str, Any]:
    return {
        "schema": "atune-python-safety-baseline/v1",
        "reviewed": True,
        "identity": identity,
        "findings": list(findings),
    }


def leak_log(
    *,
    pid: int = 42,
    pc: str = "0x1111",
    allocation: int = 1,
    leaked: int = 7,
    summary_allocation: int | None = None,
    summary_leaked: int | None = None,
    stack: tuple[str, ...] = (
        "    #0 0x1111 in leaked /tmp/probe.c:10",
        "    #1 0x2222 (/tmp/probe+0x42) (BuildId: abc)",
    ),
) -> str:
    frames = list(stack)
    frames[0] = frames[0].replace("0x1111", pc)
    return "\n".join(
        [
            "=================================================================",
            f"=={pid}==ERROR: LeakSanitizer: detected memory leaks",
            "",
            "Direct leak of "
            f"{leaked} byte(s) in {allocation} object(s) allocated from:",
            *frames,
            "",
            "SUMMARY: AddressSanitizer: "
            f"{leaked if summary_leaked is None else summary_leaked} byte(s) leaked in "
            f"{allocation if summary_allocation is None else summary_allocation} "
            "allocation(s).",
            "",
        ]
    )


LEAK_FINDING: dict[str, Any] = {
    "kind": "direct",
    "signature": [
        "#0 in leaked /tmp/probe.c:10",
        "#1 (/tmp/probe+0x42) (BuildId: abc)",
    ],
    "max_bytes": 7,
    "max_objects": 1,
    "control_evidence": [
        {
            "reference": "/tmp/independent-control.json",
            "sha256": "1" * 64,
            "reviewed_independent": True,
        }
    ],
}

STDOUT = b"workload completed\n"


def completion_for(
    log: str,
    *,
    stdout: bytes = STDOUT,
    status: int = 1,
    identity: dict[str, Any] = IDENTITY,
) -> dict[str, Any]:
    return {
        "schema": "atune-python-safety-completion/v1",
        "passed": True,
        "identity_sha256": safety.identity_digest(identity),
        "log_sha256": hashlib.sha256(log.encode("utf-8")).hexdigest(),
        "stdout_sha256": hashlib.sha256(stdout).hexdigest(),
        "exit_status": status,
        "workload": {
            "completed": True,
            "identity": identity["workload"],
            "evidence": {
                "reference": "/tmp/workload-completion.json",
                "sha256": "2" * 64,
                "reviewed_independent": True,
            },
        },
    }


def classify_leak(
    log: str | None = None,
    *,
    reviewed: dict[str, Any] | None = None,
    status: int = 1,
    completion: object | None = None,
    stdout: bytes | str | None = STDOUT,
) -> dict[str, Any]:
    raw = leak_log() if log is None else log
    return safety.classify_report(
        raw,
        process_status=status,
        identity=IDENTITY,
        baseline=baseline(LEAK_FINDING) if reviewed is None else reviewed,
        completion=(
            completion if completion is not None else completion_for(raw, status=status)
        ),
        stdout=stdout,
    )


def test_clean_log_with_empty_reviewed_baseline_is_accepted() -> None:
    result = safety.classify_report(
        "tests passed\n",
        process_status=0,
        identity=IDENTITY,
        baseline=baseline(),
    )

    assert result["accepted"] is True
    assert result["classification"] == "clean"
    assert result["findings"] == []


def test_reviewed_leak_block_requires_default_status_one_and_completion() -> None:
    result = classify_leak()

    assert result["accepted"] is True
    assert result["classification"] == "reviewed_baseline"
    assert result["summary"] == {"bytes": 7, "objects": 1}
    assert result["findings"][0]["kind"] == "direct"
    assert result["findings"][0]["bytes"] == 7
    assert result["findings"][0]["objects"] == 1
    assert result["findings"][0]["signature"] == LEAK_FINDING["signature"]
    assert result["findings"][0]["raw_stack"][0].endswith(
        "0x1111 in leaked /tmp/probe.c:10"
    )


def test_leak_without_completion_is_rejected() -> None:
    result = safety.classify_report(
        leak_log(),
        process_status=1,
        identity=IDENTITY,
        baseline=baseline(LEAK_FINDING),
    )

    assert result["accepted"] is False
    assert any("completion_required" in error for error in result["errors"])


def test_leak_status_zero_is_rejected_even_with_completion() -> None:
    log = leak_log()
    result = safety.classify_report(
        log,
        process_status=0,
        identity=IDENTITY,
        baseline=baseline(LEAK_FINDING),
        completion=completion_for(log, status=0),
        stdout=STDOUT,
    )

    assert result["accepted"] is False
    assert any("process_exit_status" in error for error in result["errors"])


def test_indirect_leak_block_is_kept_distinct_from_direct_leaks() -> None:
    indirect_finding = {**LEAK_FINDING, "kind": "indirect"}
    result = classify_leak(
        leak_log().replace("Direct leak", "Indirect leak"),
        reviewed=baseline(indirect_finding),
    )

    assert result["accepted"] is True
    assert result["findings"][0]["kind"] == "indirect"


def test_only_program_counter_and_pid_changes_are_ignored() -> None:
    result = classify_leak(log=leak_log(pid=9001, pc="0xdeadbeef"))

    assert result["accepted"] is True
    assert result["findings"][0]["raw_stack"][0].endswith(
        "0xdeadbeef in leaked /tmp/probe.c:10"
    )
    signature = result["findings"][0]["signature"]
    assert signature == LEAK_FINDING["signature"]
    assert "/tmp/probe+0x42" in signature[1]
    assert "leaked" in signature[0]
    assert "/tmp/probe.c:10" in signature[0]


def test_normalization_removes_program_counters_but_keeps_module_offsets() -> None:
    assert safety.normalize_frame("#0 0x1111 in leaked /tmp/probe.c:10") == (
        "#0 in leaked /tmp/probe.c:10"
    )
    assert safety.normalize_frame("#1 0x3333 (/tmp/probe+0x42)") == (
        "#1 (/tmp/probe+0x42)"
    )
    assert safety.normalize_frame("==123== #0 0x1111 in leaked /tmp/probe.c:10") == (
        "#0 in leaked /tmp/probe.c:10"
    )


def test_unknown_or_pc_less_frames_are_rejected() -> None:
    for frame in (
        "#0 0x1111 in",
        "#0 0x1111 in ??",
        "#0 0x1111",
        "#0 in leaked",
    ):
        try:
            safety.normalize_frame(frame)
        except safety.SafetyError:
            pass
        else:
            raise AssertionError(frame)


def test_unresolved_placeholder_frames_are_rejected() -> None:
    for frame in (
        "#0 0x1111 in <unknown module>",
        "#0 0x1111 (unknown)",
        "#0 0x1111 in leaked /tmp/probe.c:??:??",
    ):
        try:
            safety.normalize_frame(frame)
        except safety.SafetyError:
            pass
        else:
            raise AssertionError(frame)


def test_unresolved_raw_frame_cannot_establish_leak_acceptance() -> None:
    log = leak_log(
        stack=(
            "    #0 0x1111 in <unknown module>",
            "    #1 0x2222 (/tmp/probe+0x42) (BuildId: abc)",
        )
    )
    result = classify_leak(log=log)

    assert result["accepted"] is False
    assert any("unknown_stack" in error for error in result["errors"])


def test_markerless_raw_frame_is_rejected() -> None:
    result = safety.classify_report(
        "#0 0x1111 in leaked /tmp/probe.c:10\n",
        process_status=0,
        identity=IDENTITY,
        baseline=baseline(),
    )

    assert result["accepted"] is False
    assert any("report_invalid" in error for error in result["errors"])


def test_new_stack_is_not_matched_by_a_library_or_function_name() -> None:
    changed = leak_log(
        stack=(
            "    #0 0x9999 in leaked /tmp/other.c:10",
            "    #1 0x8888 (/tmp/probe+0x42) (BuildId: abc)",
        )
    )
    result = classify_leak(log=changed)

    assert result["accepted"] is False
    assert any("unknown_stack" in error for error in result["errors"])


def test_increased_object_count_is_rejected() -> None:
    result = classify_leak(log=leak_log(allocation=2, summary_allocation=2))

    assert result["accepted"] is False
    assert any("count_increase" in error for error in result["errors"])


def test_increased_bytes_are_rejected_without_total_subtraction() -> None:
    result = classify_leak(log=leak_log(leaked=8, summary_leaked=8))

    assert result["accepted"] is False
    assert any("bytes_increase" in error for error in result["errors"])


def test_summary_totals_must_match_every_leak_block() -> None:
    result = classify_leak(log=leak_log(summary_leaked=8))

    assert result["accepted"] is False
    assert any("summary_mismatch" in error for error in result["errors"])


def test_missing_summary_is_rejected() -> None:
    truncated = leak_log().split("SUMMARY:", maxsplit=1)[0]
    result = classify_leak(log=truncated)

    assert result["accepted"] is False
    assert any("missing_summary" in error for error in result["errors"])


def test_hidden_address_error_is_rejected_even_with_completion() -> None:
    log = leak_log() + "ERROR: AddressSanitizer: heap-use-after-free\n"
    result = classify_leak(log=log)

    assert result["accepted"] is False
    assert any("address_error" in error for error in result["errors"])


def test_empty_baseline_does_not_accept_a_leak() -> None:
    result = classify_leak(reviewed=baseline())

    assert result["accepted"] is False
    assert any("unknown_stack" in error for error in result["errors"])


def test_identity_mismatch_is_rejected() -> None:
    other_identity = copy.deepcopy(IDENTITY)
    other_identity["numpy"]["version"] = "2.2.7"
    result = safety.classify_report(
        leak_log(),
        process_status=1,
        identity=other_identity,
        baseline=baseline(LEAK_FINDING),
        completion=completion_for(leak_log(), identity=other_identity),
        stdout=STDOUT,
    )

    assert result["accepted"] is False
    assert result["classification"] == "invalid_input"
    assert any("identity_mismatch" in error for error in result["errors"])


def test_baseline_requires_immutable_independent_control_evidence() -> None:
    invalid = {**LEAK_FINDING, "control_evidence": [{"reference": "NumPy"}]}
    result = safety.classify_report(
        leak_log(),
        process_status=1,
        identity=IDENTITY,
        baseline=baseline(invalid),
        completion=completion_for(leak_log()),
        stdout=STDOUT,
    )

    assert result["accepted"] is False
    assert result["classification"] == "invalid_input"
    assert any("baseline_invalid" in error for error in result["errors"])


def test_control_evidence_without_review_marker_or_hash_is_rejected() -> None:
    invalid = {
        **LEAK_FINDING,
        "control_evidence": [
            {"reference": "/tmp/control.json", "reviewed_independent": True}
        ],
    }
    result = safety.classify_report(
        leak_log(),
        process_status=1,
        identity=IDENTITY,
        baseline=baseline(invalid),
        completion=completion_for(leak_log()),
        stdout=STDOUT,
    )

    assert result["accepted"] is False
    assert any("baseline_invalid" in error for error in result["errors"])


def test_crash_exit_is_rejected_even_when_log_has_no_sanitizer_diagnostic() -> None:
    result = safety.classify_report(
        "worker crashed\n",
        process_status=134,
        identity=IDENTITY,
        baseline=baseline(),
    )

    assert result["accepted"] is False
    assert any("process_exit_status" in error for error in result["errors"])


def test_unrecognized_sanitizer_diagnostic_is_rejected() -> None:
    result = safety.classify_report(
        "==42==ERROR: LeakSanitizer: report was truncated\n",
        process_status=0,
        identity=IDENTITY,
        baseline=baseline(),
    )

    assert result["accepted"] is False
    assert result["classification"] == "invalid_input"
    assert any("report_invalid" in error for error in result["errors"])


def test_partial_markerless_framing_is_rejected() -> None:
    for log in (
        "=========\n",
        "SUMMARY:\n",
        "SUMMARY\n",
        "==42==ERROR:\n",
        "==42==ERROR"[:-1] + "\n",  # Deliberately truncated diagnostic.
        "==42==\n",
        "Direct leak of 7 byte(s) in 1 object(s) allocated from:\n",
    ):
        result = safety.classify_report(
            log,
            process_status=0,
            identity=IDENTITY,
            baseline=baseline(),
        )
        assert result["accepted"] is False
        assert any("report_invalid" in error for error in result["errors"])


def test_trailing_separator_is_rejected() -> None:
    log = leak_log() + "====\n"
    result = classify_leak(log=log)

    assert result["accepted"] is False
    assert any("report_invalid" in error for error in result["errors"])


def test_truncated_sanitizer_separator_without_report_is_rejected() -> None:
    result = safety.classify_report(
        "=================================================================\n",
        process_status=0,
        identity=IDENTITY,
        baseline=baseline(),
    )

    assert result["accepted"] is False
    assert any("report_invalid" in error for error in result["errors"])


def test_excess_opening_separators_are_rejected() -> None:
    log = leak_log().replace(
        "=================================================================\n==42==",
        "=================================================================\n"
        "=========\n==42==",
    )
    result = classify_leak(log=log)

    assert result["accepted"] is False
    assert any("report_invalid" in error for error in result["errors"])


def test_markerless_summary_and_error_fragments_are_rejected() -> None:
    for log in (
        "SUMMARY AddressSanitizer: 7 byte(s) leaked in 1 allocation(s).\n",
        "==42==ERROR: LeakSanitizer: report was truncated\n",
    ):
        result = safety.classify_report(
            log,
            process_status=0,
            identity=IDENTITY,
            baseline=baseline(),
        )
        assert result["accepted"] is False
        assert any("report_invalid" in error for error in result["errors"])


def test_invalid_identity_shape_is_rejected_before_baseline_matching() -> None:
    invalid_identity = {
        "schema": "atune-python-safety-identity/v2",
        "source_archive": {},
        "compiler": {},
        "runtime": {},
        "wheel": {},
        "numpy": {},
        "workload": {},
    }
    result = safety.classify_report(
        "",
        process_status=0,
        identity=invalid_identity,
        baseline={**baseline(), "identity": invalid_identity},
    )

    assert result["accepted"] is False
    assert result["classification"] == "invalid_input"
    assert any("identity_invalid" in error for error in result["errors"])


def test_normalized_baseline_cannot_contain_a_raw_program_counter() -> None:
    invalid = {
        **LEAK_FINDING,
        "signature": [
            "#0 0x1111 in leaked /tmp/probe.c:10",
            "#1 (/tmp/probe+0x42) (BuildId: abc)",
        ],
    }
    result = classify_leak(reviewed=baseline(invalid))

    assert result["accepted"] is False
    assert any("baseline_invalid" in error for error in result["errors"])


def test_normalized_baseline_cannot_contain_unknown_frame_identity() -> None:
    invalid = {
        **LEAK_FINDING,
        "signature": ["#0 in ??", "#1 (/tmp/probe+0x42) (BuildId: abc)"],
    }
    result = classify_leak(reviewed=baseline(invalid))

    assert result["accepted"] is False
    assert any("baseline_invalid" in error for error in result["errors"])


def test_normalized_baseline_cannot_contain_unresolved_placeholder() -> None:
    invalid = {
        **LEAK_FINDING,
        "signature": [
            "#0 in <unknown module>",
            "#1 (/tmp/probe+0x42) (BuildId: abc)",
        ],
    }
    result = classify_leak(reviewed=baseline(invalid))

    assert result["accepted"] is False
    assert any("baseline_invalid" in error for error in result["errors"])


def test_placeholder_variants_cannot_be_reviewed_into_acceptance() -> None:
    for body in (
        "in <unknown_module>",
        "in unknown_module",
        "in <unresolved>",
        "in ??module",
        "in <not found>",
        "in <unknown-module>",
        "in <not_found>",
    ):
        invalid = {
            **LEAK_FINDING,
            "signature": [f"#0 {body}", "#1 (/tmp/probe+0x42) (BuildId: abc)"],
        }
        log = leak_log(
            stack=(f"#0 0x1111 {body}", "#1 0x2222 (/tmp/probe+0x42) (BuildId: abc)")
        )
        result = classify_leak(log=log, reviewed=baseline(invalid))
        assert result["accepted"] is False, body
        assert any("baseline_invalid" in error for error in result["errors"])


def test_runtime_policy_requires_resolved_slow_allocation_unwinding() -> None:
    identity = copy.deepcopy(IDENTITY)
    identity["runtime"]["options"][
        "ASAN_OPTIONS"
    ] = "detect_leaks=1:halt_on_error=1:abort_on_error=0:fast_unwind_on_malloc=0"
    result = safety.classify_report(
        "tests passed\n",
        process_status=0,
        identity=identity,
        baseline=baseline(identity=identity),
    )
    assert result["accepted"] is True

    for suffix in ("", ":fast_unwind_on_malloc=1"):
        invalid = copy.deepcopy(identity)
        invalid["runtime"]["options"]["ASAN_OPTIONS"] = (
            "detect_leaks=1:halt_on_error=1:abort_on_error=0" + suffix
        )
        rejected = safety.classify_report(
            "tests passed\n",
            process_status=0,
            identity=invalid,
            baseline=baseline(identity=invalid),
        )
        assert rejected["accepted"] is False
        assert any("identity_invalid" in error for error in rejected["errors"])


def test_runtime_options_require_canonical_unsuppressed_asan_lsan_policy() -> None:
    reordered = copy.deepcopy(IDENTITY)
    reordered["runtime"]["options"][
        "ASAN_OPTIONS"
    ] = "fast_unwind_on_malloc=0:abort_on_error=0:detect_leaks=1:halt_on_error=1"
    result = safety.classify_report(
        "tests passed\n",
        process_status=0,
        identity=reordered,
        baseline=baseline(identity=reordered),
    )

    assert result["accepted"] is True
    assert (
        reordered["runtime"]["options"]["ASAN_OPTIONS"]
        == "detect_leaks=1:halt_on_error=1:abort_on_error=0:fast_unwind_on_malloc=0"
    )

    for options in (
        {
            "ASAN_OPTIONS": (
                "detect_leaks=0:halt_on_error=1:abort_on_error=0:fast_unwind_on_malloc=0"
            ),
            "LSAN_OPTIONS": None,
        },
        {
            "ASAN_OPTIONS": (
                "detect_leaks=1:halt_on_error=1:abort_on_error=0:fast_unwind_on_malloc=0:exitcode=0"
            ),
            "LSAN_OPTIONS": None,
        },
        {
            "ASAN_OPTIONS": (
                "detect_leaks=1:halt_on_error=1:abort_on_error=0:fast_unwind_on_malloc=0"
            ),
            "LSAN_OPTIONS": "exitcode=0",
        },
        {
            "ASAN_OPTIONS": (
                "detect_leaks=1:halt_on_error=1:abort_on_error=0:fast_unwind_on_malloc=0"
            )
        },
        {
            "ASAN_OPTIONS": (
                "detect_leaks=1:halt_on_error=1:abort_on_error=0:fast_unwind_on_malloc=0"
            ),
            "LSAN_OPTIONS": None,
            "LSAN_SUPPRESSIONS": "/tmp/suppressions",
        },
    ):
        invalid = copy.deepcopy(IDENTITY)
        invalid["runtime"]["options"] = options
        try:
            safety.validate_identity(invalid)
        except safety.SafetyError:
            pass
        else:
            raise AssertionError(options)


def test_completion_is_bound_to_identity_log_stdout_and_status() -> None:
    log = leak_log()
    cases = [
        completion_for(log, status=0),
        completion_for(log + "changed\n"),
        completion_for(log, stdout=b"different\n"),
        completion_for(
            log,
            identity={
                **IDENTITY,
                "workload": {**IDENTITY["workload"], "mode": "other"},
            },
        ),
    ]
    for completion in cases:
        result = safety.classify_report(
            log,
            process_status=1,
            identity=IDENTITY,
            baseline=baseline(LEAK_FINDING),
            completion=completion,
            stdout=STDOUT,
        )
        assert result["accepted"] is False
        assert any("completion_invalid" in error for error in result["errors"])


def test_clean_log_with_failed_process_is_rejected() -> None:
    result = safety.classify_report(
        "tests passed\n",
        process_status=7,
        identity=IDENTITY,
        baseline=baseline(),
    )

    assert result["accepted"] is False
    assert any("process_exit_status" in error for error in result["errors"])


def test_cli_emits_json_and_nonzero_for_a_failed_process(tmp_path: Path) -> None:
    log = tmp_path / "run.log"
    identity = tmp_path / "identity.json"
    reviewed = tmp_path / "baseline.json"
    log.write_text("tests passed\n", encoding="utf-8")
    identity.write_text(json.dumps(IDENTITY), encoding="utf-8")
    reviewed.write_text(json.dumps(baseline()), encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(CHECKER),
            "--log",
            str(log),
            "--exit-status",
            "7",
            "--identity",
            str(identity),
            "--baseline",
            str(reviewed),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode != 0
    payload = json.loads(completed.stdout)
    assert payload["accepted"] is False
    assert payload["classification"] == "failed"


def test_cli_emits_accepted_json_for_a_reviewed_leak(tmp_path: Path) -> None:
    log_value = leak_log()
    log = tmp_path / "run.log"
    stdout = tmp_path / "stdout.log"
    identity = tmp_path / "identity.json"
    reviewed = tmp_path / "baseline.json"
    completion = tmp_path / "completion.json"
    log.write_text(log_value, encoding="utf-8")
    stdout.write_bytes(STDOUT)
    identity.write_text(json.dumps(IDENTITY), encoding="utf-8")
    reviewed.write_text(json.dumps(baseline(LEAK_FINDING)), encoding="utf-8")
    completion.write_text(json.dumps(completion_for(log_value)), encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            str(CHECKER),
            "--log",
            str(log),
            "--stdout",
            str(stdout),
            "--exit-status",
            "1",
            "--identity",
            str(identity),
            "--baseline",
            str(reviewed),
            "--completion",
            str(completion),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["accepted"] is True
    assert payload["classification"] == "reviewed_baseline"
    assert payload["summary"] == {"bytes": 7, "objects": 1}


def test_cli_reports_unknown_arguments_as_json(tmp_path: Path) -> None:
    completed = subprocess.run(
        [sys.executable, str(CHECKER), "--not-a-real-option"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode != 0
    assert json.loads(completed.stdout)["classification"] == "invalid_input"
