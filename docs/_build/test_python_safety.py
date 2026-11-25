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
        "version": "23.1.6",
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


ATUNE_PACKAGE = "/venv/lib/python3.10/site-packages/atune"
NUMPY_STACK = (
    "    #0 0x1111 in malloc /llvm/compiler-rt/lib/asan/asan_malloc_linux.cpp:67:3",
    "    #1 0x2222 (/py/lib/libpython3.10.so.1.0+0x4ff032)",
    "    #2 0x3333 (/venv/numpy/_core/_multiarray_umath.so+0x246faa) (BuildId: ab)",
)
CAPSULE_STACK = (
    "    #0 0x1111 in malloc /llvm/compiler-rt/lib/asan/asan_malloc_linux.cpp:67:3",
    "    #1 0x4444 in PyCapsule_New /py/Objects/capsule.c:53:15",
    "    #2 0x5555 (/venv/numpy/_core/_multiarray_umath.so+0x19e7fd) (BuildId: ab)",
)
EXTRA_STACK = (
    "    #0 0x1111 in malloc /llvm/compiler-rt/lib/asan/asan_malloc_linux.cpp:67:3",
    "    #1 0x6666 (/py/lib/python3.10/lib-dynload/_ctypes.so+0x1234)",
)


def records_log(*records: tuple[str, int, int, tuple[str, ...]], pid: int = 42) -> str:
    """Build one LeakSanitizer report from (kind, bytes, objects, frames)."""

    lines = [
        "lifecycle probe passed; acceptance_scope=ownership_only",
        "=================================================================",
        f"=={pid}==ERROR: LeakSanitizer: detected memory leaks",
        "",
    ]
    for kind, leaked, objects, frames in records:
        lines.append(
            f"{kind} leak of {leaked} byte(s) in {objects} object(s) allocated from:"
        )
        lines.extend(frames)
        lines.append("")
    total_bytes = sum(record[1] for record in records)
    total_objects = sum(record[2] for record in records)
    lines.append(
        f"SUMMARY: AddressSanitizer: {total_bytes} byte(s) leaked in "
        f"{total_objects} allocation(s)."
    )
    lines.append("")
    return "\n".join(lines)


PROBE_RECORDS: tuple[tuple[str, int, int, tuple[str, ...]], ...] = (
    ("Direct", 48, 1, CAPSULE_STACK),
    ("Indirect", 432, 9, NUMPY_STACK),
)


def lifecycle_evidence(mode: str = "normal") -> dict[str, Any]:
    """Return the fields of a lifecycle.py report that control mode reads."""

    evidence: dict[str, Any] = {
        "schema": 1,
        "probe": "atune.python.lifecycle",
        "mode": mode,
        "passed": True,
        "acceptance_scope": "ownership_only",
        "interpreter": {"executable": "/venv/bin/python", "version": "3.10.12"},
        "allocator": {
            "requested": "sanitizer",
            "asan_runtime_loaded": True,
            "pymalloc": False,
        },
        "config": {
            "cycles": 64,
            "warmup": 8,
            "trials_per_case": 4,
            "memory_observer": "none",
        },
        "numpy": {"name": "numpy", "version": "2.2.6", "installed": True},
        "package": {
            "name": "atune",
            "installed": True,
            "origin": f"{ATUNE_PACKAGE}/__init__.py",
        },
        "failures": [],
    }
    if mode == "atune-free-control":
        evidence["package"] = {"name": "atune", "installed": False, "origin": None}
        evidence["atune_modules"] = []
        evidence["pinned_references"] = ["numpy._core.multiarray._ARRAY_API"]
    return evidence


def classify_with_control(
    log: str | None = None,
    *,
    status: int = 1,
    probe: dict[str, Any] | None = None,
    control_log: str | None = None,
    control_status: int = 1,
    control: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return safety.classify_against_control(
        records_log(*PROBE_RECORDS) if log is None else log,
        process_status=status,
        probe_evidence=lifecycle_evidence() if probe is None else probe,
        control_log=(
            records_log(*PROBE_RECORDS, pid=43) if control_log is None else control_log
        ),
        control_status=control_status,
        control_evidence=(
            lifecycle_evidence("atune-free-control") if control is None else control
        ),
    )


def test_control_mode_accepts_a_report_the_control_reproduces() -> None:
    result = classify_with_control()

    assert result["accepted"] is True, result["errors"]
    assert result["classification"] == "control_reproduced"
    assert result["reproduced_stacks"] == 2
    assert result["summary"] == {"bytes": 480, "objects": 10}
    assert result["control_summary"] == {"bytes": 480, "objects": 10}
    assert result["identity"]["package"]["installed"] is True


def test_control_mode_accepts_control_records_the_probe_lacks() -> None:
    control_log = records_log(*PROBE_RECORDS, ("Direct", 16, 1, EXTRA_STACK), pid=43)

    result = classify_with_control(control_log=control_log)

    assert result["accepted"] is True, result["errors"]
    assert result["reproduced_stacks"] == 2


def test_control_mode_rejects_a_stack_the_control_lacks() -> None:
    log = records_log(*PROBE_RECORDS, ("Direct", 16, 1, EXTRA_STACK))

    result = classify_with_control(log)

    assert result["accepted"] is False
    assert result["classification"] == "failed"
    assert any(error.startswith("unreproduced_stack:") for error in result["errors"])


def test_control_mode_rejects_a_stack_matched_only_by_its_leaf_frames() -> None:
    truncated = NUMPY_STACK[:2]
    log = records_log(("Direct", 48, 1, CAPSULE_STACK), ("Indirect", 432, 9, truncated))

    result = classify_with_control(log)

    assert result["accepted"] is False
    assert any(error.startswith("unreproduced_stack:") for error in result["errors"])


def test_control_mode_keeps_direct_and_indirect_stacks_distinct() -> None:
    log = records_log(("Direct", 48, 1, CAPSULE_STACK), ("Direct", 432, 9, NUMPY_STACK))

    result = classify_with_control(log)

    assert result["accepted"] is False
    assert any(error.startswith("unreproduced_stack:") for error in result["errors"])


def test_control_mode_rejects_more_objects_than_the_control() -> None:
    log = records_log(
        ("Direct", 48, 1, CAPSULE_STACK), ("Indirect", 432, 10, NUMPY_STACK)
    )

    result = classify_with_control(log)

    assert result["accepted"] is False
    assert any(error.startswith("count_increase:") for error in result["errors"])


def test_control_mode_rejects_more_bytes_than_the_control() -> None:
    log = records_log(
        ("Direct", 48, 1, CAPSULE_STACK), ("Indirect", 440, 9, NUMPY_STACK)
    )

    result = classify_with_control(log)

    assert result["accepted"] is False
    assert any(error.startswith("bytes_increase:") for error in result["errors"])


def test_control_mode_rejects_a_frame_in_atunes_package() -> None:
    atune_stack = (
        *NUMPY_STACK[:2],
        f"    #2 0x7777 ({ATUNE_PACKAGE}/_atune.abi3.so+0x99) (BuildId: cd)",
    )
    record = ("Direct", 24, 1, atune_stack)
    log = records_log(*PROBE_RECORDS, record)
    control_log = records_log(*PROBE_RECORDS, record, pid=43)

    result = classify_with_control(log, control_log=control_log)

    assert result["accepted"] is False
    assert any(error.startswith("atune_frame:") for error in result["errors"])


def test_control_mode_rejects_an_unresolved_frame() -> None:
    unresolved = (*NUMPY_STACK[:2], "    #2 0x8888 (<unknown module>)")
    record = ("Direct", 24, 1, unresolved)
    log = records_log(*PROBE_RECORDS, record)
    control_log = records_log(*PROBE_RECORDS, record, pid=43)

    result = classify_with_control(log, control_log=control_log)

    assert result["accepted"] is False
    assert any(error.startswith("unresolved_frame:") for error in result["errors"])


def test_control_mode_rejects_a_leak_report_with_status_zero() -> None:
    result = classify_with_control(status=0)

    assert result["accepted"] is False
    assert any(error.startswith("process_exit_status:") for error in result["errors"])


def test_control_mode_rejects_a_control_status_its_report_contradicts() -> None:
    result = classify_with_control(control_status=0)

    assert result["accepted"] is False
    assert any(error.startswith("control_exit_status:") for error in result["errors"])


def test_control_mode_rejects_an_address_error_in_either_log() -> None:
    address_error = "==42==ERROR: AddressSanitizer: heap-use-after-free on address\n"

    probe_result = classify_with_control(address_error)
    control_result = classify_with_control(control_log=address_error)

    assert probe_result["classification"] == "invalid_input"
    assert probe_result["errors"][0].startswith("address_error:")
    assert control_result["classification"] == "invalid_input"
    assert control_result["errors"][0].startswith("control: address_error:")


def test_control_mode_accepts_a_clean_probe_with_status_zero() -> None:
    result = classify_with_control(
        "lifecycle probe passed\n", status=0, control_log="", control_status=0
    )

    assert result["accepted"] is True, result["errors"]
    assert result["classification"] == "clean"


def test_control_mode_rejects_a_clean_probe_with_a_failed_status() -> None:
    result = classify_with_control("lifecycle probe failed\n", status=1)

    assert result["accepted"] is False
    assert any(error.startswith("process_exit_status:") for error in result["errors"])


def test_control_mode_rejects_invalid_statuses() -> None:
    for status, control_status in ((True, 1), (1, "1")):
        result = classify_with_control(
            status=status, control_status=control_status  # type: ignore[arg-type]
        )
        assert result["classification"] == "invalid_input"
        assert result["errors"][0].split(":")[0] in {
            "process_status_invalid",
            "control_status_invalid",
        }


def test_control_mode_rejects_invalid_control_evidence() -> None:
    def changed(key: str, value: object) -> dict[str, Any]:
        evidence = lifecycle_evidence("atune-free-control")
        evidence[key] = value
        return evidence

    cases = [
        changed("mode", "normal"),
        changed("passed", False),
        changed("passed", 1),
        changed("schema", True),
        changed("atune_modules", ["atune"]),
        changed("atune_modules", None),
        changed("pinned_references", []),
        changed("pinned_references", ["numpy._core.umath._UFUNC_API"]),
        changed("package", {"name": "atune", "installed": True}),
        "not an object",
    ]
    for control in cases:
        result = classify_with_control(control=control)  # type: ignore[arg-type]
        assert result["classification"] == "invalid_input", control
        assert result["errors"][0].startswith("evidence_invalid:"), result["errors"]


def test_control_mode_rejects_invalid_probe_evidence() -> None:
    def changed(key: str, value: object) -> dict[str, Any]:
        evidence = lifecycle_evidence()
        evidence[key] = value
        return evidence

    cases = [
        changed("mode", "atune-free-control"),
        changed("passed", False),
        changed("acceptance_scope", "ownership_and_traced_growth"),
        changed("package", {"name": "atune", "installed": False, "origin": None}),
        changed("package", {"name": "atune", "installed": True, "origin": ""}),
        changed("allocator", {"requested": "pymalloc", "asan_runtime_loaded": True}),
        changed("allocator", {"requested": "sanitizer", "asan_runtime_loaded": False}),
    ]
    for probe in cases:
        result = classify_with_control(probe=probe)
        assert result["classification"] == "invalid_input", probe
        assert result["errors"][0].startswith("evidence_invalid:"), result["errors"]


def test_control_mode_requires_the_probes_process_shape() -> None:
    for key in ("interpreter", "numpy", "allocator", "config"):
        control = lifecycle_evidence("atune-free-control")
        control[key] = copy.deepcopy(control[key])
        control[key]["changed"] = True

        result = classify_with_control(control=control)

        assert result["classification"] == "invalid_input", key
        assert result["errors"] == [
            f"evidence_invalid: control.{key} differs from probe.{key}"
        ]


def _control_cli_files(tmp_path: Path, log: str) -> dict[str, Path]:
    files = {
        "log": tmp_path / "sanitizer.stderr",
        "probe": tmp_path / "sanitizer.json",
        "control_log": tmp_path / "atune-free-control.stderr",
        "control": tmp_path / "atune-free-control.json",
    }
    files["log"].write_text(log, encoding="utf-8")
    files["probe"].write_text(json.dumps(lifecycle_evidence()), encoding="utf-8")
    files["control_log"].write_text(
        records_log(*PROBE_RECORDS, pid=43), encoding="utf-8"
    )
    files["control"].write_text(
        json.dumps(lifecycle_evidence("atune-free-control")), encoding="utf-8"
    )
    return files


def _run_control_cli(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CHECKER), *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _control_cli_arguments(files: dict[str, Path]) -> list[str]:
    return [
        "--log",
        str(files["log"]),
        "--exit-status",
        "1",
        "--probe-evidence",
        str(files["probe"]),
        "--control-log",
        str(files["control_log"]),
        "--control-exit-status",
        "1",
        "--control-evidence",
        str(files["control"]),
    ]


def test_cli_control_mode_accepts_a_reproduced_report(tmp_path: Path) -> None:
    files = _control_cli_files(tmp_path, records_log(*PROBE_RECORDS))

    completed = _run_control_cli(*_control_cli_arguments(files))

    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["accepted"] is True
    assert payload["classification"] == "control_reproduced"


def test_cli_control_mode_rejects_an_unreproduced_report(tmp_path: Path) -> None:
    log = records_log(*PROBE_RECORDS, ("Direct", 16, 1, EXTRA_STACK))
    files = _control_cli_files(tmp_path, log)

    completed = _run_control_cli(*_control_cli_arguments(files))

    assert completed.returncode == 1
    payload = json.loads(completed.stdout)
    assert payload["accepted"] is False
    assert any(error.startswith("unreproduced_stack:") for error in payload["errors"])


def test_cli_control_mode_argument_errors(tmp_path: Path) -> None:
    files = _control_cli_files(tmp_path, records_log(*PROBE_RECORDS))
    arguments = _control_cli_arguments(files)
    without_evidence = arguments[:-2]
    with_baseline = [*arguments, "--baseline", str(files["probe"])]
    without_control_log = [
        value
        for index, value in enumerate(arguments)
        if arguments[index - 1 if index else 0] != "--control-log"
        and value != "--control-log"
    ]
    from_stdin = [*arguments[:1], "-", *arguments[2:]]
    bad_status = [*arguments[:3], "one", *arguments[4:]]

    expected = [
        (without_evidence, "arguments_missing: --control-evidence"),
        (with_baseline, "arguments_invalid: --control-log cannot be combined"),
        (without_control_log, "arguments_invalid: --probe-evidence"),
        (from_stdin, "arguments_invalid: control mode reads files, not stdin"),
        (bad_status, "process_status_invalid:"),
    ]
    for argv, message in expected:
        completed = _run_control_cli(*argv)
        assert completed.returncode == 1, argv
        payload = json.loads(completed.stdout)
        assert payload["classification"] == "invalid_input"
        assert payload["errors"][0].startswith(message), payload["errors"]


def test_llvm_target_triple_in_a_runtime_path_is_not_a_placeholder() -> None:
    frame = (
        "    #0 0x7346bf14baf4  (/llvm/lib/clang/22/lib/x86_64-unknown-linux-gnu/"
        "libclang_rt.asan.so+0x14baf4)"
    )

    assert safety.normalize_frame(frame) == (
        "#0 (/llvm/lib/clang/22/lib/x86_64-unknown-linux-gnu/"
        "libclang_rt.asan.so+0x14baf4)"
    )
    for placeholder in ("(<unknown module>)", "(unknown-module)", "in unknown"):
        with_triple = f"#0 0x1111 {placeholder} x86_64-unknown-linux-gnu"
        assert safety._contains_unresolved_placeholder(with_triple), placeholder
