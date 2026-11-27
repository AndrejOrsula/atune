#!/usr/bin/env python3
"""Fail-closed offline classifier for Python ASan/LSan reports.

The checker has no suppression database and never writes a baseline.  The
caller supplies the complete run identity and an explicitly reviewed
baseline.  An empty baseline accepts only a genuinely clean process with a
successful exit status.  An unsuppressed leak report keeps LeakSanitizer's
ordinary non-zero status; accepting it requires a reviewed bounded baseline
and separate, identity-bound workload-completion evidence.  No sanitizer
``exitcode`` override is part of this contract: an ASan address error or a
crash remains a failure even if a caller supplies misleading completion data.

Control and completion evidence contain an immutable artifact SHA and an
explicit independent-review assertion.  This checker validates their shape
and binds the supplied hashes to the capture, but it does not read those
external artifacts or replace the required human-independent review.

The control mode (``--control-log``) accepts a leak report without a
baseline when a control process from the same job reproduces it: the
installed-wheel lifecycle probe's own file, run on the same sanitizer
interpreter with ``--atune-free-control``, which imports NumPy through the
probe's call chain, holds the NumPy capsule references rust-numpy holds, and
never imports atune.  Every probe leak stack must appear in the control's
report with the same kind and the same full normalized frames, and with no
more bytes or objects.  No totals are subtracted, nothing matches by library
or function name, and a stack with an unresolved frame or a frame in atune's
package never passes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, BinaryIO

REPORT_SCHEMA = "atune-python-safety-report/v1"
IDENTITY_SCHEMA = "atune-python-safety-identity/v2"
BASELINE_SCHEMA = "atune-python-safety-baseline/v1"
COMPLETION_SCHEMA = "atune-python-safety-completion/v1"
LIFECYCLE_SCHEMA = 1
LIFECYCLE_PROBE = "atune.python.lifecycle"
# Mirrors RUST_NUMPY_PINNED_CAPSULES in crates/atune_py/tests/safety/lifecycle.py:
# rust-numpy 0.30's `get_numpy_api` keeps one reference to each NumPy C-API
# capsule it uses and never releases it.
RUST_NUMPY_PINNED_REFERENCES = ("numpy._core.multiarray._ARRAY_API",)

REQUIRED_IDENTITY_KEYS = (
    "source_archive",
    "compiler",
    "runtime",
    "wheel",
    "numpy",
    "workload",
)
REQUIRED_ARTIFACT_FIELDS = ("name", "version", "sha256")
_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")

_FRAME_RE = re.compile(r"^#(?P<index>[0-9]+) (?P<body>.+?)$")
_RAW_FRAME_RE = re.compile(
    r"^\s*#(?P<index>[0-9]+)\s+" r"(?P<pc>0[xX][0-9a-fA-F]+)(?:\s+(?P<body>.*?))?\s*$"
)
_LEAK_HEADER_RE = re.compile(
    r"^(?P<kind>Direct|Indirect) leak of (?P<bytes>[0-9]+) byte\(s\) in "
    r"(?P<objects>[0-9]+) object\(s\) allocated from:$"
)
_SUMMARY_RE = re.compile(
    r"^SUMMARY: AddressSanitizer: (?P<bytes>[0-9]+) byte\(s\) leaked in "
    r"(?P<objects>[0-9]+) allocation\(s\)\.$"
)
_PID_PREFIX_RE = re.compile(r"^\s*==[0-9]+==\s*")
_LSAN_MARKER = "ERROR: LeakSanitizer: detected memory leaks"
_ADDRESS_ERROR_RE = re.compile(r"^ERROR: AddressSanitizer:\s*.+$")
_OPENING_SEPARATOR = "=" * 65
_ASAN_OPTION_ORDER = (
    "detect_leaks",
    "halt_on_error",
    "abort_on_error",
    "fast_unwind_on_malloc",
)
_SANITIZER_OPTION_KEY_RE = re.compile(
    r"(?:asan|lsan|sanitizer|suppress|suppression|exitcode|leak|scan)",
    re.IGNORECASE,
)


class SafetyError(ValueError):
    """An input report, identity, completion record, or baseline is unsafe."""


def _without_pid_prefix(line: str) -> str:
    return _PID_PREFIX_RE.sub("", line, count=1)


def _meaningful_frame_body(body: str) -> bool:
    compact = " ".join(body.split())
    if not compact:
        return False
    lowered = compact.casefold()
    if _contains_unresolved_placeholder(lowered):
        return False
    if lowered in {
        "?",
        "??",
        "?? ?",
        "in",
        "in ?",
        "in ??",
        "unknown",
        "<unknown>",
        "in unknown",
        "in <unknown>",
    }:
        return False
    if re.fullmatch(r"(?:in\s+)?[? ]+", compact):
        return False
    if compact.startswith("in ") and compact[3:].strip(" ?") == "":
        return False
    return True


def _contains_unresolved_placeholder(body: str) -> bool:
    lowered = body.casefold()
    # A hyphen joins the word to a name, as in the target triple of LLVM's
    # runtime directory (`lib/x86_64-unknown-linux-gnu/libclang_rt.asan.so`),
    # so it does not make a placeholder.
    return bool(
        "??" in lowered
        or re.search(
            r"(?<![\w-])(?:unknown|unresolved)(?:[_\s-]+module)?(?![\w-])", lowered
        )
        or re.search(r"[<(]\s*not[_\s-]+found\s*[>)]", lowered)
    )


def normalize_frame(frame: str) -> str:
    """Normalize one raw frame while retaining identity-bearing text.

    Only a leading sanitizer PID marker and the leading program counter are
    removed.  Function names, source paths, module paths, module offsets,
    build IDs, and frame order remain part of the signature.
    """

    match = _RAW_FRAME_RE.fullmatch(_without_pid_prefix(frame).strip())
    if match is None:
        raise SafetyError("report_invalid: malformed stack frame")
    index = int(match.group("index"))
    body = " ".join((match.group("body") or "").split())
    if not _meaningful_frame_body(body):
        raise SafetyError(
            "report_invalid: stack frame has no function or module identity"
        )
    return f"#{index} {body}"


def _normalize_report_frame(frame: str) -> str:
    """Normalize a report frame while retaining unresolved raw evidence.

    The actual sanitizer can emit an unknown-module tail frame containing a
    valid raw PC.  Keep that frame in the parsed report so diagnostics remain
    reviewable; :func:`normalize_frame` and baseline validation still reject
    the unresolved identity, so it can never establish acceptance.
    """

    try:
        return normalize_frame(frame)
    except SafetyError:
        match = _RAW_FRAME_RE.fullmatch(_without_pid_prefix(frame).strip())
        if match is None:
            raise
        index = int(match.group("index"))
        body = " ".join((match.group("body") or "").split())
        if not body or not _contains_unresolved_placeholder(body):
            raise
        return f"#{index} {body}"


def _validate_normalized_frame(frame: object, context: str) -> str:
    if not isinstance(frame, str):
        raise SafetyError(f"baseline_invalid: {context} must be a string")
    match = _FRAME_RE.fullmatch(frame)
    if match is None:
        raise SafetyError(f"baseline_invalid: {context} is not normalized")
    body = " ".join(match.group("body").split())
    if body != match.group("body") or not _meaningful_frame_body(body):
        raise SafetyError(f"baseline_invalid: {context} has no frame identity")
    if re.fullmatch(r"0[xX][0-9a-fA-F]+", body.split(maxsplit=1)[0]):
        raise SafetyError(f"baseline_invalid: {context} contains a raw address")
    canonical = f"#{int(match.group('index'))} {body}"
    if canonical != frame:
        raise SafetyError(f"baseline_invalid: {context} is not canonical")
    return canonical


def _is_separator(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and set(stripped) == {"="}


def _frame_indices_are_contiguous(frames: list[str]) -> None:
    indexes: list[int] = []
    for frame in frames:
        match = _FRAME_RE.fullmatch(frame)
        if match is None:
            raise SafetyError("report_invalid: malformed normalized stack frame")
        indexes.append(int(match.group("index")))
    if indexes != list(range(len(frames))):
        raise SafetyError("report_invalid: stack frame indexes are not contiguous")


def _parse_leak_header(line: str) -> tuple[str, int, int] | None:
    match = _LEAK_HEADER_RE.fullmatch(_without_pid_prefix(line).strip())
    if match is None:
        return None
    return (
        match.group("kind").lower(),
        int(match.group("bytes")),
        int(match.group("objects")),
    )


def _parse_summary(line: str) -> tuple[int, int] | None:
    match = _SUMMARY_RE.fullmatch(_without_pid_prefix(line).strip())
    if match is None:
        return None
    return int(match.group("bytes")), int(match.group("objects"))


def _looks_like_partial_leak_line(stripped: str) -> bool:
    return bool(re.match(r"^(?:Direct|Indirect) leak\b", stripped))


def parse_report(log: str) -> dict[str, Any]:
    """Parse a complete leak report, or prove that it is sanitizer-clean."""

    if not isinstance(log, str):
        raise SafetyError("report_invalid: log must be text")
    lines = log.splitlines()
    marker_indexes: list[int] = []
    summary_indexes: list[int] = []
    leak_header_indexes: list[int] = []
    for index, line in enumerate(lines):
        stripped = _without_pid_prefix(line).strip()
        if stripped == _LSAN_MARKER:
            marker_indexes.append(index)
            continue
        if _parse_summary(line) is not None:
            summary_indexes.append(index)
            continue
        if _parse_leak_header(line) is not None:
            leak_header_indexes.append(index)
            continue
        if stripped.startswith("SUMMARY"):
            raise SafetyError(
                f"report_invalid: incomplete sanitizer diagnostic: {stripped}"
            )
        if _ADDRESS_ERROR_RE.fullmatch(stripped):
            raise SafetyError(f"address_error: {stripped}")
        if "AddressSanitizer" in stripped:
            raise SafetyError(
                f"address_error: unrecognized AddressSanitizer diagnostic: {stripped}"
            )
        if "LeakSanitizer" in stripped:
            raise SafetyError(
                f"report_invalid: unrecognized LeakSanitizer diagnostic: {stripped}"
            )
        if "Sanitizer" in stripped:
            raise SafetyError(
                f"report_invalid: unrecognized sanitizer diagnostic: {stripped}"
            )
        if _looks_like_partial_leak_line(stripped):
            raise SafetyError(
                f"report_invalid: incomplete sanitizer diagnostic: {stripped}"
            )
        if _PID_PREFIX_RE.match(line) and not _RAW_FRAME_RE.fullmatch(stripped):
            raise SafetyError(
                f"report_invalid: unrecognized sanitizer PID framing: {line!r}"
            )

    if not marker_indexes:
        if any(_is_separator(line) for line in lines):
            raise SafetyError(
                "report_invalid: sanitizer separator has no complete report"
            )
        if any(
            re.match(r"^#[0-9]+", _without_pid_prefix(line).strip()) for line in lines
        ):
            raise SafetyError("report_invalid: stack frame is outside a complete leak")
        if summary_indexes or leak_header_indexes:
            raise SafetyError(
                "report_invalid: leak diagnostics lack a LeakSanitizer marker"
            )
        return {"kind": "clean", "findings": [], "summary": None}
    if len(marker_indexes) != 1:
        raise SafetyError("report_invalid: multiple LeakSanitizer reports")
    if len(summary_indexes) != 1:
        raise SafetyError("missing_summary: expected exactly one leak summary")
    marker_index = marker_indexes[0]
    summary_index = summary_indexes[0]
    opening_separators = [
        line.strip() for line in lines[:marker_index] if _is_separator(line)
    ]
    if opening_separators != [_OPENING_SEPARATOR]:
        raise SafetyError(
            "report_invalid: expected exactly one standard opening separator"
        )
    if summary_index <= marker_index:
        raise SafetyError("report_invalid: leak summary precedes the report")
    if any(
        index < marker_index
        and re.match(r"^#[0-9]+", _without_pid_prefix(lines[index]).strip())
        for index in range(marker_index)
    ):
        raise SafetyError("report_invalid: stack frame is outside a complete leak")
    if any(index < marker_index for index in leak_header_indexes):
        raise SafetyError("report_invalid: leak block precedes the report marker")

    findings: list[dict[str, Any]] = []
    cursor = marker_index + 1
    while cursor < summary_index:
        line = lines[cursor]
        if not line.strip():
            cursor += 1
            continue
        if _is_separator(line):
            raise SafetyError("report_invalid: separator interrupts leak framing")
        header = _parse_leak_header(line)
        if header is None:
            raise SafetyError(
                f"report_invalid: unexpected sanitizer line {cursor + 1}: {line!r}"
            )
        kind, bytes_leaked, objects = header
        if bytes_leaked <= 0 or objects <= 0:
            raise SafetyError(
                "report_invalid: leak block must have positive bytes and objects"
            )
        raw_stack: list[str] = []
        normalized_stack: list[str] = []
        cursor += 1
        while cursor < summary_index:
            candidate = lines[cursor]
            if not candidate.strip():
                cursor += 1
                continue
            if _is_separator(candidate):
                raise SafetyError("report_invalid: separator interrupts stack framing")
            if _parse_leak_header(candidate) is not None:
                break
            if _RAW_FRAME_RE.fullmatch(_without_pid_prefix(candidate).strip()) is None:
                raise SafetyError(
                    f"report_invalid: malformed stack frame at line {cursor + 1}"
                )
            raw_stack.append(candidate)
            normalized_stack.append(_normalize_report_frame(candidate))
            cursor += 1
        if not normalized_stack:
            raise SafetyError("report_invalid: leak block has no stack frames")
        _frame_indices_are_contiguous(normalized_stack)
        findings.append(
            {
                "kind": kind,
                "bytes": bytes_leaked,
                "objects": objects,
                "signature": normalized_stack,
                "raw_stack": raw_stack,
                "raw_header": line,
            }
        )
    if not findings:
        raise SafetyError("report_invalid: leak report has no leak blocks")

    summary = _parse_summary(lines[summary_index])
    assert summary is not None
    summary_bytes, summary_objects = summary
    if summary_bytes <= 0 or summary_objects <= 0:
        raise SafetyError(
            "report_invalid: leak summary must have positive bytes and allocations"
        )
    block_bytes = sum(finding["bytes"] for finding in findings)
    block_objects = sum(finding["objects"] for finding in findings)
    if (block_bytes, block_objects) != (summary_bytes, summary_objects):
        raise SafetyError(
            "summary_mismatch: leak blocks total "
            f"{block_bytes} bytes/{block_objects} objects, summary reports "
            f"{summary_bytes} bytes/{summary_objects} objects"
        )
    for trailing in lines[summary_index + 1 :]:
        if trailing.strip():
            raise SafetyError(
                f"report_invalid: unexpected text after leak summary: {trailing!r}"
            )
    return {
        "kind": "leaks",
        "findings": findings,
        "summary": {"bytes": summary_bytes, "objects": summary_objects},
    }


def _non_empty_json_value(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict)):
        return bool(value)
    return True


def _validate_json_value(value: object, path: str = "identity") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SafetyError(f"identity_invalid: {path} is not finite")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise SafetyError(f"identity_invalid: {path} has a non-string key")
            _validate_json_value(item, f"{path}.{key}")
        return
    raise SafetyError(f"identity_invalid: {path} is not JSON")


def _require_non_empty_string(value: object, path: str, error_prefix: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise SafetyError(f"{error_prefix}: {path} must be a non-empty string")


def _require_sha256(value: object, path: str, error_prefix: str) -> None:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise SafetyError(f"{error_prefix}: {path} must be 64 hexadecimal characters")


def _validate_artifact(value: object, path: str, error_prefix: str) -> None:
    if not isinstance(value, dict):
        raise SafetyError(f"{error_prefix}: {path} must be an object")
    for field in REQUIRED_ARTIFACT_FIELDS:
        if field not in value:
            raise SafetyError(f"{error_prefix}: {path}.{field} is required")
    _require_non_empty_string(value["name"], f"{path}.name", error_prefix)
    _require_non_empty_string(value["version"], f"{path}.version", error_prefix)
    _require_sha256(value["sha256"], f"{path}.sha256", error_prefix)


def _canonical_asan_options(value: object, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise SafetyError(
            f"identity_invalid: {path} must contain the exact ASan option policy"
        )
    options: dict[str, str] = {}
    for item in value.split(":"):
        if not item or item.count("=") != 1:
            raise SafetyError(
                f"identity_invalid: {path} has malformed sanitizer options"
            )
        key, option_value = item.split("=", 1)
        if not key or key in options:
            raise SafetyError(
                f"identity_invalid: {path} has duplicate or empty option names"
            )
        options[key] = option_value
    expected = {
        "detect_leaks": "1",
        "halt_on_error": "1",
        "abort_on_error": "0",
        "fast_unwind_on_malloc": "0",
    }
    if options != expected:
        raise SafetyError(
            f"identity_invalid: {path} must be exactly "
            "detect_leaks=1, halt_on_error=1, abort_on_error=0, fast_unwind_on_malloc=0"
        )
    return ":".join(f"{key}={expected[key]}" for key in _ASAN_OPTION_ORDER)


def _validate_runtime_options(options: object) -> dict[str, Any]:
    path = "identity.runtime.options"
    if not isinstance(options, dict) or not options:
        raise SafetyError(f"identity_invalid: {path} must be a non-empty object")
    if "ASAN_OPTIONS" not in options:
        raise SafetyError(f"identity_invalid: {path}.ASAN_OPTIONS is required")
    if "LSAN_OPTIONS" not in options:
        raise SafetyError(f"identity_invalid: {path}.LSAN_OPTIONS is required")
    canonical = _canonical_asan_options(options["ASAN_OPTIONS"], f"{path}.ASAN_OPTIONS")
    if options["LSAN_OPTIONS"] is not None:
        raise SafetyError(f"identity_invalid: {path}.LSAN_OPTIONS must be null/unset")
    for key in options:
        if key in {"ASAN_OPTIONS", "LSAN_OPTIONS"}:
            continue
        if _SANITIZER_OPTION_KEY_RE.search(key):
            raise SafetyError(
                f"identity_invalid: {path}.{key} is an unapproved sanitizer option"
            )
    options["ASAN_OPTIONS"] = canonical
    return options


def validate_identity(identity: object) -> dict[str, Any]:
    """Validate and return a complete concrete run identity."""

    if not isinstance(identity, dict):
        raise SafetyError("identity_invalid: identity must be a JSON object")
    _validate_json_value(identity)
    if identity.get("schema") != IDENTITY_SCHEMA:
        raise SafetyError(f"identity_invalid: schema must be {IDENTITY_SCHEMA!r}")
    missing = [
        key
        for key in REQUIRED_IDENTITY_KEYS
        if key not in identity or not _non_empty_json_value(identity[key])
    ]
    if missing:
        raise SafetyError(
            "identity_invalid: missing non-empty identity groups: " + ", ".join(missing)
        )
    for key in ("source_archive", "compiler", "wheel", "numpy"):
        _validate_artifact(identity[key], f"identity.{key}", "identity_invalid")

    runtime = identity["runtime"]
    if not isinstance(runtime, dict):
        raise SafetyError("identity_invalid: identity.runtime must be an object")
    for field in ("name", "version", "sha256", "options", "build_flags"):
        if field not in runtime:
            raise SafetyError(f"identity_invalid: identity.runtime.{field} is required")
    _require_non_empty_string(
        runtime["name"], "identity.runtime.name", "identity_invalid"
    )
    _require_non_empty_string(
        runtime["version"], "identity.runtime.version", "identity_invalid"
    )
    _require_sha256(runtime["sha256"], "identity.runtime.sha256", "identity_invalid")
    _validate_runtime_options(runtime["options"])
    if not isinstance(runtime["build_flags"], list) or not runtime["build_flags"]:
        raise SafetyError(
            "identity_invalid: identity.runtime.build_flags must be a non-empty list"
        )
    if not all(
        isinstance(flag, str) and flag.strip() for flag in runtime["build_flags"]
    ):
        raise SafetyError(
            "identity_invalid: identity.runtime.build_flags entries must be strings"
        )

    workload = identity["workload"]
    if not isinstance(workload, dict):
        raise SafetyError("identity_invalid: identity.workload must be an object")
    for field in ("name", "mode", "cycles", "seed", "attestation_sha256"):
        if field not in workload:
            raise SafetyError(
                f"identity_invalid: identity.workload.{field} is required"
            )
    _require_non_empty_string(
        workload["name"], "identity.workload.name", "identity_invalid"
    )
    _require_non_empty_string(
        workload["mode"], "identity.workload.mode", "identity_invalid"
    )
    if (
        not isinstance(workload["cycles"], int)
        or isinstance(workload["cycles"], bool)
        or workload["cycles"] <= 0
    ):
        raise SafetyError(
            "identity_invalid: identity.workload.cycles must be a positive integer"
        )
    if not _non_empty_json_value(workload["seed"]):
        raise SafetyError("identity_invalid: identity.workload.seed must be non-empty")
    _require_sha256(
        workload["attestation_sha256"],
        "identity.workload.attestation_sha256",
        "identity_invalid",
    )
    return identity


def _canonical_json(value: object) -> str:
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        )
    except (TypeError, ValueError) as error:
        raise SafetyError(f"identity_invalid: value is not JSON: {error}") from error


def identity_digest(identity: object) -> str:
    """Return the SHA-256 digest bound into completion evidence."""

    checked = validate_identity(identity)
    return hashlib.sha256(_canonical_json(checked).encode("utf-8")).hexdigest()


def same_identity(left: object, right: object) -> bool:
    """Compare identities including every supplied nested field."""

    return _canonical_json(left) == _canonical_json(right)


def _duplicate_free_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON number: {value}")


def load_json(path: Path) -> object:
    """Load strict JSON from *path*, rejecting duplicate object keys."""

    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(
                stream,
                object_pairs_hook=_duplicate_free_pairs,
                parse_constant=_reject_json_constant,
            )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise SafetyError(f"json_invalid: {path}: {error}") from error


def _validate_evidence(
    evidence: object,
    context: str,
) -> dict[str, Any]:
    if not isinstance(evidence, dict):
        raise SafetyError(f"{context}: evidence must be an object")
    expected = {"reference", "sha256", "reviewed_independent"}
    unknown = sorted(set(evidence) - expected)
    if unknown:
        raise SafetyError(f"{context}: evidence has unknown fields: {unknown}")
    _require_non_empty_string(
        evidence.get("reference"), f"{context}.reference", context
    )
    _require_sha256(evidence.get("sha256"), f"{context}.sha256", context)
    if evidence.get("reviewed_independent") is not True:
        raise SafetyError(f"{context}: evidence must set reviewed_independent=true")
    reference = evidence["reference"].strip().casefold()
    if reference in {"numpy", "python", "cpython", "atune"}:
        raise SafetyError(f"{context}: package name is not independent evidence")
    return evidence


def _validate_baseline_finding(finding: object, index: int) -> dict[str, Any]:
    if not isinstance(finding, dict):
        raise SafetyError(f"baseline_invalid: finding {index} must be an object")
    expected = {"kind", "signature", "max_bytes", "max_objects", "control_evidence"}
    unknown = sorted(set(finding) - expected)
    if unknown:
        raise SafetyError(
            f"baseline_invalid: finding {index} has unknown fields: {unknown}"
        )
    if finding.get("kind") not in {"direct", "indirect"}:
        raise SafetyError(
            f"baseline_invalid: finding {index} kind must be direct or indirect"
        )
    signature = finding.get("signature")
    if not isinstance(signature, list) or not signature:
        raise SafetyError(
            "baseline_invalid: finding "
            f"{index} signature must be a non-empty frame list"
        )
    normalized_signature = [
        _validate_normalized_frame(frame, f"finding {index} frame {frame_number}")
        for frame_number, frame in enumerate(signature)
    ]
    try:
        _frame_indices_are_contiguous(normalized_signature)
    except SafetyError as error:
        raise SafetyError(
            f"baseline_invalid: finding {index} frame indexes are not contiguous"
        ) from error
    for field in ("max_bytes", "max_objects"):
        value = finding.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise SafetyError(
                "baseline_invalid: finding "
                f"{index} {field} must be a non-negative integer"
            )
    controls = finding.get("control_evidence")
    if not isinstance(controls, list) or not controls:
        raise SafetyError(
            f"baseline_invalid: finding {index} needs independent control evidence"
        )
    for control_number, control in enumerate(controls):
        _validate_evidence(
            control,
            f"baseline_invalid: finding {index} control {control_number}",
        )
    finding["signature"] = normalized_signature
    return finding


def validate_baseline(baseline: object, identity: dict[str, Any]) -> dict[str, Any]:
    """Validate an explicitly reviewed baseline bound to *identity*."""

    if not isinstance(baseline, dict):
        raise SafetyError("baseline_invalid: baseline must be a JSON object")
    expected = {"schema", "reviewed", "identity", "findings"}
    unknown = sorted(set(baseline) - expected)
    if unknown:
        raise SafetyError(f"baseline_invalid: unknown fields: {unknown}")
    if baseline.get("schema") != BASELINE_SCHEMA:
        raise SafetyError(f"baseline_invalid: schema must be {BASELINE_SCHEMA!r}")
    if baseline.get("reviewed") is not True:
        raise SafetyError(
            "baseline_invalid: baseline must explicitly set reviewed=true"
        )
    baseline_identity = validate_identity(baseline.get("identity"))
    if not same_identity(baseline_identity, identity):
        raise SafetyError(
            "identity_mismatch: baseline identity differs from supplied identity"
        )
    findings = baseline.get("findings")
    if not isinstance(findings, list):
        raise SafetyError("baseline_invalid: findings must be a JSON list")
    keys: set[tuple[str, tuple[str, ...]]] = set()
    for index, finding in enumerate(findings):
        validated = _validate_baseline_finding(finding, index)
        key = (validated["kind"], tuple(validated["signature"]))
        if key in keys:
            raise SafetyError(f"baseline_invalid: duplicate finding {index}")
        keys.add(key)
    return baseline


def _bytes_for_hash(value: bytes | str, context: str) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8")
    raise SafetyError(f"{context}: value must be bytes or text")


def validate_completion(
    completion: object,
    identity: dict[str, Any],
    log: str,
    stdout: bytes | str | None,
    process_status: int,
) -> dict[str, Any]:
    """Validate capture hashes and independent workload completion evidence."""

    if not isinstance(completion, dict):
        raise SafetyError("completion_invalid: completion must be a JSON object")
    expected = {
        "schema",
        "passed",
        "identity_sha256",
        "log_sha256",
        "stdout_sha256",
        "exit_status",
        "workload",
    }
    unknown = sorted(set(completion) - expected)
    if unknown:
        raise SafetyError(f"completion_invalid: unknown fields: {unknown}")
    if completion.get("schema") != COMPLETION_SCHEMA:
        raise SafetyError(f"completion_invalid: schema must be {COMPLETION_SCHEMA!r}")
    if completion.get("passed") is not True:
        raise SafetyError("completion_invalid: passed must be true")
    _require_sha256(
        completion.get("identity_sha256"),
        "completion_invalid: identity_sha256",
        "completion_invalid",
    )
    if completion["identity_sha256"].casefold() != identity_digest(identity):
        raise SafetyError("completion_invalid: identity hash does not match capture")
    _require_sha256(
        completion.get("log_sha256"),
        "completion_invalid: log_sha256",
        "completion_invalid",
    )
    actual_log_hash = hashlib.sha256(log.encode("utf-8")).hexdigest()
    if completion["log_sha256"].casefold() != actual_log_hash:
        raise SafetyError("completion_invalid: log hash does not match capture")
    if stdout is None:
        raise SafetyError("completion_invalid: stdout bytes are required")
    stdout_bytes = _bytes_for_hash(stdout, "completion_invalid: stdout")
    _require_sha256(
        completion.get("stdout_sha256"),
        "completion_invalid: stdout_sha256",
        "completion_invalid",
    )
    actual_stdout_hash = hashlib.sha256(stdout_bytes).hexdigest()
    if completion["stdout_sha256"].casefold() != actual_stdout_hash:
        raise SafetyError("completion_invalid: stdout hash does not match capture")
    exit_status = completion.get("exit_status")
    if (
        not isinstance(exit_status, int)
        or isinstance(exit_status, bool)
        or exit_status != process_status
    ):
        raise SafetyError("completion_invalid: exit status does not match capture")

    workload = completion.get("workload")
    if not isinstance(workload, dict):
        raise SafetyError("completion_invalid: workload must be an object")
    expected_workload = {"completed", "identity", "evidence"}
    unknown_workload = sorted(set(workload) - expected_workload)
    if unknown_workload:
        raise SafetyError(
            f"completion_invalid: workload has unknown fields: {unknown_workload}"
        )
    if workload.get("completed") is not True:
        raise SafetyError("completion_invalid: workload.completed must be true")
    if not same_identity(workload.get("identity"), identity["workload"]):
        raise SafetyError(
            "completion_invalid: workload identity does not match capture"
        )
    _validate_evidence(workload.get("evidence"), "completion_invalid: workload")
    return completion


def _empty_result(identity: dict[str, Any], process_status: int) -> dict[str, Any]:
    return {
        "schema": REPORT_SCHEMA,
        "classification": "failed",
        "accepted": False,
        "process_status": process_status,
        "identity": identity,
        "findings": [],
        "summary": None,
        "errors": [],
    }


def _finding_key(finding: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
    return finding["kind"], tuple(finding["signature"])


def _baseline_by_key(
    baseline: dict[str, Any],
) -> dict[tuple[str, tuple[str, ...]], dict[str, Any]]:
    return {
        (finding["kind"], tuple(finding["signature"])): finding
        for finding in baseline["findings"]
    }


def classify_report(
    log: str,
    process_status: int,
    identity: object,
    baseline: object,
    completion: object | None = None,
    stdout: bytes | str | None = None,
) -> dict[str, Any]:
    """Classify one raw sanitizer log against one reviewed baseline.

    A clean status-zero process may be classified without completion evidence.
    A leak report must retain status one and supply both completion evidence and
    stdout bytes whose digests are bound by that evidence.
    """

    if not isinstance(process_status, int) or isinstance(process_status, bool):
        result = _empty_result(identity if isinstance(identity, dict) else {}, -1)
        result["classification"] = "invalid_input"
        result["errors"] = ["process_status_invalid: process status must be an integer"]
        return result
    try:
        checked_identity = validate_identity(identity)
        checked_baseline = validate_baseline(baseline, checked_identity)
    except SafetyError as error:
        result = _empty_result(
            identity if isinstance(identity, dict) else {}, process_status
        )
        result["classification"] = "invalid_input"
        result["errors"] = [str(error)]
        return result

    result = _empty_result(checked_identity, process_status)
    try:
        parsed = parse_report(log)
    except SafetyError as error:
        result["classification"] = "invalid_input"
        result["errors"].append(str(error))
        return result
    result["findings"] = parsed["findings"]
    if parsed["summary"] is not None:
        result["summary"] = parsed["summary"]

    if parsed["kind"] == "clean":
        if process_status != 0:
            result["errors"].append(
                "process_exit_status: clean process exited with status "
                f"{process_status}"
            )
            return result
        if stdout is not None and completion is None:
            result["classification"] = "invalid_input"
            result["errors"].append(
                "completion_invalid: stdout requires completion evidence"
            )
            return result
        if completion is not None:
            try:
                validate_completion(
                    completion,
                    checked_identity,
                    log,
                    stdout,
                    process_status,
                )
            except SafetyError as error:
                result["classification"] = "invalid_input"
                result["errors"].append(str(error))
                return result
        result["classification"] = "clean"
        result["accepted"] = True
        return result

    if process_status != 1:
        result["errors"].append(
            "process_exit_status: leak report requires unsuppressed status 1, "
            f"got {process_status}"
        )
        return result
    if completion is None:
        result["errors"].append(
            "completion_required: leak acceptance needs independent workload completion"
        )
        return result
    if stdout is None:
        result["errors"].append(
            "completion_required: leak acceptance needs captured stdout"
        )
        return result
    try:
        validate_completion(
            completion,
            checked_identity,
            log,
            stdout,
            process_status,
        )
    except SafetyError as error:
        result["classification"] = "invalid_input"
        result["errors"].append(str(error))
        return result

    reviewed = _baseline_by_key(checked_baseline)
    # Bounds are checked independently for each exact stack identity.  There
    # is deliberately no subtraction of control totals or cross-stack bytes.
    grouped: dict[tuple[str, tuple[str, ...]], dict[str, int]] = {}
    for finding in parsed["findings"]:
        key = _finding_key(finding)
        totals = grouped.setdefault(key, {"bytes": 0, "objects": 0})
        totals["bytes"] += finding["bytes"]
        totals["objects"] += finding["objects"]
    for key, totals in grouped.items():
        baseline_finding = reviewed.get(key)
        if baseline_finding is None:
            result["errors"].append(
                "unknown_stack: no reviewed baseline for "
                f"{key[0]} stack {list(key[1])!r}"
            )
            continue
        if totals["objects"] > baseline_finding["max_objects"]:
            result["errors"].append(
                "count_increase: "
                f"{key[0]} stack has {totals['objects']} objects, bound is "
                f"{baseline_finding['max_objects']}"
            )
        if totals["bytes"] > baseline_finding["max_bytes"]:
            result["errors"].append(
                "bytes_increase: "
                f"{key[0]} stack has {totals['bytes']} bytes, bound is "
                f"{baseline_finding['max_bytes']}"
            )
    if result["errors"]:
        return result
    result["classification"] = "reviewed_baseline"
    result["accepted"] = True
    return result


def _evidence_field(evidence: dict[str, Any], key: str, label: str) -> Any:
    if key not in evidence:
        raise SafetyError(f"evidence_invalid: {label}.{key} is required")
    return evidence[key]


def _evidence_object(evidence: dict[str, Any], key: str, label: str) -> dict[str, Any]:
    value = _evidence_field(evidence, key, label)
    if not isinstance(value, dict):
        raise SafetyError(f"evidence_invalid: {label}.{key} must be an object")
    return value


def _validate_lifecycle_evidence(
    evidence: object, label: str, mode: str
) -> dict[str, Any]:
    if not isinstance(evidence, dict):
        raise SafetyError(f"evidence_invalid: {label} must be an object")
    expected = (
        ("schema", LIFECYCLE_SCHEMA),
        ("probe", LIFECYCLE_PROBE),
        ("mode", mode),
    )
    for key, value in expected:
        actual = _evidence_field(evidence, key, label)
        if type(actual) is not type(value) or actual != value:
            raise SafetyError(
                f"evidence_invalid: {label}.{key} must be {value!r}, got {actual!r}"
            )
    if _evidence_field(evidence, "passed", label) is not True:
        raise SafetyError(f"evidence_invalid: {label}.passed must be true")
    allocator = _evidence_object(evidence, "allocator", label)
    if allocator.get("requested") != "sanitizer":
        raise SafetyError(
            f"evidence_invalid: {label}.allocator.requested must be 'sanitizer'"
        )
    if allocator.get("asan_runtime_loaded") is not True:
        raise SafetyError(
            f"evidence_invalid: {label}.allocator.asan_runtime_loaded must be true"
        )
    config = _evidence_object(evidence, "config", label)
    if config.get("memory_observer") != "none":
        raise SafetyError(
            f"evidence_invalid: {label}.config.memory_observer must be 'none'"
        )
    numpy = _evidence_object(evidence, "numpy", label)
    if numpy.get("installed") is not True:
        raise SafetyError(f"evidence_invalid: {label}.numpy.installed must be true")
    _evidence_object(evidence, "interpreter", label)
    _evidence_object(evidence, "package", label)
    return evidence


def validate_control_evidence(
    probe_evidence: object, control_evidence: object
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Check that two lifecycle reports are a probe and its atune-free control."""

    probe = _validate_lifecycle_evidence(probe_evidence, "probe", "normal")
    control = _validate_lifecycle_evidence(
        control_evidence, "control", "atune-free-control"
    )
    if probe.get("acceptance_scope") != "ownership_only":
        raise SafetyError(
            "evidence_invalid: probe.acceptance_scope must be 'ownership_only'"
        )
    package = probe["package"]
    if package.get("installed") is not True:
        raise SafetyError("evidence_invalid: probe.package.installed must be true")
    _require_non_empty_string(
        package.get("origin"), "probe.package.origin", "evidence_invalid"
    )
    if control["package"].get("installed") is not False:
        raise SafetyError("evidence_invalid: control.package.installed must be false")
    atune_modules = _evidence_field(control, "atune_modules", "control")
    if not isinstance(atune_modules, list) or atune_modules:
        raise SafetyError(
            "evidence_invalid: control.atune_modules must be an empty list, "
            f"got {atune_modules!r}"
        )
    pinned = _evidence_field(control, "pinned_references", "control")
    if pinned != list(RUST_NUMPY_PINNED_REFERENCES):
        raise SafetyError(
            "evidence_invalid: control.pinned_references must be "
            f"{list(RUST_NUMPY_PINNED_REFERENCES)!r}, got {pinned!r}"
        )
    for key in ("interpreter", "numpy", "allocator", "config"):
        if _canonical_json(control[key]) != _canonical_json(probe[key]):
            raise SafetyError(
                f"evidence_invalid: control.{key} differs from probe.{key}"
            )
    return probe, control


def _control_result(
    identity: dict[str, Any], process_status: int, control_status: int
) -> dict[str, Any]:
    result = _empty_result(identity, process_status)
    result["control_status"] = control_status
    result["control_summary"] = None
    result["reproduced_stacks"] = 0
    return result


def _grouped_findings(
    findings: list[dict[str, Any]],
) -> dict[tuple[str, tuple[str, ...]], dict[str, int]]:
    grouped: dict[tuple[str, tuple[str, ...]], dict[str, int]] = {}
    for finding in findings:
        totals = grouped.setdefault(_finding_key(finding), {"bytes": 0, "objects": 0})
        totals["bytes"] += finding["bytes"]
        totals["objects"] += finding["objects"]
    return grouped


def classify_against_control(
    log: str,
    process_status: int,
    probe_evidence: object,
    control_log: str,
    control_status: int,
    control_evidence: object,
) -> dict[str, Any]:
    """Classify one probe log against its same-job atune-free control.

    A clean status-zero probe is accepted.  A leak report must keep status
    one, and each of its exact stacks must appear in the control's report
    with no more bytes or objects.
    """

    for name, status in (
        ("process_status", process_status),
        ("control_status", control_status),
    ):
        if not isinstance(status, int) or isinstance(status, bool):
            result = _control_result({}, -1, -1)
            result["classification"] = "invalid_input"
            result["errors"] = [f"{name}_invalid: {name} must be an integer"]
            return result
    try:
        probe, _ = validate_control_evidence(probe_evidence, control_evidence)
    except SafetyError as error:
        result = _control_result({}, process_status, control_status)
        result["classification"] = "invalid_input"
        result["errors"] = [str(error)]
        return result

    identity = {key: probe[key] for key in ("interpreter", "numpy", "package")}
    result = _control_result(identity, process_status, control_status)
    try:
        parsed = parse_report(log)
    except SafetyError as error:
        result["classification"] = "invalid_input"
        result["errors"].append(str(error))
        return result
    try:
        control = parse_report(control_log)
    except SafetyError as error:
        result["classification"] = "invalid_input"
        result["errors"].append(f"control: {error}")
        return result
    result["findings"] = parsed["findings"]
    result["summary"] = parsed["summary"]
    result["control_summary"] = control["summary"]

    expected_control_status = 0 if control["kind"] == "clean" else 1
    if control_status != expected_control_status:
        result["errors"].append(
            f"control_exit_status: a {control['kind']} control report requires "
            f"status {expected_control_status}, got {control_status}"
        )
    if parsed["kind"] == "clean":
        if process_status != 0:
            result["errors"].append(
                "process_exit_status: clean process exited with status "
                f"{process_status}"
            )
        if result["errors"]:
            return result
        result["classification"] = "clean"
        result["accepted"] = True
        return result
    if process_status != 1:
        result["errors"].append(
            "process_exit_status: leak report requires unsuppressed status 1, "
            f"got {process_status}"
        )
        return result

    atune_directory = str(Path(probe["package"]["origin"]).parent) + "/"
    for finding in parsed["findings"]:
        signature = finding["signature"]
        if any(_contains_unresolved_placeholder(frame) for frame in signature):
            result["errors"].append(
                f"unresolved_frame: {finding['kind']} stack {list(signature)!r} "
                "cannot be attributed"
            )
        if any(atune_directory in frame for frame in signature):
            result["errors"].append(
                f"atune_frame: {finding['kind']} stack {list(signature)!r} is in "
                "atune's package"
            )
    # Like the baseline mode, each exact stack is bounded on its own; the
    # control's records bound the probe's, and no totals are subtracted.
    reproduced = _grouped_findings(control["findings"])
    grouped = _grouped_findings(parsed["findings"])
    for key, totals in grouped.items():
        bound = reproduced.get(key)
        if bound is None:
            result["errors"].append(
                "unreproduced_stack: the atune-free control has no "
                f"{key[0]} stack {list(key[1])!r}"
            )
            continue
        if totals["objects"] > bound["objects"]:
            result["errors"].append(
                f"count_increase: {key[0]} stack has {totals['objects']} objects, "
                f"the atune-free control has {bound['objects']}"
            )
        if totals["bytes"] > bound["bytes"]:
            result["errors"].append(
                f"bytes_increase: {key[0]} stack has {totals['bytes']} bytes, "
                f"the atune-free control has {bound['bytes']}"
            )
    if result["errors"]:
        return result
    result["classification"] = "control_reproduced"
    result["accepted"] = True
    result["reproduced_stacks"] = len(grouped)
    return result


def _read_bytes(path: str, stream: BinaryIO) -> bytes:
    if path == "-":
        return stream.read()
    try:
        return Path(path).read_bytes()
    except (OSError, UnicodeError) as error:
        raise SafetyError(f"input_invalid: {path}: {error}") from error


def _decode_log(raw: bytes, path: str) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise SafetyError(f"log_invalid: {path}: {error}") from error


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise SafetyError(f"arguments_invalid: {message}")


def _parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(description=__doc__)
    parser.add_argument("--log")
    parser.add_argument("--exit-status", dest="exit_status")
    parser.add_argument("--identity")
    parser.add_argument("--baseline")
    parser.add_argument("--completion")
    parser.add_argument("--stdout")
    parser.add_argument("--probe-evidence", dest="probe_evidence")
    parser.add_argument("--control-log", dest="control_log")
    parser.add_argument("--control-exit-status", dest="control_exit_status")
    parser.add_argument("--control-evidence", dest="control_evidence")
    return parser


def _cli_error(message: str) -> int:
    print(
        json.dumps(
            {
                "schema": REPORT_SCHEMA,
                "classification": "invalid_input",
                "accepted": False,
                "findings": [],
                "errors": [message],
            },
            sort_keys=True,
        )
    )
    return 1


def _control_main(args: argparse.Namespace) -> int:
    missing = [
        name
        for name, value in (
            ("--log", args.log),
            ("--exit-status", args.exit_status),
            ("--probe-evidence", args.probe_evidence),
            ("--control-exit-status", args.control_exit_status),
            ("--control-evidence", args.control_evidence),
        )
        if value is None
    ]
    if missing:
        return _cli_error("arguments_missing: " + ", ".join(missing))
    if any(
        value is not None
        for value in (args.identity, args.baseline, args.completion, args.stdout)
    ):
        return _cli_error(
            "arguments_invalid: --control-log cannot be combined with "
            "--identity, --baseline, --completion or --stdout"
        )
    paths = (args.log, args.probe_evidence, args.control_log, args.control_evidence)
    if "-" in paths:
        return _cli_error("arguments_invalid: control mode reads files, not stdin")
    statuses: list[int] = []
    for name, value in (
        ("process_status", args.exit_status),
        ("control_status", args.control_exit_status),
    ):
        try:
            statuses.append(int(value))
        except (TypeError, ValueError):
            return _cli_error(f"{name}_invalid: expected an integer")
    try:
        log = _decode_log(_read_bytes(args.log, sys.stdin.buffer), args.log)
        control_log = _decode_log(
            _read_bytes(args.control_log, sys.stdin.buffer), args.control_log
        )
        probe_evidence = load_json(Path(args.probe_evidence))
        control_evidence = load_json(Path(args.control_evidence))
    except SafetyError as error:
        return _cli_error(str(error))
    result = classify_against_control(
        log,
        process_status=statuses[0],
        probe_evidence=probe_evidence,
        control_log=control_log,
        control_status=statuses[1],
        control_evidence=control_evidence,
    )
    print(json.dumps(result, sort_keys=True))
    return 0 if result["accepted"] else 1


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SafetyError as error:
        return _cli_error(str(error))
    if args.control_log is not None:
        return _control_main(args)
    if any(
        value is not None
        for value in (
            args.probe_evidence,
            args.control_exit_status,
            args.control_evidence,
        )
    ):
        return _cli_error(
            "arguments_invalid: --probe-evidence, --control-exit-status and "
            "--control-evidence need --control-log"
        )
    missing = [
        name
        for name, value in (
            ("--log", args.log),
            ("--exit-status", args.exit_status),
            ("--identity", args.identity),
            ("--baseline", args.baseline),
        )
        if value is None
    ]
    if missing:
        return _cli_error("arguments_missing: " + ", ".join(missing))
    if args.completion is None and args.stdout is not None:
        return _cli_error("arguments_invalid: --stdout requires --completion")
    if args.completion is not None and args.stdout is None:
        return _cli_error("arguments_missing: --stdout")
    if args.stdout == "-":
        return _cli_error(
            "arguments_invalid: --stdout cannot be '-' when --log uses stdin"
        )
    try:
        process_status = int(args.exit_status)
    except (TypeError, ValueError):
        return _cli_error("process_status_invalid: expected an integer")
    try:
        identity = load_json(Path(args.identity))
        baseline = load_json(Path(args.baseline))
        raw_log = _read_bytes(args.log, sys.stdin.buffer)
        log = _decode_log(raw_log, args.log)
        completion = (
            load_json(Path(args.completion)) if args.completion is not None else None
        )
        stdout = (
            _read_bytes(args.stdout, sys.stdin.buffer)
            if args.stdout is not None
            else None
        )
    except SafetyError as error:
        return _cli_error(str(error))
    result = classify_report(
        log,
        process_status=process_status,
        identity=identity,
        baseline=baseline,
        completion=completion,
        stdout=stdout,
    )
    print(json.dumps(result, sort_keys=True))
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
