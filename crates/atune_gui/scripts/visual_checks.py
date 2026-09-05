"""Pure checks shared by the visual evidence harness and its unit tests."""

from __future__ import annotations

import html
import re
from pathlib import Path

MIN_COLOR_COUNT = 16
ERROR_WORDS = re.compile(r"\b(?:error|panic|failed|exception|fatal)\b", re.IGNORECASE)
NON_FATAL_LINES: tuple[str, ...] = ()
SCAN_SUFFIXES = frozenset({".log", ".stdout", ".stderr"})


def contentful_color_count(color_count: int) -> bool:
    """Return whether an image has enough distinct colors to be rendered UI."""

    return color_count >= MIN_COLOR_COUNT


def scan_text(path: Path, root: Path) -> dict[str, object]:
    """Scan one harness log and retain every matching line for provenance."""

    relative = path.relative_to(root).as_posix()
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as error:
        entry = {"line": 0, "text": f"cannot read {relative}: {error}"}
        return {"path": relative, "matches": [entry], "errors": [entry]}

    matches: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []
    for number, line in enumerate(lines, start=1):
        if not ERROR_WORDS.search(line):
            continue
        entry = {"line": number, "text": line}
        matches.append(entry)
        if not any(marker in line for marker in NON_FATAL_LINES):
            errors.append(entry)
    return {"path": relative, "matches": matches, "errors": errors}


def _console_errors(path: Path, root: Path) -> dict[str, object] | None:
    relative = path.relative_to(root).as_posix()
    try:
        document = path.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        return {"path": relative, "count": None, "text": f"cannot read DOM: {error}"}

    element = re.search(
        r"<[^>]*\bid=[\"']atune-console-errors[\"'][^>]*>",
        document,
        re.IGNORECASE,
    )
    if element is None:
        return {"path": relative, "count": None, "text": "missing console error marker"}
    count_match = re.search(r"\bdata-count=[\"'](\d+)[\"']", element.group(0))
    if count_match is None:
        return {"path": relative, "count": None, "text": "missing console error count"}
    count = int(count_match.group(1))
    if count == 0:
        return None
    content = re.search(
        r"<[^>]*\bid=[\"']atune-console-errors[\"'][^>]*>(.*?)</",
        document,
        re.IGNORECASE | re.DOTALL,
    )
    text = html.unescape(content.group(1)).strip() if content else ""
    return {"path": relative, "count": count, "text": text}


def scan_evidence(root: Path) -> dict[str, object]:
    """Scan all produced logs and DOM error counters under one attempt."""

    paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix in SCAN_SUFFIXES
    )
    log_scans = [scan_text(path, root) for path in paths]
    render_errors = [
        {"path": scan["path"], **entry}
        for scan in log_scans
        for entry in scan["errors"]
    ]
    stderr_errors = [
        error
        for scan in log_scans
        if str(scan["path"]).endswith((".stderr", ".log"))
        for error in scan["errors"]
    ]
    console_errors = [
        error
        for path in sorted(root.rglob("*.dom.html"))
        if (error := _console_errors(path, root)) is not None
    ]
    return {
        "log_scans": log_scans,
        "render_errors": render_errors,
        "stderr_clean": not stderr_errors,
        "console_errors": console_errors,
    }


if __name__ == "__main__":
    raise SystemExit("visual_checks.py is a library; run test_visual_checks.py")
