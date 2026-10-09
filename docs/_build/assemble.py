"""Copies the three non-markdown parts of the published site into the build.

`mkdocs build` renders the guide. Three published paths are not markdown and are
produced by other tools:

    /api/rust/   `cargo doc --workspace --all-features --no-deps`   (CI
                 builds it on nightly with `--html-no-source`)
    /demo/       `trunk build index.html --release`, in atune_showcase/ (the
                 live demo), then in atune_gui/ into its gallery/ child
    /bench/      `crates/atune_bench/bench/benchmark.html`

They are copied by an `on_post_build` hook rather than by a `cp` in the deploy
job, for one reason that only turned up on contact: **`mike deploy`
runs its own `mkdocs build` and publishes that output.** The first sketch of the
deploy built the site, copied the three artefacts into `site/`, and then handed
the deploy to `mike` in a second job — which would have published a site whose `/api/rust/`,
`/demo/` and `/bench/` were the three paths the guide links to and the only three
it does not carry. A hook runs *inside* the build `mike` drives, so
`mkdocs build`, `mkdocs serve` and `mike deploy` all assemble the same site.

**What is required, and when.** A contributor previewing a page has no 41 MB
rustdoc tree and no wasm bundle, and demanding them would make `mkdocs serve`
cost a full workspace documentation build. So each artefact is optional by
default and its absence is stated, not hidden. `ATUNE_DOCS_REQUIRE_ARTEFACTS=1`
inverts that: every artefact must be present and non-empty or the build fails.
CI sets it, which is what stops a broken `cargo doc` step from deploying a site
with a hole in it — the same fail-closed-in-CI, usable-locally split the
generators use for `--mode check` against `--mode write`.

**Why the paths come from the environment.** `target/doc` is wrong whenever
`CARGO_TARGET_DIR` is set, and a hook that shells out to
`cargo metadata` on every `mkdocs serve` reload pays for a fact the caller
already knows. So the workflow resolves the tree and names it here.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

from mkdocs.exceptions import PluginError
from mkdocs.plugins import get_plugin_logger

log = get_plugin_logger(__name__)

#: The repository root: `docs/_build/assemble.py` -> `docs/_build` -> `docs` -> `.`
#: The bench default below is anchored to it rather than left relative, for the
#: same reason `mkdocs.yml`'s snippet `base_path` is `!relative $config_dir`: a
#: relative default resolves against the *caller's* working directory, so
#: `mkdocs build -f /path/to/atune/mkdocs.yml` from anywhere else silently
#: dropped `/bench/` — or, under `ATUNE_DOCS_REQUIRE_ARTEFACTS=1`, failed naming
#: an environment variable the caller never set.
REPO_ROOT = Path(__file__).resolve().parents[2]

#: `mkdocs build` treats a hook's `logging.warning` as a failure under
#: `--strict`, so every notice below is `info`. The *fail-closed* path is an
#: explicit `PluginError`, not a warning that happens to be promoted.
REQUIRE_ENV = "ATUNE_DOCS_REQUIRE_ARTEFACTS"

#: One entry per published artefact: the environment variable naming its source,
#: the destination inside the built site, and whether the source is a directory.
#: The bench page's source is a committed file at a fixed path, so it carries a
#: default; the other two are build outputs whose location only the caller knows.
ARTEFACTS = (
    ("ATUNE_DOCS_RUSTDOC", None, "api/rust", True),
    ("ATUNE_DOCS_DEMO", None, "demo", True),
    (
        "ATUNE_DOCS_BENCH",
        REPO_ROOT / "crates" / "atune_bench" / "bench" / "benchmark.html",
        "bench/index.html",
        False,
    ),
)

#: Excluded from the rustdoc copy. `docs/api/rust.md` renders to
#: `site/api/rust/index.html` and is the landing page on purpose: it explains the
#: `docs.rs`-versus-self-hosted split and names every crate, which
#: rustdoc's own crate list does not. A `cargo doc --workspace` over ten crates
#: writes no root `index.html` at all (measured), so this excludes
#: nothing today — but a single-crate build writes a redirect there, and the
#: guide's page must win rather than lose to whichever command ran.
RUSTDOC_EXCLUDED_ROOT = "index.html"


def on_post_build(config, **_kwargs) -> None:
    """Copies each present artefact into the built site."""
    site = Path(config["site_dir"])
    required = os.environ.get(REQUIRE_ENV) == "1"
    missing: list[str] = []

    for variable, default, destination, is_directory in ARTEFACTS:
        raw = os.environ.get(variable)
        if raw:
            source, origin = Path(raw), f"${variable}={raw}"
        elif default is not None:
            source, origin = default, f"the default {default}"
        else:
            missing.append(f"{destination} (${variable} is unset)")
            continue
        unusable = _unusable(source, is_directory)
        if unusable is not None:
            missing.append(f"{destination} ({origin} {unusable})")
            continue
        if is_directory:
            files = _copy_tree(source, site / destination)
        else:
            files = _copy_file(source, site / destination)
        log.info("assembled %s from %s (%d file(s))", destination, source, files)
        if destination == "api/rust":
            dropped = _drop_dead_source_links(site / destination)
            if dropped:
                log.info("dropped %d rustdoc Source link(s) to absent pages", dropped)

    if not missing:
        return
    listed = "; ".join(missing)
    if required:
        msg = (
            f"{REQUIRE_ENV}=1, so every published artefact must be present, and "
            f"{len(missing)} is not: {listed}. These are the paths the guide links to "
            "and cannot build itself — /api/rust/ from `cargo doc --workspace "
            "--all-features --no-deps`, /demo/ from `trunk build index.html --release` "
            "run in `crates/atune_showcase/` and, into its `gallery/` child, in "
            "`crates/atune_gui/`, /bench/ from the committed benchmark page. "
            "A deploy that skips one publishes a site with a hole where a reader "
            "expects a reference."
        )
        raise PluginError(msg)
    log.info(
        "not assembled, so this build is the guide only: %s. Set %s=1 to make that "
        "a failure instead (CI does).",
        listed,
        REQUIRE_ENV,
    )


def _unusable(source: Path, is_directory: bool) -> str | None:
    """Why this source cannot be published, or `None` if it can.

    `exists()` is not enough, and the gap between the two is the failure this
    hook exists to prevent. A `cargo doc` step that half-ran, a `trunk build`
    that emitted no bundle, a `benchmark.html` truncated to zero bytes: each
    leaves a path that exists, so a presence check accepts it and the deploy
    publishes an empty `/api/rust/`, an empty `/demo/` or a blank `/bench/`. A
    hole with a directory listing over it is worse than the absence this hook
    already reports, because the absence is reported and the hole is not.

    The module docstring has promised "present and non-empty"; once
    only the first half was implemented, and `ATUNE_DOCS_REQUIRE_ARTEFACTS=1`
    accepted all three empty artefacts with a green build.

    The type checks are here for the same reason: a variable pointing at a file
    where a tree belongs used to reach `iterdir()` and abort the build with a
    raw `NotADirectoryError`, which says nothing about which artefact or which
    variable.
    """
    if not source.exists():
        # Kept as its own message rather than folded into the type checks below: a
        # typo in a CI variable is the common case, and "does not exist" says so
        # where "is not a directory" reads as a type mistake.
        return "does not exist"
    if is_directory:
        if not source.is_dir():
            return "is not a directory"
        if not any(entry.is_file() for entry in source.rglob("*")):
            return "is an empty directory"
        return None
    if not source.is_file():
        return "is not a file"
    if source.stat().st_size == 0:
        return "is an empty file"
    return None


def _copy_tree(source: Path, destination: Path) -> int:
    """Copies a directory into the site, over anything already at those paths.

    One file is spared: a top-level `index.html`, and only when the destination
    is named `rust` (see `RUSTDOC_EXCLUDED_ROOT`). Everything else that a page
    already rendered to one of these paths is overwritten — `demo/index.html`
    is exactly that case, and `test_assemble.py` asserts the overwrite.

    It only ever adds. A destination entry whose source has gone survives, so
    `mkdocs build --dirty` and `mkdocs serve --dirtyreload` can accumulate a
    page from a rustdoc tree that no longer contains it. Deliberately not fixed
    by clearing the destination first: the destination is shared with the
    guide's own rendered pages, and clearing it would delete the very
    `api/rust/index.html` the exclusion above exists to protect. A plain
    `mkdocs build` empties `site_dir` before the build, and `mike deploy` runs
    one, so nothing published is affected.
    """
    destination.mkdir(parents=True, exist_ok=True)
    copied = 0
    for entry in sorted(source.iterdir()):
        if entry.is_dir():
            shutil.copytree(entry, destination / entry.name, dirs_exist_ok=True)
            copied += sum(1 for path in entry.rglob("*") if path.is_file())
        elif entry.name == RUSTDOC_EXCLUDED_ROOT and destination.name == "rust":
            # Logged rather than skipped in silence: the constant's comment says
            # "this excludes nothing today", and a silent skip is how a claim
            # like that stops being true without anyone noticing.
            log.info(
                "kept the guide's %s/%s instead of rustdoc's", destination, entry.name
            )
            continue
        else:
            shutil.copy2(entry, destination / entry.name)
            copied += 1
    return copied


def _drop_dead_source_links(tree: Path) -> int:
    """Removes rustdoc "Source" anchors whose local target page does not exist.

    The published reference is built with nightly `--html-no-source`, so it
    carries no `src/` pages; rustdoc still emits a "Source" anchor on items it
    inlines from another workspace crate, and each would be a dead link. Only
    anchors whose resolved target is absent are removed, so a local build with
    source pages keeps every link, and an external `https:` anchor is never
    touched.
    """
    dropped = 0
    for page in sorted(tree.rglob("*.html")):
        text = page.read_text(encoding="utf-8")
        if ">Source</a>" not in text:
            continue

        def keep_live(match: re.Match[str]) -> str:
            nonlocal dropped
            target = match.group(1).split("#", 1)[0]
            if (page.parent / target).is_file():
                return match.group(0)
            dropped += 1
            return ""

        new = _SOURCE_ANCHOR.sub(keep_live, text)
        if new != text:
            page.write_text(new, encoding="utf-8")
    return dropped


#: Rustdoc's per-item "Source" anchor with a relative target.
_SOURCE_ANCHOR = re.compile(r'<a class="src[^"]*" href="((?!https?:)[^"]*)">Source</a>')


def _copy_file(source: Path, destination: Path) -> int:
    """Copies one file into the site, creating its directory."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return 1
