"""Copies the three non-markdown parts of the published site into the build.

`mkdocs build` renders the guide. Three published paths are not markdown and are
produced by other tools:

    /api/rust/   `cargo doc --workspace --all-features --no-deps`   (CI
                 builds it on nightly with `--html-no-source`)
    /demo/       `trunk build index.html --release`, in atune_showcase/ (the
                 live demo), then in atune_gui/ into its gallery/ child
    /bench/      `crates/atune_bench/bench/benchmark.html`

They are copied by an `on_post_build` hook because `mike deploy` runs its own
`mkdocs build` and publishes that output. A separate copy step would miss
`/api/rust/`, `/demo/`, and `/bench/`. The hook runs inside MkDocs, so `mkdocs
build`, `mkdocs serve`, and `mike deploy` assemble the same site.

Each artefact is optional for local previews, which usually lack the 41 MB
rustdoc tree and wasm bundle. Missing artefacts are reported. Set
`ATUNE_DOCS_REQUIRE_ARTEFACTS=1` to require every artefact to be present and
non-empty; CI sets this so an incomplete build cannot be deployed.

The paths come from the environment because `target/doc` is wrong when
`CARGO_TARGET_DIR` is set. The workflow resolves the tree once instead of
running `cargo metadata` on every `mkdocs serve` reload.
"""

from __future__ import annotations

import os
import re
import shutil
from html.parser import HTMLParser
from pathlib import Path

from mkdocs.exceptions import PluginError
from mkdocs.plugins import get_plugin_logger

log = get_plugin_logger(__name__)


class _VisibleText(HTMLParser):
    """Collect page text while ignoring code and document machinery."""

    _ignored_tags = {"code", "pre", "script", "style", "textarea"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ignored_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._ignored_tags:
            self.ignored_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in self._ignored_tags:
            self.ignored_depth = max(0, self.ignored_depth - 1)

    def handle_data(self, data: str) -> None:
        if not self.ignored_depth:
            self.parts.append(data)


_UNEXPANDED_SNIPPET = re.compile(r"--8\s*<\s*--|<!--\s*8\s*<\s*--")


def check_manual_pages(site: Path) -> None:
    """Fail when rendered pages show an unexpanded include directive."""
    if not site.is_dir():
        raise PluginError(f"Rendered site directory does not exist: {site}")

    for page in sorted(site.rglob("*.html")):
        parser = _VisibleText()
        parser.feed(page.read_text(encoding="utf-8"))
        visible = "".join(parser.parts)
        match = _UNEXPANDED_SNIPPET.search(visible)
        if match:
            raise PluginError(
                f"Rendered page {page.relative_to(site)} contains an unexpanded "
                f"snippet directive in visible text: {match.group(0)!r}"
            )

#: The repository root: `docs/_build/assemble.py` -> `docs/_build` -> `docs` -> `.`
#: The bench default below is anchored to it rather than left relative, for the
#: same reason `mkdocs.yml`'s snippet `base_path` is `!relative $config_dir`: a
#: relative default resolves against the *caller's* working directory, so
#: `mkdocs build -f /path/to/atune/mkdocs.yml` from anywhere else silently
#: dropped `/bench/` — or, under `ATUNE_DOCS_REQUIRE_ARTEFACTS=1`, failed naming
#: an environment variable the caller never set.
REPO_ROOT = Path(__file__).resolve().parents[2]

#: Under `--strict`, warnings fail the build. Missing optional artefacts use
#: `info`; required artefacts raise `PluginError`.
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
    check_manual_pages(site)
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
            f"{REQUIRE_ENV}=1 requires every published artefact; "
            f"{len(missing)} missing or unusable: {listed}. The guide links to "
            "these outputs, which MkDocs does not build: /api/rust/ from `cargo doc --workspace "
            "--all-features --no-deps`, /demo/ from `trunk build index.html --release` "
            "run in `crates/atune_showcase/` and, into its `gallery/` child, in "
            "`crates/atune_gui/`, /bench/ from the committed benchmark page. "
            "A deploy missing one of these paths leaves a broken reference."
        )
        raise PluginError(msg)
    log.info(
        "Guide not assembled with these artefacts: %s. Set %s=1 to fail instead (CI does).",
        listed,
        REQUIRE_ENV,
    )


def _unusable(source: Path, is_directory: bool) -> str | None:
    """Return why a source is missing, empty, or the wrong file type."""
    if not source.exists():
        # Keep missing paths distinct from paths with the wrong type.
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
