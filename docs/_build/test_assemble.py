"""Tests for `docs/_build/assemble.py`, the deploy's assembly hook.

Run with `pytest docs/_build` — the same invocation that runs the resolver's
tests, and the same one `docs.yml` runs.

What these pin, and why each one is here rather than being obvious: the hook is
the only thing standing between a green `mike deploy` and a published site with
no Rust reference, and it is code nobody looks at once it works. So the
fail-closed path, the *optional* path, and the one exclusion (`docs/api/rust.md`'s
rendered page must survive the copy) each get a test. `mkdocs`' own machinery is
not mocked: the hook takes a plain config mapping and a real directory tree, which
is all it reads.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "atune_assemble", Path(__file__).with_name("assemble.py")
)
assert _SPEC and _SPEC.loader
assemble = importlib.util.module_from_spec(_SPEC)
sys.modules["atune_assemble"] = assemble
_SPEC.loader.exec_module(assemble)

from mkdocs.exceptions import PluginError  # noqa: E402  (after the loader above)


@pytest.fixture
def artefacts(tmp_path: Path) -> dict[str, Path]:
    """A rustdoc tree, a wasm bundle and a benchmark page, in miniature."""
    doc = tmp_path / "doc"
    (doc / "atune").mkdir(parents=True)
    (doc / "atune" / "index.html").write_text("the facade's crate page")
    (doc / "atune" / "trait.Storage.html").write_text("a trait page")
    (doc / "static.files").mkdir()
    (doc / "static.files" / "main.js").write_text("assets")
    # Rustdoc writes this only for a single-crate build; the hook must not let it
    # overwrite the guide's own landing page.
    (doc / "index.html").write_text("rustdoc's crate list")

    demo = tmp_path / "demo"
    demo.mkdir()
    (demo / "index.html").write_text("the wasm demo")
    (demo / "app_bg.wasm").write_bytes(b"\0asm")

    bench = tmp_path / "benchmark.html"
    bench.write_text("the benchmark page")

    return {"doc": doc, "demo": demo, "bench": bench, "site": tmp_path / "site"}


def _config(site: Path) -> dict[str, str]:
    site.mkdir(parents=True, exist_ok=True)
    return {"site_dir": str(site)}


def _set(monkeypatch, artefacts: dict[str, Path], **overrides) -> None:
    values = {
        "ATUNE_DOCS_RUSTDOC": str(artefacts["doc"]),
        "ATUNE_DOCS_DEMO": str(artefacts["demo"]),
        "ATUNE_DOCS_BENCH": str(artefacts["bench"]),
    }
    values.update(overrides)
    for name, value in values.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


def test_all_three_artefacts_land_where_the_guide_links_to_them(monkeypatch, artefacts):
    site = artefacts["site"]
    _set(monkeypatch, artefacts)
    assemble.on_post_build(_config(site))

    assert (site / "api" / "rust" / "atune" / "trait.Storage.html").is_file()
    assert (site / "api" / "rust" / "static.files" / "main.js").is_file()
    assert (site / "demo" / "index.html").read_text() == "the wasm demo"
    assert (site / "bench" / "index.html").read_text() == "the benchmark page"


@pytest.mark.parametrize(
    "directive",
    [
        '--8<-- "examples/rust/demo.rs"',
        '&lt;!--8&lt;-- "examples/rust/demo.rs"',
        '&#45;&#45;8&lt;&#45;&#45; "examples/rust/demo.rs"',
    ],
)
def test_visible_unexpanded_snippets_fail_the_build(artefacts, directive):
    page = artefacts["site"] / "tutorial" / "first-study" / "index.html"
    page.parent.mkdir(parents=True)
    page.write_text(f"<p>{directive}</p>", encoding="utf-8")

    with pytest.raises(PluginError, match="unexpanded snippet directive"):
        assemble.check_manual_pages(artefacts["site"])


def test_snippet_notation_in_rendered_code_is_allowed(artefacts):
    page = artefacts["site"] / "reference" / "snippets" / "index.html"
    page.parent.mkdir(parents=True)
    page.write_text(
        '<pre><code>--8&lt;-- "examples/rust/demo.rs"</code></pre>',
        encoding="utf-8",
    )

    assemble.check_manual_pages(artefacts["site"])


def test_visible_snippet_after_nested_code_is_reported_with_page_route(artefacts):
    page = artefacts["site"] / "tutorial" / "first-study" / "index.html"
    page.parent.mkdir(parents=True)
    page.write_text(
        '<pre><code>--8&lt;-- "examples/ignored.rs"</code></pre>'
        '<p>--8&lt;-- "examples/missing.rs"</p>',
        encoding="utf-8",
    )

    with pytest.raises(PluginError) as error:
        assemble.check_manual_pages(artefacts["site"])

    message = str(error.value)
    assert "tutorial/first-study/index.html" in message
    assert "--8<--" in message


def test_the_guides_own_api_rust_page_survives_the_rustdoc_copy(monkeypatch, artefacts):
    """`docs/api/rust.md` renders to `site/api/rust/index.html` and must win.

    It explains which of the two Rust references to read and names every
    crate; rustdoc's root `index.html` is a bare crate list. mkdocs writes the
    page first, so the hook copying over it would silently replace the landing
    page with something strictly less useful.
    """
    site = artefacts["site"]
    landing = site / "api" / "rust"
    landing.mkdir(parents=True)
    (landing / "index.html").write_text("the guide's Rust API page")

    _set(monkeypatch, artefacts)
    assemble.on_post_build(_config(site))

    assert (landing / "index.html").read_text() == "the guide's Rust API page"
    # A crate's own index.html is a different file and must be copied.
    assert (landing / "atune" / "index.html").read_text() == "the facade's crate page"


def test_a_missing_artefact_is_skipped_when_it_is_not_required(monkeypatch, artefacts):
    """`mkdocs serve` must not demand a 41 MB rustdoc tree to preview a page."""
    site = artefacts["site"]
    _set(monkeypatch, artefacts, ATUNE_DOCS_RUSTDOC=None, ATUNE_DOCS_DEMO=None)
    monkeypatch.delenv(assemble.REQUIRE_ENV, raising=False)

    assemble.on_post_build(_config(site))

    assert not (site / "api").exists()
    assert not (site / "demo").exists()
    # `_set` leaves ATUNE_DOCS_BENCH pointing at the fixture, so this asserts that
    # a partial build is partial rather than all-or-nothing. The *default* path is
    # a separate case and has its own test below — this one does not reach it.
    assert (site / "bench" / "index.html").is_file()


def test_the_optional_path_never_logs_at_warning(monkeypatch, artefacts, caplog):
    """`--strict` turns a hook's warning into a failed build.

    So the "not assembled" notice has to be INFO, and that is not a style
    preference: at WARNING, every `mkdocs build --strict` without a 41 MB rustdoc
    tree fails — which is every contributor's, and the exact case the test above
    exists to protect. The invariant is stated at the top of `assemble.py` and was
    once pinned by nothing; flipping the one call to `log.warning` left the whole
    suite green.
    """
    site = artefacts["site"]
    _set(monkeypatch, artefacts, ATUNE_DOCS_RUSTDOC=None, ATUNE_DOCS_DEMO=None)
    monkeypatch.delenv(assemble.REQUIRE_ENV, raising=False)

    with caplog.at_level(logging.INFO):
        assemble.on_post_build(_config(site))

    assert [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ] == []
    assert any("not assembled" in record.getMessage() for record in caplog.records)


def test_an_empty_artefact_fails_the_build_when_it_is_required(monkeypatch, artefacts):
    """Present is not the same as usable, and the difference publishes a hole.

    A `cargo doc` step that half-ran leaves a directory; a `trunk build` that
    emitted nothing leaves a directory; a truncated `benchmark.html` is still a
    file. Each passed the presence check, so the deploy published an empty
    `/api/rust/`, an empty `/demo/` and a 0-byte `/bench/index.html` with the
    build green — while `assemble.py`'s own docstring promised "present and
    non-empty".
    """
    site = artefacts["site"]
    (artefacts["doc"] / "atune" / "index.html").unlink()
    (artefacts["doc"] / "atune" / "trait.Storage.html").unlink()
    (artefacts["doc"] / "index.html").unlink()
    (artefacts["doc"] / "static.files" / "main.js").unlink()
    artefacts["bench"].write_text("")
    _set(monkeypatch, artefacts)
    monkeypatch.setenv(assemble.REQUIRE_ENV, "1")

    with pytest.raises(PluginError) as raised:
        assemble.on_post_build(_config(site))

    message = str(raised.value)
    assert "api/rust" in message
    assert "is an empty directory" in message
    assert "bench/index.html" in message
    assert "is an empty file" in message


def test_an_artefact_of_the_wrong_kind_is_reported_rather_than_thrown(
    monkeypatch, artefacts
):
    """A tree variable pointing at a file used to abort with a raw OS error.

    `NotADirectoryError: [Errno 20]` names neither the artefact nor the variable,
    so the one thing a reader needs — which of the three is wrong — was the one
    thing the message did not carry.
    """
    site = artefacts["site"]
    plain = artefacts["site"].parent / "not-a-tree"
    plain.write_text("a file where the rustdoc tree belongs")
    _set(monkeypatch, artefacts, ATUNE_DOCS_RUSTDOC=str(plain))
    monkeypatch.setenv(assemble.REQUIRE_ENV, "1")

    with pytest.raises(PluginError) as raised:
        assemble.on_post_build(_config(site))

    assert "is not a directory" in str(raised.value)


def test_only_the_literal_1_makes_the_artefacts_required(monkeypatch, artefacts):
    """`ATUNE_DOCS_REQUIRE_ARTEFACTS=0` must mean off, not "set, therefore on".

    Once untested, and a plausible way to break it —
    `is not None` instead of `== "1"` — left the suite green while turning the
    obvious way to disable the flag into the way to enable it.
    """
    site = artefacts["site"]
    _set(monkeypatch, artefacts, ATUNE_DOCS_RUSTDOC=None)
    monkeypatch.setenv(assemble.REQUIRE_ENV, "0")

    assemble.on_post_build(_config(site))

    assert not (site / "api").exists()


def test_the_bench_default_resolves_from_the_repository_not_the_caller(
    monkeypatch, artefacts, tmp_path
):
    """The one artefact with a default, and the default is the committed page.

    It was a bare relative path, so it resolved against whatever directory the
    caller happened to be in: `mkdocs build -f /path/to/atune/mkdocs.yml` from
    anywhere else silently dropped `/bench/` — or, under
    `ATUNE_DOCS_REQUIRE_ARTEFACTS=1`, failed naming an environment variable the
    caller never set. `mkdocs.yml` solves the same problem for snippets with
    `base_path: [!relative $config_dir]`.
    """
    site = artefacts["site"]
    _set(monkeypatch, artefacts, ATUNE_DOCS_BENCH=None)
    monkeypatch.delenv(assemble.REQUIRE_ENV, raising=False)
    monkeypatch.chdir(tmp_path)

    assemble.on_post_build(_config(site))

    published = site / "bench" / "index.html"
    assert published.is_file()
    assert (
        published.stat().st_size
        == (assemble.REPO_ROOT / "crates" / "atune_bench" / "bench" / "benchmark.html")
        .stat()
        .st_size
    )


def test_a_missing_artefact_fails_the_build_when_it_is_required(monkeypatch, artefacts):
    """The deploy's half. A site published with no `/api/rust/` is worse than red."""
    site = artefacts["site"]
    _set(monkeypatch, artefacts, ATUNE_DOCS_RUSTDOC=None)
    monkeypatch.setenv(assemble.REQUIRE_ENV, "1")

    with pytest.raises(PluginError) as raised:
        assemble.on_post_build(_config(site))

    message = str(raised.value)
    assert "api/rust" in message
    assert "ATUNE_DOCS_RUSTDOC is unset" in message


def test_a_named_but_absent_path_is_reported_as_such(monkeypatch, artefacts):
    """A typo in a CI variable must not read as "the artefact was not wanted"."""
    site = artefacts["site"]
    _set(monkeypatch, artefacts, ATUNE_DOCS_DEMO="/no/such/bundle")
    monkeypatch.setenv(assemble.REQUIRE_ENV, "1")

    with pytest.raises(PluginError) as raised:
        assemble.on_post_build(_config(site))

    assert "does not exist" in str(raised.value)


def test_every_artefact_the_guide_links_to_is_in_the_table(monkeypatch, artefacts):
    """The site publishes three non-markdown paths; the hook must carry all three.

    A one-directional drift test, and the direction is worth being honest about:
    it compares `ARTEFACTS` against a literal in this file, so it fires when the
    table is edited without the test, and it *cannot* fire when a fourth path is
    published. What it buys is that the table cannot be changed silently;
    noticing a new published path is a reader's job.
    """
    destinations = {destination for _, _, destination, _ in assemble.ARTEFACTS}
    assert destinations == {"api/rust", "demo", "bench/index.html"}


def test_dead_rustdoc_source_links_are_dropped_and_live_ones_kept(
    monkeypatch, artefacts
):
    """`--html-no-source` still leaves "Source" anchors on inlined items."""
    doc = artefacts["doc"]
    (doc / "src" / "atune").mkdir(parents=True)
    (doc / "src" / "atune" / "lib.rs.html").write_text("a source page")
    live = '<a class="src" href="../src/atune/lib.rs.html#1-9">Source</a>'
    dead = '<a class="src rightside" href="../src/atune_core/seed.rs.html#4">Source</a>'
    external = '<a class="src" href="https://docs.rs/x/src/lib.rs.html">Source</a>'
    (doc / "atune" / "fn.f.html").write_text(f"<h1>f</h1>{live}{dead}{external}")
    _set(monkeypatch, artefacts)
    assemble.on_post_build(_config(artefacts["site"]))
    page = (artefacts["site"] / "api" / "rust" / "atune" / "fn.f.html").read_text()
    assert page == f"<h1>f</h1>{live}{external}"
