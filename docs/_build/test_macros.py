"""Tests for `docs/_build/macros.py`, run as `pytest docs/_build` from the root.

Why this file exists: a site build exercises the *happy* path of every macro on
every page, and none of the failures the module was written to raise. The link
resolver made that gap load-bearing — an unknown symbol, an ambiguous one and a
crate on neither policy list are all unreachable from `mkdocs build`, and so is
**the released branch of the Rust-link rule**, because nothing is released.
Publishing `atune 0.1` is supposed to change which branch runs and no line of
any page; this is the only place that claim is checked.

`macros.py` is imported the way `mkdocs-macros` imports it — by path, and
**never registered in `sys.modules`** (see that module's `Language` docstring:
registering it is what would let `dataclasses` work, so a test that registered
it would hide the constraint the module is written around). Each `load_macros()`
returns a fresh module object, which is also what keeps the map cache and the
`_env` slot from leaking between tests.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest
import yaml

#: The module under test, and the repository it lives in.
MACROS = Path(__file__).resolve().with_name("macros.py")
REPO_ROOT = Path(__file__).resolve().parents[2]

#: The committed link map — the same file a real build resolves against.
REAL_MAP = REPO_ROOT / "docs" / "api_links.yml"

#: `mkdocs.yml`'s `site_url`, which the stub environment below has to agree with
#: or every self-hosted URL in these tests is measuring the stub instead of the
#: site. `test_the_stub_site_url_is_what_mkdocs_yml_carries` is that check.
SITE_URL = "https://andrejorsula.github.io/atune/"


@pytest.fixture(autouse=True)
def _unreleased(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test starts from "nothing is released", whatever the shell says.

    `$ATUNE_DOCS_VERSION` is the resolver's only environmental input, so a
    developer who happens to have it exported would otherwise send half of these
    tests down the docs.rs branch. Measured before this fixture existed:
    `ATUNE_DOCS_VERSION=0.1 pytest docs/_build` failed two tests that say nothing
    about versions. The released-branch tests set it themselves.
    """
    monkeypatch.delenv("ATUNE_DOCS_VERSION", raising=False)


def load_macros():
    """Load `macros.py` from its path, fresh, without touching `sys.modules`."""
    spec = importlib.util.spec_from_file_location("atune_docs_macros", MACROS)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StubFile:
    """The one `File` attribute `macros.py` reads."""

    def __init__(self, src_uri: str) -> None:
        self.src_uri = src_uri


class StubPage:
    """The one `Page` attribute `macros.py` reads."""

    def __init__(self, src_uri: str) -> None:
        self.file = StubFile(src_uri)


class StubEnv:
    """The three things `macros.py` reaches for on the plugin object.

    `env.macro(fn)` (registration), `env.variables` (the `examples_dir` value)
    and, for the resolver, `env.conf["site_url"]` plus `env.page.file.src_uri`.
    `page=None` models the no-page-context case: the real plugin's `page`
    property raises `AttributeError` before any page renders, and so does
    attribute access on `None`.
    """

    def __init__(
        self,
        src_uri: str | None = "index.md",
        site_url: str | None = SITE_URL,
    ) -> None:
        self.conf = {"site_url": site_url}
        self.page = StubPage(src_uri) if src_uri is not None else None
        self.variables: dict = {}
        self.registered: dict = {}

    def macro(self, function) -> None:  # noqa: ANN001 - mirrors the plugin's signature
        self.registered[function.__name__] = function


def macros_for(src_uri: str | None = "index.md", site_url: str | None = SITE_URL):
    """A fresh `macros.py` with `define_env` already run against a stub env."""
    module = load_macros()
    module.define_env(StubEnv(src_uri=src_uri, site_url=site_url))
    return module


def spliced_map(tmp_path: Path, **sections: dict[str, str]) -> Path:
    """The **real** map with extra keys spliced into it, written to `tmp_path`.

    Two behaviours cannot be reached from the committed map as generated, and
    both are behaviours of the resolver rather than of the map:

    * **A Rust path whose crate is unpublished.** Measured on the committed file:
      every one of the 261 `rust:` values starts with `atune` (260) or
      `atune_core` (1), and both are `publish = true`. The Rust half of the map
      comes from the facade's re-export lists, which cannot name a
      `publish = false` crate, so `policy.unpublished_crates` is real policy with
      no data behind it today — see `test_every_committed_rust_crate_is_published`.
    * **A symbol two sections spell identically.** The committed sections are
      disjoint — see `test_the_committed_sections_do_not_collide`.

    Splicing into the real file rather than writing a miniature one keeps the
    real `policy:` block, so these tests exercise the shipped crate lists and
    URL templates.
    """
    data = yaml.safe_load(REAL_MAP.read_text(encoding="utf-8"))
    for section, entries in sections.items():
        data[section].update(entries)
    path = tmp_path / "api_links.yml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# The map itself
# ---------------------------------------------------------------------------


def test_the_committed_map_loads_and_validates() -> None:
    macros = macros_for()
    api_map = macros._api_map()
    assert api_map["schema"] == macros.API_SCHEMA
    for key in macros.POLICY_KEYS:
        assert key in api_map["policy"], key
    for section in macros.API_SECTIONS:
        assert api_map[section], section


def test_the_stub_site_url_is_what_mkdocs_yml_carries() -> None:
    # `mkdocs.yml` carries a `!relative` tag that `yaml.safe_load` refuses, so
    # read the one line instead of the whole file.
    lines = (REPO_ROOT / "mkdocs.yml").read_text(encoding="utf-8").splitlines()
    declared = [
        line.split(":", 1)[1].strip() for line in lines if line.startswith("site_url:")
    ]
    assert declared == [SITE_URL]


def test_the_committed_sections_collide_on_exactly_one_key() -> None:
    """`atune` is the facade crate *and* the root CLI command, and nothing else is two things.

    This test asserted the sections were disjoint until the generator added a crate-root
    key per crate, at which point `rust:` gained `atune` — which `cli:` has carried
    from the start as the root command. The collision is not a defect: it is the case
    the ambiguity rule was written for, and a page naming it is told to pass
    `lang=`. What matters is that there is exactly **one**, so it can be named here
    and any second collision fails this test rather than surprising a page author.
    """
    macros = macros_for()
    api_map = macros._api_map()
    keys = {section: set(api_map[section]) for section in macros.API_SECTIONS}
    assert keys["rust"] & keys["cli"] == {"atune"}
    assert keys["rust"] & keys["python"] == set()
    assert keys["python"] & keys["cli"] == set()


def test_the_one_colliding_key_is_ambiguous_and_lang_resolves_it() -> None:
    """The collision above, exercised end to end rather than merely observed."""
    macros = macros_for(src_uri="api/rust.md")
    with pytest.raises(macros.MacroError, match="ambiguous") as raised:
        macros.api("atune")
    assert "rust" in str(raised.value)
    assert "cli" in str(raised.value)
    assert macros.api("atune", lang="rust").endswith("/api/rust/atune/index.html)")
    assert macros.api("atune", lang="cli") == "[`atune`](../reference/cli.md#atune)"


def test_the_rust_section_now_reaches_unpublished_crates() -> None:
    """The released branch uses real data; the development branch did not.

    Until the crate-root keys existed, every `rust:` value began with `atune` or
    `atune_core` — both published — so `policy.unpublished_crates` was policy with
    nothing behind it. `atune_py` is the one crate that stays out: its
    lib target is named `atune`, so `cargo doc` writes it into the facade's
    directory and it has no tree of its own.
    """
    macros = macros_for()
    api_map = macros._api_map()
    crates = {path.split("/", 1)[0] for path in api_map["rust"].values()}
    published = set(api_map["policy"]["published_crates"])
    unpublished = set(api_map["policy"]["unpublished_crates"])
    assert crates <= published | unpublished
    assert (
        crates & unpublished
    ), "the docs.rs-versus-self-hosted branch needs both sides"
    assert "atune_py" not in crates


def test_a_missing_map_is_an_error_naming_the_generator(tmp_path: Path) -> None:
    macros = macros_for()
    macros.API_LINKS = tmp_path / "absent.yml"
    regenerate = re.escape("cargo dev generate-all --mode write")
    with pytest.raises(macros.MacroError, match=regenerate):
        macros.api("atune::Study")


def test_a_wrong_schema_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "api_links.yml"
    path.write_text(
        "schema: 99\npolicy: {}\nrust: {}\npython: {}\ncli: {}\n", encoding="utf-8"
    )
    macros = macros_for()
    macros.API_LINKS = path
    with pytest.raises(macros.MacroError, match="schema"):
        macros.api("atune::Study")


def test_a_missing_section_is_an_error(tmp_path: Path) -> None:
    data = yaml.safe_load(REAL_MAP.read_text(encoding="utf-8"))
    del data["cli"]
    path = tmp_path / "api_links.yml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    macros = macros_for()
    macros.API_LINKS = path
    with pytest.raises(macros.MacroError, match=re.escape("`cli:` section")):
        macros.api("atune::Study")


# ---------------------------------------------------------------------------
# the Rust-link rule, both branches
# ---------------------------------------------------------------------------


def test_a_rust_symbol_resolves_self_hosted_when_nothing_is_released() -> None:
    macros = macros_for()
    assert macros.api("atune::Study") == (
        "[`atune::Study`](https://andrejorsula.github.io/atune/dev/api/rust/atune/"
        "struct.Study.html)"
    )


def test_a_released_version_sends_a_published_crate_to_docs_rs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The branch turns on at release, which no site build can reach."""
    monkeypatch.setenv("ATUNE_DOCS_VERSION", "0.1")
    macros = macros_for()
    assert macros.api("atune::Study") == (
        "[`atune::Study`](https://docs.rs/atune/0.1/atune/struct.Study.html)"
    )


def test_a_released_version_keeps_an_unpublished_crate_self_hosted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Spliced: see `spliced_map` — the committed map has no such path."""
    monkeypatch.setenv("ATUNE_DOCS_VERSION", "0.1")
    macros = macros_for()
    macros.API_LINKS = spliced_map(
        tmp_path,
        rust={"atune_gui::Demo": "atune_gui/struct.Demo.html"},
    )
    assert macros.api("atune_gui::Demo") == (
        "[`atune_gui::Demo`](https://andrejorsula.github.io/atune/0.1/api/rust/atune_gui/"
        "struct.Demo.html)"
    )
    # Same map, same version: the published crate still goes to docs.rs, so the
    # two branches are decided per symbol and not per build.
    assert "docs.rs/atune/0.1/" in macros.api("atune::Study")


def test_a_crate_on_neither_policy_list_is_an_error(tmp_path: Path) -> None:
    macros = macros_for()
    macros.API_LINKS = spliced_map(
        tmp_path,
        rust={"atune_ghost::Thing": "atune_ghost/struct.Thing.html"},
    )
    with pytest.raises(macros.MacroError, match="atune_ghost"):
        macros.api("atune_ghost::Thing")


def test_a_site_url_without_a_trailing_slash_is_normalised() -> None:
    """`{site_url}{version}` concatenates directly; a lost slash must not join them."""
    macros = macros_for(site_url="https://andrejorsula.github.io/atune")
    assert "/atune/dev/api/rust/" in macros.api("atune::Study")


def test_no_site_url_is_an_error() -> None:
    macros = macros_for(site_url=None)
    with pytest.raises(macros.MacroError, match="site_url"):
        macros.api("atune::Study")


# ---------------------------------------------------------------------------
# In-site links: page-relative, so mkdocs validates them
# ---------------------------------------------------------------------------


def test_a_python_symbol_resolves_relative_to_the_page() -> None:
    macros = macros_for(src_uri="concepts/study-and-trial.md")
    assert macros.api("atune.Study.optimize") == (
        "[`atune.Study.optimize`](../api/python.md#atune.Study.optimize)"
    )


def test_a_python_symbol_from_two_directories_deep_climbs_twice() -> None:
    """No page in `nav` is two deep today; the prefix is computed, not tabulated."""
    macros = macros_for(src_uri="howto/rl/tune-a-policy.md")
    assert (
        macros.api("atune.Study") == "[`atune.Study`](../../api/python.md#atune.Study)"
    )


def test_a_cli_symbol_resolves_relative_to_the_page() -> None:
    macros = macros_for(src_uri="howto/tune-any-program.md")
    assert macros.api("atune run") == "[`atune run`](../reference/cli.md#atune-run)"


def test_a_top_level_page_gets_no_prefix() -> None:
    macros = macros_for(src_uri="index.md")
    assert macros.api("atune run") == "[`atune run`](reference/cli.md#atune-run)"


def test_no_page_context_is_an_error() -> None:
    macros = macros_for(src_uri=None)
    with pytest.raises(macros.MacroError, match="no page being rendered"):
        macros.api("atune run")


def test_link_text_can_be_overridden() -> None:
    macros = macros_for(src_uri="index.md")
    assert macros.api("atune.create_study", "create a study") == (
        "[create a study](api/python.md#atune.create_study)"
    )


def test_a_disambiguated_key_does_not_put_rustdocs_prefix_on_the_page() -> None:
    """`trait@` says which item the author means; it is not part of any name.

    The two labels come out identical while the links differ, which is the point:
    `atune::Space` is the name of both the trait and the derive macro, and only
    the sentence around the link can say which one is meant.
    """
    macros = macros_for(src_uri="index.md")
    for key, page in (
        ("trait@atune::Space", "trait.Space.html"),
        ("derive@atune::Space", "derive.Space.html"),
    ):
        rendered = macros.api(key)
        assert rendered.startswith("[`atune::Space`](")
        assert rendered.endswith(f"/atune/{page})")
        assert "@" not in rendered


# ---------------------------------------------------------------------------
# Lookup: exactly one hit, and the messages when there are none or two
# ---------------------------------------------------------------------------


def test_an_unknown_symbol_raises_with_a_close_match() -> None:
    macros = macros_for()
    with pytest.raises(macros.MacroError, match=re.escape("atune::Studdy")) as raised:
        macros.api("atune::Studdy")
    message = str(raised.value)
    assert "atune::Study" in message
    for section in macros.API_SECTIONS:
        assert section in message


def test_an_ambiguous_symbol_names_every_section_that_matched(tmp_path: Path) -> None:
    """Spliced: the committed sections are disjoint (see `spliced_map`)."""
    macros = macros_for()
    macros.API_LINKS = spliced_map(
        tmp_path,
        rust={"atune::both": "atune/fn.both.html"},
        cli={"atune::both": "reference/cli.md#atune-both"},
    )
    with pytest.raises(macros.MacroError, match="ambiguous") as raised:
        macros.api("atune::both")
    message = str(raised.value)
    assert "rust" in message
    assert "cli" in message
    assert "lang=" in message
    # And `lang=` is the way out the message offers.
    resolved = macros.api("atune::both", lang="rust")
    assert resolved.endswith("/api/rust/atune/fn.both.html)")


def test_lang_restricts_the_lookup_to_one_section() -> None:
    macros = macros_for(src_uri="index.md")
    assert "api/python.md" in macros.api("atune.Study", lang="python")
    with pytest.raises(macros.MacroError, match="no such symbol"):
        macros.api("atune.Study", lang="rust")


def test_an_unknown_lang_names_the_sections_that_exist() -> None:
    macros = macros_for()
    with pytest.raises(macros.MacroError, match="python"):
        macros.api("atune::Study", lang="rustdoc")


# ---------------------------------------------------------------------------
# `code_header`: unchanged without `api_functions`, an indented row with it
# ---------------------------------------------------------------------------


def test_code_header_without_api_functions_is_unchanged() -> None:
    macros = macros_for()
    assert macros.code_header("rust") == '=== "Rust"'
    assert macros.code_header("python", "a-section") == '=== "Python"'
    assert macros.code_header("cli", api_functions=[]) == '=== "CLI"'


def test_code_header_with_api_functions_indents_the_link_row() -> None:
    macros = macros_for(src_uri="tutorial/first-study.md")
    rendered = macros.code_header("rust", api_functions=["atune::Study", "atune::Tpe"])
    header, blank, row = rendered.split("\n")
    assert header == '=== "Rust"'
    assert blank == ""
    assert row.startswith(macros.TAB_INDENT + "[")
    assert row[: len(macros.TAB_INDENT) + 1] == "    ["
    assert macros.LINK_SEPARATOR in row
    assert row.count("](") == 2
    # No trailing newline: the caller appends its own blank line and fence.
    assert not rendered.endswith("\n")


def test_code_header_resolves_python_and_cli_symbols_too() -> None:
    macros = macros_for(src_uri="howto/inspect-a-study.md")
    rendered = macros.code_header("python", api_functions=["atune.Study.trials"])
    assert rendered.endswith(
        "[`atune.Study.trials`](../api/python.md#atune.Study.trials)"
    )


def test_code_header_fails_the_build_on_one_bad_symbol() -> None:
    macros = macros_for()
    with pytest.raises(macros.MacroError, match="no such symbol"):
        macros.code_header("rust", api_functions=["atune::Study", "atune::Nope"])


def test_code_header_rejects_a_bare_string() -> None:
    """`api_functions="atune::Study"` would look up its characters one by one."""
    macros = macros_for()
    with pytest.raises(macros.MacroError, match="list of symbols"):
        macros.code_header("rust", api_functions="atune::Study")


def test_define_env_registers_all_three_macros() -> None:
    module = load_macros()
    env = StubEnv()
    module.define_env(env)
    assert sorted(env.registered) == ["api", "code_block", "code_header"]
    assert env.variables["examples_dir"] == "examples"


# ---------------------------------------------------------------------------
# `code_block` — the other half of the module, and until the infrastructure
# review the untested half. Measured then: gutting the empty-file check, the
# region-marker check, `_fence` and `EXAMPLE_NAME` all at once left the suite
# green, so every guard in the file that a page depends on was unpinned.
# ---------------------------------------------------------------------------


def macros_with_examples(tmp_path: Path, **files: str):
    """A fresh module whose `EXAMPLES_DIR` is a throwaway tree.

    Keys are `<language>__<stem>` — a test argument cannot contain a slash — and
    the suffix comes from the module's own registry, so a test cannot disagree
    with `LANGUAGES` about what a Python arm is called.
    """
    macros = macros_for()
    root = tmp_path / "examples"
    for key, text in files.items():
        language, _, stem = key.partition("__")
        entry = macros._BY_KEY[language]
        path = root / entry.directory / f"{stem}{entry.suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    macros.EXAMPLES_DIR = root
    return macros


def test_two_arms_render_two_linked_tabs(tmp_path: Path) -> None:
    macros = macros_with_examples(
        tmp_path,
        rust__demo="fn main() {}\n",
        python__demo="print(1)\n",
    )
    rendered = macros.code_block("demo")
    assert rendered.count('=== "') == 2
    assert '=== "Rust"' in rendered
    assert '=== "Python"' in rendered
    assert '--8<-- "examples/rust/demo.rs"' in rendered
    assert '--8<-- "examples/python/demo.py"' in rendered
    # Every include sits inside its tab, indented, or Material ends the tab.
    for line in rendered.splitlines():
        if "--8<--" in line:
            assert line.startswith(macros.TAB_INDENT)


def test_an_absent_arm_degrades_instead_of_failing(tmp_path: Path) -> None:
    """ point 2: a missing Python arm gives a Rust-only group, not a fake one."""
    macros = macros_with_examples(tmp_path)
    (tmp_path / "examples" / "rust").mkdir(parents=True)
    (tmp_path / "examples" / "rust" / "solo.rs").write_text("fn main() {}\n")

    rendered = macros.code_block("solo")
    assert rendered.count('=== "') == 1
    assert '=== "Rust"' in rendered


def test_a_language_the_page_named_explicitly_must_exist(tmp_path: Path) -> None:
    macros = macros_with_examples(tmp_path)
    (tmp_path / "examples" / "rust").mkdir(parents=True)
    (tmp_path / "examples" / "rust" / "solo.rs").write_text("fn main() {}\n")

    with pytest.raises(
        macros.MacroError, match="examples/python/solo.py does not exist"
    ):
        macros.code_block("solo", languages=["rust", "python"])


def test_an_example_with_no_arm_at_all_is_an_error(tmp_path: Path) -> None:
    macros = macros_with_examples(tmp_path)
    with pytest.raises(macros.MacroError, match="no example file exists"):
        macros.code_block("rastigrin")


def test_an_empty_file_is_an_error(tmp_path: Path) -> None:
    """An empty tab reads as 'this needs no code' — a claim no example should make."""
    macros = macros_with_examples(tmp_path)
    (tmp_path / "examples" / "rust").mkdir(parents=True)
    (tmp_path / "examples" / "rust" / "hollow.rs").write_text("\n\n")

    with pytest.raises(macros.MacroError, match="is empty"):
        macros.code_block("hollow")


def _regioned(tmp_path: Path, body: str) -> str:
    return f"fn main() {{}}\n// --8<-- [start:core]\n{body}// --8<-- [end:core]\n"


def test_a_region_the_file_does_not_carry_is_an_error(tmp_path: Path) -> None:
    macros = macros_with_examples(tmp_path)
    (tmp_path / "examples" / "rust").mkdir(parents=True)
    (tmp_path / "examples" / "rust" / "r.rs").write_text(
        _regioned(tmp_path, "let x = 1;\n")
    )

    with pytest.raises(macros.MacroError, match=r"0 `--8<-- \[start:absent\]` markers"):
        macros.code_block("r", section="absent")


def test_a_region_delimited_twice_is_an_error(tmp_path: Path) -> None:
    macros = macros_with_examples(tmp_path)
    (tmp_path / "examples" / "rust").mkdir(parents=True)
    doubled = _regioned(tmp_path, "let x = 1;\n") + _regioned(tmp_path, "let y = 2;\n")
    (tmp_path / "examples" / "rust" / "r.rs").write_text(doubled)

    with pytest.raises(macros.MacroError, match="expected exactly 1"):
        macros.code_block("r", section="core")


def test_an_empty_region_is_an_error(tmp_path: Path) -> None:
    """The one failure `pymdownx.snippets` cannot see: markers around nothing.

    It finds the region, emits what is inside it, and the tab renders as a
    heading over an empty code box. Reached by moving code out of a region and
    leaving the markers behind, which is the ordinary way to reach it.
    """
    macros = macros_with_examples(tmp_path)
    (tmp_path / "examples" / "rust").mkdir(parents=True)
    (tmp_path / "examples" / "rust" / "r.rs").write_text(_regioned(tmp_path, "\n"))

    with pytest.raises(macros.MacroError, match="nothing inside it"):
        macros.code_block("r", section="core")


def test_a_region_whose_markers_are_reversed_is_an_error(tmp_path: Path) -> None:
    macros = macros_with_examples(tmp_path)
    (tmp_path / "examples" / "rust").mkdir(parents=True)
    (tmp_path / "examples" / "rust" / "r.rs").write_text(
        "// --8<-- [end:core]\nlet x = 1;\n// --8<-- [start:core]\n"
    )

    with pytest.raises(macros.MacroError, match="before the"):
        macros.code_block("r", section="core")


def test_the_fence_grows_past_any_fence_inside_the_file(tmp_path: Path) -> None:
    """A source line of three backticks would otherwise close the macro's fence.

    `examples/rust/rastrigin.rs` is one edit from this: its `//!` header carries a
    fenced block, and it only survives because every line is `//! `-prefixed.
    """
    macros = macros_with_examples(tmp_path)
    (tmp_path / "examples" / "rust").mkdir(parents=True)
    # Unprefixed on purpose. The real file survives only because every line of its
    # header is `//! `-prefixed, which is what makes it one edit from this.
    (tmp_path / "examples" / "rust" / "f.rs").write_text("```\nlet x = 1;\n```\n")

    rendered = macros.code_block("f")
    assert "````rust" in rendered


def test_an_example_name_cannot_climb_out_of_examples(tmp_path: Path) -> None:
    """`EXAMPLE_NAME` is the containment guard, and a page may only publish gated code."""
    macros = macros_with_examples(tmp_path)
    with pytest.raises(macros.MacroError, match=r"\[a-z0-9\]"):
        macros.code_block("../../crates/atune/src/lib")


def test_a_region_name_outside_the_snippet_grammar_is_an_error(tmp_path: Path) -> None:
    macros = macros_with_examples(tmp_path)
    with pytest.raises(macros.MacroError, match="pymdownx.snippets' own grammar"):
        macros.code_block("demo", section="Not A Region")


def test_an_unknown_language_names_the_registry(tmp_path: Path) -> None:
    macros = macros_with_examples(tmp_path)
    with pytest.raises(macros.MacroError, match="unknown language"):
        macros.code_block("demo", languages=["ruby"])


def test_the_cli_arm_is_included_without_a_fence(tmp_path: Path) -> None:
    """`examples/cli/*.md` are `trycmd` cases carrying their own console fences."""
    macros = macros_with_examples(tmp_path)
    (tmp_path / "examples" / "cli").mkdir(parents=True)
    (tmp_path / "examples" / "cli" / "c.md").write_text(
        "```console\n$ atune --help\n```\n"
    )

    rendered = macros.code_block("c", languages=["cli"])
    assert '--8<-- "examples/cli/c.md"' in rendered
    assert "```" not in rendered


# ---------------------------------------------------------------------------
# Infrastructure regression guards
# ---------------------------------------------------------------------------


def test_a_site_url_for_a_sibling_repository_is_an_error() -> None:
    """The site URL assertion has to compare path segments, not characters.

    `…/atune` is a raw string prefix of `…/atune-internal` and `…/atune-docs`, so
    the check that exists to catch "`site_url` changed and the map was not
    regenerated" passed for exactly the edit it was written for: renaming the
    repository. Every self-hosted Rust link would then be emitted against the old
    path, on a green build, and nothing downstream could see it.
    """
    for sibling in (
        "https://andrejorsula.github.io/atune-internal/",
        "https://andrejorsula.github.io/atune-docs/",
        "https://andrejorsula.github.io/atunex/",
    ):
        macros = macros_for(site_url=sibling)
        with pytest.raises(macros.MacroError, match="site_base"):
            macros.api("atune::Study")


def test_a_version_segment_added_by_mike_still_passes() -> None:
    """The other half of the same check: `mike` rewrites `site_url` before building."""
    for versioned in (
        "https://andrejorsula.github.io/atune/latest",
        "https://andrejorsula.github.io/atune/0.1/",
    ):
        macros = macros_for(site_url=versioned)
        # The link is built from `policy.site_base`, never from `site_url`, so it
        # carries the version once whatever `mike` did to the live value.
        assert macros.api("atune::Study") == (
            "[`atune::Study`](https://andrejorsula.github.io/atune/dev/api/rust/atune/"
            "struct.Study.html)"
        )


def test_an_empty_version_variable_reads_as_unreleased(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`ATUNE_DOCS_VERSION=` is what a skipped CI step leaves behind.

    `os.environ.get(key, default)` returns `""` for an exported-but-empty
    variable, and `"" != "dev"` took the *released* branch: every published crate
    resolved to `https://docs.rs/atune//atune/…`, a 404, on a build that also
    silently claimed a release exists.
    """
    monkeypatch.setenv("ATUNE_DOCS_VERSION", "")
    macros = macros_for()
    assert "docs.rs" not in macros.api("atune::Study")
    assert "/dev/api/rust/" in macros.api("atune::Study")


def test_link_text_containing_a_bracket_is_an_error() -> None:
    """`[the Study] type](url)` renders as literal characters, silently."""
    macros = macros_for()
    with pytest.raises(macros.MacroError, match="closes the Markdown link early"):
        macros.api("atune::Study", "the Study] type")


def test_a_symbol_that_is_not_a_string_is_a_macro_error() -> None:
    macros = macros_for()
    with pytest.raises(macros.MacroError, match="non-empty string"):
        macros.api(None)
