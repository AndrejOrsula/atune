"""Macros for the atune documentation site.

Loaded by `mkdocs-macros-plugin` (`plugins.macros.module_name` in
`mkdocs.yml`). It provides the macros every code-carrying page in the guide is
built from:

* `code_block(name, ...)` — a Material content-tab group, one tab per language,
  each tab pulling a **real file** out of `examples/` through
  `pymdownx.snippets`.
* `code_header(language, ...)` — just the `=== "Label"` header line, for a page
  that needs to assemble a tab group by hand, optionally followed by the
  reference links for the symbols that tab demonstrates.
* `api(symbol, ...)` — one Markdown link to a symbol's reference page, for
  prose.

Why a macro at all: a hand-written Markdown page may not contain code. Every
code block on the site is therefore a call into this file, resolving to a path
under `examples/` that CI compiles and runs. A page cannot show code that
does not work, because a page cannot show code.

Design shape borrowed from polars, with atune's fail-closed rules
bolted on.

## The API-link map

The API-link rule, in one sentence: "Prose never spells a reference URL; it names a symbol,
and `api_links.yml` resolves it." `docs/api_links.yml` is generated from the
live API of all three surfaces by `cargo dev generate-all --mode write`, and
`--mode check` fails on an identifier the API no longer carries. This
module is the consuming half. Two rules of it are worth stating, because both
were tempting to do the easy way:

* **The language is never inferred from the spelling.** `atune::Study`,
  `atune.Study` and `atune run` differ only by separator *today*, which is an
  accident and not a contract. A symbol is looked up in all three sections of
  the map and must hit **exactly one**; `lang=` restricts the search for a name
  that two sections genuinely spell the same way.
* **A Rust link's shape is policy, applied — not an answer, written down.** The
  map's `policy.rust_released` / `policy.rust_unreleased` templates and its two
  crate lists decide it, against `$ATUNE_DOCS_VERSION` (a published crate
  on a released version goes to docs.rs, everything else to that version's own
  `/api/rust/`, which exists for every version so the `publish = false` crates
  have a reference at all). Nothing is released today, so every Rust link
  resolves self-hosted — publishing `atune 0.1` changes which branch of
  `_rust_url` runs, not a line of this file and not a word of any page.

Python and CLI targets are pages **inside this site**, so they are emitted
*page-relative* rather than absolute. That is deliberate: a relative Markdown
link is one mkdocs' own resolver follows, which puts every Python and CLI link
in the map under `validation.links.not_found` and `validation.links.anchors`
(both `warn`, and `strict: true` promotes them) on every single build.

## Failure policy

The whole point of the mechanism is that a tab cannot lie. `pymdownx.snippets`
with `check_paths: true` already fails the build on a **missing file**, and — in
the pinned version, measured — on a `:section` suffix naming a region the file
does not contain. It cannot see the four failures below, so this module checks
them first and raises `MacroError` (which `on_error_fail: true` turns into a
failed build). The region check overlaps with `pymdownx`'s and is kept anyway:
it names the example, the language and the marker, and it fires before the page
renders rather than during it.

1. **No language of an example exists at all.** `code_block("rastigrin")` — a
   typo — would otherwise render an empty tab group: a heading, then nothing.
   Fail, naming the paths that were looked for.
2. **A file exists but is empty.** An empty tab is indistinguishable from a
   feature that takes no code. Fail.
3. **A region exists but is empty**, or its markers are the wrong way round.
   This is the one nothing else sees: `pymdownx.snippets` finds the region,
   emits the nothing that is inside it, and the tab renders as a heading over an
   empty code box. It is one edit away at any time — moving code out of a region
   and leaving the markers behind is the ordinary way to reach it. The unknown-
   region case is checked here too, for the message rather than the coverage.
4. **A language that was asked for by name is missing.** `languages=["python"]`
   is an assertion by the page author; breaking it is an error.

The one failure that is *not* an error is a language the caller did not name
explicitly being absent: a missing Python arm must degrade to a Rust-only tab
group rather than to a fabricated one. That degradation is logged (at INFO, so `mkdocs build -v` shows it) rather than being wholly
invisible — a deleted example should leave a trace even though it may not stop
the build. It is not logged at WARNING because `--strict` promotes a warning to
a failure, and most pages legitimately have no CLI arm: `examples/cli/` exists
but carries three `trycmd` cases, not one per example, so a WARNING here
would fail the build on the *normal* shape of a two-tab page.

The link resolver adds five more, and **none of them degrades**. A symbol
rendered as a plain code span when the map cannot resolve it would defeat the
map's only purpose, which is that a page cannot name a symbol the API no longer
has:

5. **The map is unusable** — `docs/api_links.yml` absent, not a mapping, a
   `schema:` this module does not resolve, or a missing `policy:` key or
   symbol section. Every message names the file and `cargo dev generate-all
   --mode write`, because "the map is broken" without the command is a dead end.
6. **A symbol is in none of the three sections.** A rename is the common case,
   so the message offers the closest keys in the map: the fix is nearly always
   one of them.
7. **A symbol is in more than one section**, which no `lang=` narrowed down.
   Guessing the language from the punctuation is what the first rule of "The
   API-link map" above forbids, so this asks the page's author instead.
8. **A Rust path's crate is on neither `policy` list.** The generator reads both
   lists from the workspace manifests and refuses to emit a path outside them,
   so this can only mean the map and this resolver disagree about the map's
   shape.
9. **No page is being rendered**, so the `../` prefix of a page-relative link
   cannot be computed. There is no such call in normal operation; a link with a
   guessed prefix would resolve from some pages and 404 from others, which is
   worse than a failed build.
"""

from __future__ import annotations

import difflib
import logging
import os
import re
from pathlib import Path

# Not a fifth entry in `docs/requirements.txt` (documentation rule 5 in
# `docs/project/contributing.md`): mkdocs itself reads `mkdocs.yml` with PyYAML,
# so `yaml` is importable wherever this module is, and the four-entry cap on
# that file is untouched.
import yaml

#: The repository root: `docs/_build/macros.py` -> `docs/_build` -> `docs` -> `.`
REPO_ROOT = Path(__file__).resolve().parents[2]

#: Everything a page may include lives under here, and nothing outside it may
#: be included. `pymdownx.snippets`' `base_path` is the repository root (it has
#: to be, so that a snippet path reads the same as a path in a shell command),
#: so this module is what keeps an include from wandering into `crates/` or
#: out of the tree entirely.
EXAMPLES_DIR = REPO_ROOT / "examples"

#: `pymdownx.snippets`' own grammar for a section name. A name outside it never
#: matches a marker, and the include silently yields nothing, so it is rejected
#: here with a message instead.
SECTION_NAME = re.compile(r"^[a-z][-_0-9a-z]*$")

#: An example's name is the stem its files share across `examples/*/`. Confining
#: it to this grammar is also what keeps `code_block("../../etc/passwd")` from
#: resolving: `EXAMPLES_DIR` is joined with the name, and a name that cannot
#: contain `/` or `.` cannot climb out of it.
EXAMPLE_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]*$")

#: The generated API-link map: every symbol a page may name, valued by
#: where its reference lives. Not hand-written and not hand-checkable.
API_LINKS = REPO_ROOT / "docs" / "api_links.yml"

#: What writes `API_LINKS`, named in every message about it. "The map is broken"
#: without the command that rebuilds it is a dead end for whoever reads it.
REGENERATE = "cargo dev generate-all --mode write"

#: The only `schema:` this resolver understands. The map carries a version so
#: that a shape change is one loud failure here rather than a `KeyError` three
#: frames deep inside a page render.
API_SCHEMA = 1

#: The map's symbol sections, and the order a lookup searches them in. A symbol
#: must be in exactly one; see the module docstring on why the language is not
#: guessed from the spelling.
API_SECTIONS = ("rust", "python", "cli")

#: The `policy:` keys this module reads. Checked on load, so a map written by an
#: older `api-links` fails naming the key it lacks instead of half-resolving.
POLICY_KEYS = (
    "version_env",
    "unreleased_version",
    "rust_released",
    "rust_unreleased",
    "page_link",
    "published_crates",
    "unpublished_crates",
)

#: How many alternatives an unknown symbol's message offers. A rename is the
#: common cause and the new name is nearly always one of the nearest few.
CLOSE_MATCHES = 5

#: rustdoc's own disambiguator separator. A name that is two items — `atune::Space`
#: is a trait and a derive macro — carries no bare key, so the map spells the two
#: `trait@atune::Space` and `derive@atune::Space`. The prefix is how an author says
#: which one they mean; it is not part of any name, so it never reaches a page.
DISAMBIGUATOR = "@"

#: Separator between the links of a `code_header(api_functions=[...])` row. A
#: middle dot rather than a comma, because every entry is a code span and a comma
#: between two of them reads as part of one.
LINK_SEPARATOR = " · "

#: A Material content tab's body indentation. `code_header`'s link row carries it
#: itself, because what the caller appends after it is its own indented fence.
TAB_INDENT = "    "

_log = logging.getLogger("mkdocs.plugins.macros")


class MacroError(RuntimeError):
    """A documentation page asked for code that is not there.

    Raised rather than degraded, because the alternative to raising is a page
    that shows a reader an empty box.
    """


class Language:
    """One arm of an example: where its files live and how they render.

    Deliberately not a `@dataclass`: `mkdocs-macros` imports this file with a
    bare `importlib` spec and never registers it in `sys.modules`, so
    `dataclasses` cannot look the module up by name and dies with
    `AttributeError: 'NoneType' object has no attribute '__dict__'` at import
    time. Measured on mkdocs-macros-plugin 1.5.0 / CPython 3.13.
    """

    __slots__ = ("directory", "fence", "key", "label", "suffix")

    def __init__(
        self,
        key: str,
        label: str,
        directory: str,
        suffix: str,
        fence: str | None,
    ) -> None:
        #: The key a page uses in `languages=[...]`.
        self.key = key
        #: The tab label. Material's `content.tabs.link` groups tabs across the
        #: whole site by this exact string, so it must not vary between pages.
        self.label = label
        #: Subdirectory of `examples/`.
        self.directory = directory
        #: File extension, including the dot.
        self.suffix = suffix
        #: Fenced-code language, or `None` when the file is already Markdown
        #: and is included verbatim (the CLI arm: `examples/cli/*.md` are
        #: `trycmd` cases that carry their own console fences).
        self.fence = fence


#: The registry. Adding a fourth language is one entry here plus a directory
#: under `examples/`; no page and no `mkdocs.yml` line changes.
LANGUAGES: tuple[Language, ...] = (
    Language("rust", "Rust", "rust", ".rs", "rust"),
    Language("python", "Python", "python", ".py", "python"),
    # `examples/cli/` exists but holds three `trycmd` cases rather than
    # one file per example, and those are included directly by the how-to pages
    # that own them. So a `code_block` call still degrades to two tabs for every
    # example without a CLI arm, which is the absent-arm rule; adding
    # `examples/cli/<name>.md` is all it takes to give one a third.
    Language("cli", "CLI", "cli", ".md", None),
)

_BY_KEY = {language.key: language for language in LANGUAGES}

#: The plugin object, kept because `env.macro` registers plain functions that are
#: then called without it — and two things a link needs live only there: mkdocs'
#: `site_url` (a config value) and the page being rendered, whose depth under
#: `docs/` is the `../` prefix of every page-relative link. One build is one
#: process with one env, set once before any page renders.
_env = None

#: The parsed `API_LINKS`, read once per build. Deferred rather than loaded at
#: import time on purpose: a failure then surfaces as a macro error attributed to
#: the page that asked for a link, which is the page whose author can fix it — an
#: import-time raise is a traceback with no page in it.
_map_cache = None


def define_env(env) -> None:  # noqa: ANN001 - the plugin's own hook signature
    """Register the macros with `mkdocs-macros-plugin`.

    Also drops the cached map. `mkdocs build` is one process and one build, so
    this is a no-op there — but `mkdocs serve` rebuilds in the *same* process, and
    a cache that outlived a rebuild would resolve every symbol against the map as
    it was when the server started. Regenerating the map and watching the page not
    change is a worse failure than either a pass or a fail, because it is silent.
    """
    global _env, _map_cache  # noqa: PLW0603 - the plugin hands the env over exactly here
    _env = env
    _map_cache = None
    env.macro(code_block)
    env.macro(code_header)
    env.macro(api)
    # Handy in prose: `{{ examples_dir }}/rust/rastrigin.rs` without hard-coding
    # the layout in thirty pages.
    env.variables["examples_dir"] = "examples"


def api(symbol: str, text: str | None = None, lang: str | None = None) -> str:
    """Return one Markdown link to `symbol`'s reference page.

    The prose-facing half of the API-link rule: a page names a symbol and
    `docs/api_links.yml` resolves it. A symbol the map does not carry fails the
    build, which is the whole point — the map is generated from the live API, so
    a name that is not in it is a name that no longer exists.

    Args:
        symbol: A key of the map, spelled exactly as `docs/api_links.yml`
            spells it: `"atune::Study"`, `"trait@atune::Space"`,
            `"atune.create_study"`, `"atune run"`.
        text: The link text. Defaults to the symbol in a code span, which is
            what a reference mention should look like; pass prose for a link
            that sits inside a sentence.
        lang: `"rust"`, `"python"` or `"cli"`, to restrict the lookup to one
            section. Needed only for a symbol two sections spell identically —
            the ambiguity failure says so when it happens.

    Returns:
        One Markdown inline link with no surrounding whitespace, so it can sit
        mid-sentence: `` [`atune::Study`](https://…/dev/api/rust/…) ``.
    """
    if not isinstance(symbol, str) or not symbol:
        msg = (
            f"api({symbol!r}): a symbol is a key of docs/api_links.yml, spelled as a "
            "non-empty string. Anything else is a page-authoring mistake, and letting "
            "it through produces a `TypeError` three frames down with no page in it."
        )
        raise MacroError(msg)
    if text is not None and "]" in text:
        msg = (
            f"api({symbol!r}, text={text!r}): link text containing `]` closes the "
            "Markdown link early, so the rest of the text and the URL render as "
            "literal characters. Rewrite the text, or escape the bracket."
        )
        raise MacroError(msg)
    return f"[{text if text else _default_label(symbol)}]({_api_url(symbol, lang)})"


def _default_label(symbol: str) -> str:
    """The symbol in a code span, with rustdoc's disambiguator prefix removed.

    A name that is two items carries no bare key, so a page has to ask for
    `trait@atune::Space` or `derive@atune::Space` — but `trait@` is rustdoc's
    syntax for *saying which item you mean*, not part of the name, and a reader
    has never seen it. Rendering it would put a spelling on the page that exists
    nowhere in the API.

    The two labels are then identical while the links differ, which is correct:
    `atune::Space` really is the name of both the trait and the derive, and which
    one a sentence means is the sentence's job. Pass `text` for anything else.
    """
    _, _, name = symbol.rpartition(DISAMBIGUATOR)
    return f"`{name}`"


def code_header(
    language: str,
    section: str = "",
    api_functions: list[str] | None = None,
    lang: str | None = None,
) -> str:
    """Return the `=== "Label"` header line for one language's tab.

    `section` is accepted and ignored: the header does not carry the region
    name. Callers pass it for symmetry with `code_block`.

    `api_functions` is the tab's link row: the symbols the tab's code
    demonstrates, each resolved through `docs/api_links.yml` by `api()`. Every
    entry resolves independently and any one failure fails the build; a header
    that silently dropped the links it was asked for is exactly the quiet
    degradation this file exists to prevent.

    The return value's indentation is a contract the signature cannot show, so,
    exactly — the header, a blank line, and **one line indented four spaces**::

        code_header("rust", api_functions=["atune::Study", "atune::Tpe"])

        '=== "Rust"\\n\\n [`atune::Study`](…) · [`atune::Tpe`](…)'

    The indent is what lands the row *inside* the Material content tab instead
    of ending it. There is no trailing newline, exactly as for the bare header:
    the caller writes its own blank line and then its own indented fence.

    Args:
        language: A key of the `LANGUAGES` registry — `"rust"`, `"python"`,
            `"cli"`.
        section: Reserved; see above.
        api_functions: Symbols to render as the tab's link row. Falsy (the
            default) returns the header line alone.
        lang: Passed to `api()` for every entry, to restrict the lookup to one
            section of the map.
    """
    header = f'=== "{_language(language).label}"'
    if not api_functions:
        return header
    if isinstance(api_functions, str):
        msg = (
            f"code_header({language!r}, api_functions={api_functions!r}): "
            "`api_functions` is a list of symbols, and a bare string iterates as "
            "its characters — which would look up 'a', 't', 'u' … one at a time. "
            f"Pass [{api_functions!r}]."
        )
        raise MacroError(msg)
    links = LINK_SEPARATOR.join(api(symbol, lang=lang) for symbol in api_functions)
    return f"{header}\n\n{TAB_INDENT}{links}"


def code_block(
    name: str,
    section: str | None = None,
    languages: list[str] | None = None,
) -> str:
    """Render one example as a group of linked Material content tabs.

    Args:
        name: The example's stem, shared by every language arm —
            `"rastrigin"` resolves to `examples/rust/rastrigin.rs`,
            `examples/python/rastrigin.py`, `examples/cli/rastrigin.md`.
        section: A `--8<-- [start:<section>]` / `[end:<section>]` region to pull
            instead of the whole file. Omit it to include the whole file. A
            region that the file does not delimit, delimits twice, delimits
            backwards, or delimits around nothing is an error rather than an
            empty tab.
        languages: Restrict to, and **require**, these arms. Omit it to render
            whichever arms exist (the normal case).

    Returns:
        Markdown: one `=== "Label"` block per arm, each containing a
        `pymdownx.snippets` include of the real file.
    """
    if not EXAMPLE_NAME.match(name):
        msg = (
            f"code_block({name!r}): an example name is the shared stem of its files "
            "under examples/, so it must match [a-z0-9][a-z0-9_-]*. Anything else is "
            "either a typo or an attempt to reach outside examples/, and a page may "
            "only publish code that the example gates cover."
        )
        raise MacroError(msg)

    if section is not None and not SECTION_NAME.match(section):
        msg = (
            f"code_block({name!r}, section={section!r}): a snippet region name must "
            "match pymdownx.snippets' own grammar, [a-z][-_0-9a-z]*. A name outside "
            "it can never match a `--8<-- [start:...]` marker, so the include would "
            "quietly produce nothing."
        )
        raise MacroError(msg)

    if languages is None:
        requested, required = list(LANGUAGES), False
    else:
        requested, required = [_language(key) for key in languages], True

    blocks: list[str] = []
    looked_for: list[str] = []
    for language in requested:
        relative = f"examples/{language.directory}/{name}{language.suffix}"
        looked_for.append(relative)
        # Joined onto `EXAMPLES_DIR`, not onto `REPO_ROOT`, so the containment
        # property `EXAMPLE_NAME` is documented as providing is a property of the
        # code and not only of the string. `relative` stays repo-relative because
        # that is what `pymdownx.snippets` resolves against.
        path = EXAMPLES_DIR / language.directory / f"{name}{language.suffix}"
        if not path.is_file():
            if required:
                msg = (
                    f"code_block({name!r}, languages={languages!r}): "
                    f"{relative} does not exist. The page named this language "
                    "explicitly, so the arm is required; drop it from `languages` "
                    "to let the tab group degrade to the arms that do exist."
                )
                raise MacroError(msg)
            _log.info(
                "code_block(%r): no %s arm (%s); rendering without that tab.",
                name,
                language.key,
                relative,
            )
            continue
        text = _check_readable(path, relative, name, section)
        blocks.append(_tab(language, relative, section, _fence(text)))

    if not blocks:
        msg = (
            f"code_block({name!r}): no example file exists for any language. "
            f"Looked for: {', '.join(looked_for)}. An example that exists in no "
            "language renders as an empty tab group, so this is an error rather "
            "than a degradation."
        )
        raise MacroError(msg)

    return "\n".join(blocks) + "\n"


def _language(key: str) -> Language:
    try:
        return _BY_KEY[key]
    except KeyError:
        msg = (
            f"unknown language {key!r}; the registry in docs/_build/macros.py knows "
            f"{', '.join(sorted(_BY_KEY))}."
        )
        raise MacroError(msg) from None


def _check_readable(path: Path, relative: str, name: str, section: str | None) -> str:
    """Fail on the two things `pymdownx.snippets` cannot see: empty, and no region.

    Returns the file's text, so the caller can size the fence around it.
    """
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        msg = (
            f"code_block({name!r}): {relative} is empty. An empty tab reads as "
            "'this needs no code', which is a claim no example should make by "
            "accident."
        )
        raise MacroError(msg)

    if section is None:
        return text

    bounds: dict[str, re.Match[str]] = {}
    for kind in ("start", "end"):
        marker = re.compile(rf"--8<--\s+\[\s*{kind}\s*:\s*{re.escape(section)}\s*\]")
        found = marker.findall(text)
        if len(found) != 1:
            msg = (
                f"code_block({name!r}, section={section!r}): {relative} contains "
                f"{len(found)} `--8<-- [{kind}:{section}]` markers, expected exactly 1. "
                "pymdownx.snippets emits nothing for a region it cannot delimit, so "
                "this would have rendered an empty code fence."
            )
            raise MacroError(msg)
        bounds[kind] = marker.search(text)  # type: ignore[assignment]

    # The markers exist and are unique; that says nothing about what is between
    # them. A region emptied by moving its code elsewhere renders as a heading and
    # an empty code box — the silent-empty-tab failure this function exists to
    # prevent, arrived at by a different route than the missing-region one. Not
    # exercised in the tree today, but reachable by one edit.
    if bounds["end"].start() < bounds["start"].start():
        msg = (
            f"code_block({name!r}, section={section!r}): {relative} carries the "
            f"`[end:{section}]` marker before the `[start:{section}]` one, so the "
            "region delimits nothing and pymdownx.snippets emits an empty fence."
        )
        raise MacroError(msg)

    # Sliced between the marker *lines*, not between the matches: a marker sits
    # behind a comment leader (`// --8<-- [end:core]`), so slicing from match to
    # match leaves that leader inside the body and `"//".strip` is truthy. Lines
    # strictly between the two markers is also exactly what pymdownx extracts.
    opened = text.find("\n", bounds["start"].end())
    opened = len(text) if opened == -1 else opened + 1
    closed = text.rfind("\n", 0, bounds["end"].start())
    closed = 0 if closed == -1 else closed + 1
    if not text[opened:closed].strip():
        msg = (
            f"code_block({name!r}, section={section!r}): {relative} delimits that "
            "region but there is nothing inside it. An empty tab reads as 'this "
            "needs no code', which is a claim no example should make by accident — "
            "the same rule the whole-file check above applies."
        )
        raise MacroError(msg)

    return text


def _fence(text: str) -> str:
    """A backtick fence guaranteed to be longer than any fence inside `text`.

    Third silent failure, and the subtlest: the snippet is spliced in as raw
    text *before* the Markdown parser runs, so a source line that begins with
    three backticks closes the fence this macro opened. The rest of the file
    then renders as prose. `examples/rust/rastrigin.rs` is one edit away from
    this today — its `//!` header contains a fenced block, and it only survives
    because every line of it is prefixed with `//! `. Sizing the fence to the
    content removes the trap instead of relying on that.
    """
    longest = max(
        (len(run) for run in re.findall(r"^\s*(`{3,})", text, re.M)), default=0
    )
    return "`" * max(3, longest + 1)


def _tab(language: Language, relative: str, section: str | None, fence: str) -> str:
    """One `=== "Label"` block, its body indented into the tab."""
    target = relative if section is None else f"{relative}:{section}"
    include = f'--8<-- "{target}"'
    if language.fence is None:
        body = include
    else:
        body = f"{fence}{language.fence}\n{include}\n{fence}"
    indented = "\n".join(f"    {line}" if line else "" for line in body.splitlines())
    return f'=== "{language.label}"\n\n{indented}\n'


def _api_map() -> dict:
    """The link map, read and validated once per build."""
    global _map_cache  # noqa: PLW0603 - one build, one process, one map
    if _map_cache is None:
        _map_cache = _load_api_map()
    return _map_cache


def _load_api_map() -> dict:
    """Parse `API_LINKS`, or fail saying which part of it is unusable.

    Fails closed on every branch. The alternative — resolving what can be
    resolved and rendering the rest as plain code spans — would leave a page
    naming symbols nothing checks, which is the state the map exists to end.
    """
    if not API_LINKS.is_file():
        msg = (
f"docs/api_links.yml does not exist ({API_LINKS}). This map is generated; "
            f"run `{REGENERATE}` to recreate it. Documentation pages name API symbols, "
            "and this map supplies their links. Without it, links cannot be checked, "
            "so the macro reports an error instead of rendering an unchecked symbol."
        )
        raise MacroError(msg)

    loaded = yaml.safe_load(API_LINKS.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        msg = (
            f"docs/api_links.yml parsed as {type(loaded).__name__}, not a mapping. The "
            f"file is generated; run `{REGENERATE}` rather than repairing it by hand."
        )
        raise MacroError(msg)

    schema = loaded.get("schema")
    if schema != API_SCHEMA:
        msg = (
            f"docs/api_links.yml says `schema: {schema!r}`, but docs/_build/macros.py "
            f"expects schema {API_SCHEMA}. Regenerate the map with `{REGENERATE}`. "
            f"If it already says `{API_SCHEMA}`, update this resolver."
        )
        raise MacroError(msg)

    policy = loaded.get("policy")
    if not isinstance(policy, dict):
        msg = (
"docs/api_links.yml has no `policy:` mapping. It needs Rust-link URL templates "
            "and the published and unpublished crate lists. "
            f"Regenerate the map with `{REGENERATE}`."
        )
        raise MacroError(msg)
    missing = [key for key in POLICY_KEYS if key not in policy]
    if missing:
        msg = (
            f"docs/api_links.yml's `policy:` is missing {', '.join(missing)}. "
            "docs/_build/macros.py reads every key of it, so a partial policy would "
            f"resolve some links and not others: run `{REGENERATE}`."
        )
        raise MacroError(msg)

    for name in API_SECTIONS:
        if not isinstance(loaded.get(name), dict):
            msg = (
                f"docs/api_links.yml has no `{name}:` section. The map carries one "
                f"section per reference surface ({', '.join(API_SECTIONS)}) and a "
                "lookup searches all three, so a missing one turns every symbol it "
                f"held into a build failure: run `{REGENERATE}`."
            )
            raise MacroError(msg)

    return loaded


def _api_url(symbol: str, lang: str | None) -> str:
    """Resolve one symbol to the URL a page should link to."""
    api_map = _api_map()
    section, target = _lookup(api_map, symbol, lang)
    policy = api_map["policy"]
    if section == "rust":
        return _rust_url(policy, symbol, target)
    return _page_url(policy, symbol, target)


def _lookup(api_map: dict, symbol: str, lang: str | None) -> tuple[str, str]:
    """Find `symbol` in exactly one section, or say why it could not be.

    Returns the section it was found in and the raw target, because the two
    resolve differently: a `rust:` target is a path inside a rustdoc tree, a
    `python:`/`cli:` target is a page in this site.
    """
    if lang is not None and lang not in API_SECTIONS:
        msg = (
            f"api({symbol!r}, lang={lang!r}): docs/api_links.yml has the sections "
            f"{', '.join(API_SECTIONS)}. Omit `lang` to search all three."
        )
        raise MacroError(msg)

    searched = (lang,) if lang is not None else API_SECTIONS
    hits = [
        (name, api_map[name][symbol]) for name in searched if symbol in api_map[name]
    ]

    if len(hits) == 1:
        return hits[0]

    if not hits:
        known: set[str] = set()
        for name in API_SECTIONS:
            known.update(api_map[name])
        close = difflib.get_close_matches(symbol, sorted(known), n=CLOSE_MATCHES)
        # Drawn from every section, not just the searched one: a symbol looked up
        # under the wrong `lang=` is the second most common cause after a rename,
        # and it only shows up if the suggestions can cross sections.
        suggestion = (
            f" The closest of the map's {len(known)} keys, in any section: "
            f"{', '.join(close)}."
            if close
            else f" None of the map's {len(known)} keys resembles it, which usually "
            "means the spelling was guessed rather than renamed."
        )
        msg = (
            f"api({symbol!r}): no such symbol in docs/api_links.yml. Searched: "
            f"{', '.join(searched)}.{suggestion} The map is generated from the live API, "
            "so a symbol that is not in it does not exist: fix the name, or run "
            f"`{REGENERATE}` if the API itself changed."
        )
        raise MacroError(msg)

    matched = ", ".join(name for name, _ in hits)
    msg = (
        f"api({symbol!r}): ambiguous — docs/api_links.yml carries that exact key in "
        f"{matched}. Pass lang= (one of {', '.join(API_SECTIONS)}) to say which "
        "reference the page means. The language is deliberately not inferred from a "
        "symbol's punctuation: that the three surfaces spell names differently today "
        "is an accident, not a contract."
    )
    raise MacroError(msg)


def _rust_url(policy: dict, symbol: str, path: str) -> str:
    """The Rust-link rule, applied to one symbol.

    Published crate **and** released version -> docs.rs, where a Rust reader
    goes by reflex. Everything else -> this site's own `/api/rust/` for the
    version being built, which exists for every version precisely so the
    `publish = false` crates have a reference at all.

    Nothing is released today, so every link takes the second branch. That is an
    answer, and it is nowhere in this function: publishing `atune 0.1` changes
    which branch runs.

    Both branches compose a template with data from the map and nothing else —
    `site_base` for the self-hosted branch rather than the live `site_url`,
    because `mike` rewrites that value before the build and the version would then
    appear twice. A Rust link is the one section of the map that stays absolute,
    and it has to: `mkdocs build --strict` rejects a page-relative link into a
    tree that is assembled after the build, so `cargo dev check-api-links`
    verifies these against the real rustdoc tree instead of mkdocs verifying
    them.
    """
    # `or`, not a `get` default: an exported-but-empty variable is the case that
    # matters. `.github/workflows/docs.yml` sets `ATUNE_DOCS_VERSION` from a step
    # output, and a step that is skipped or renamed renders that expression as the
    # empty string rather than leaving the variable unset. `get(k, default)` then
    # returns `""`, which is not `unreleased_version`, so the *released* branch ran
    # and every published crate resolved to `https://docs.rs/atune//atune/…` — a
    # 404, on a build that also silently claimed a release exists.
    version = os.environ.get(policy["version_env"]) or policy["unreleased_version"]
    crate = path.split("/", 1)[0]
    published = crate in policy["published_crates"]
    if not published and crate not in policy["unpublished_crates"]:
        msg = (
            f"api({symbol!r}): docs/api_links.yml maps it into crate {crate!r} (from "
            f"the path {path!r}), which is on neither `policy.published_crates` nor "
            "`policy.unpublished_crates`. The generator reads both lists from the "
            "workspace manifests and refuses to emit a path outside them, so this can "
            f"only mean the map and this resolver disagree: run `{REGENERATE}`."
        )
        raise MacroError(msg)

    if published and version != policy["unreleased_version"]:
        return policy["rust_released"].format(crate=crate, version=version, path=path)
    return policy["rust_unreleased"].format(
        site_base=_check_site_base(policy),
        version=version,
        path=path,
    )


def _page_url(policy: dict, symbol: str, target: str) -> str:
    """A `<page>.md#<anchor>` target, emitted page-relative."""
    page, separator, anchor = target.partition("#")
    if not page or not separator or not anchor:
        msg = (
            f"api({symbol!r}): docs/api_links.yml maps it to {target!r}, which is not a "
            "`<page>.md#<anchor>` pair. The python and cli sections address pages "
            "inside this site and must carry an anchor, or mkdocs' own link validation "
            f"has nothing to check: run `{REGENERATE}`."
        )
        raise MacroError(msg)
    return policy["page_link"].format(
        relative=_relative_prefix(symbol),
        page=page,
        anchor=anchor,
    )


def _relative_prefix(symbol: str) -> str:
    """The run of `../` that reaches `docs/` from the page being rendered.

    Page-relative rather than absolute on purpose: `/atune/dev/api/python/…` is
    a string mkdocs never checks, while `../api/python.md#atune.Study` goes
    through `validation.links.not_found` and `validation.links.anchors`. That is
    what makes every Python and CLI link in the map validated on every build.
    """
    env = _plugin_env(f"api({symbol!r})")
    try:
        src_uri = env.page.file.src_uri
    except AttributeError:
        msg = (
            f"api({symbol!r}) was called with no page being rendered, so the `../` "
            "prefix from the page to docs/ cannot be computed. Every macro call in "
            "normal operation comes from a page; one from `define_env` or a "
            "`pre_macro` hook does not, and a guessed prefix would resolve from some "
            "pages and 404 from others."
        )
        raise MacroError(msg) from None
    # `src_uri` is the `docs/`-relative source path, always `/`-separated:
    # `index.md` -> ``, `concepts/storage.md` -> `../`.
    return "../" * src_uri.count("/")


def _check_site_base(policy: dict) -> str:
    """`policy.site_base`, cross-checked against the live `site_url`.

    **The base is policy data, not a live config read.** It used to be
    `env.conf["site_url"]`, and that was wrong in exactly one environment — the
    only one that matters. `mike` rewrites `site_url` to include the version
    before running `mkdocs build`, so `{site_url}{version}/api/rust/…` emitted the
    version twice and every self-hosted Rust link on the deployed site was a 404,
    while every local build was correct. The generator reads the base
    from `mkdocs.yml` once, at generation time; nothing here reads a value the
    deploy tool mutates.

    The live value is still worth one assertion. `mkdocs.yml`'s `site_url` is
    where the generator got the base, so the base must be a prefix of it — which
    holds with `mike` in the picture (`…/atune/` is a prefix of `…/atune/latest`,
    the value `mike` composes from `canonical_version`) and without it (a prefix
    of itself). A `site_url` edited without regenerating the map therefore fails
    the build instead of publishing a wrong host.

    **The prefix is compared at a path boundary, and that is the whole
    assertion.** A raw `startswith` after stripping slashes accepted every
    sibling name — `…/atune-internal/`, `…/atune-docs/`, `…/atunex/` all begin
    with `…/atune` — so the one edit this check exists to catch, renaming the
    repository and updating `site_url` without regenerating the map, passed it.
    Every self-hosted Rust link would then have been emitted against the old
    path, on a green build, and nothing downstream could see it:
    `cargo dev check-guide-links` parses a URL back to a file and never fetches,
    `lychee` runs `--offline`, and `--strict` does not validate external URLs.
    """
    base = policy.get("site_base")
    if not base:
        msg = (
            "docs/api_links.yml's `policy` carries no `site_base`, which is where the "
            "published site's address now lives. The map predates that "
            f"decision: run `{REGENERATE}`."
        )
        raise MacroError(msg)

    site_url = _plugin_env("a Rust API link").conf.get("site_url")
    if not site_url:
        msg = (
            "mkdocs.yml sets no `site_url`. docs/api_links.yml's `policy.site_base` is "
            "read from it when the map is generated, and every canonical URL, the "
            "sitemap and `mike`'s versioned paths come from it too. Restore it to "
            f"{base!r}."
        )
        raise MacroError(msg)
    # Both sides end in exactly one slash before the comparison, so the prefix can
    # only match whole path segments. Without that, `…/atune` is a prefix of
    # `…/atune-internal` and the check waves through a different site.
    if not _with_slash(site_url).startswith(_with_slash(base)):
        msg = (
            f"docs/api_links.yml's `policy.site_base` is {base!r}, but mkdocs.yml's "
            f"`site_url` is {site_url!r}, which is not it or a path below it. The "
            "generator reads the base from that key, so the two can only disagree if "
            f"`site_url` changed and the map was not regenerated: run `{REGENERATE}`. "
            "(A version segment added by `mike` is expected and passes this check — "
            "that is why it is a prefix test and not an equality test. A *sibling* "
            "name is not: renaming the repository changes the base, and the map has "
            "to be regenerated with it.)"
        )
        raise MacroError(msg)
    return _with_slash(base)


def _with_slash(url: str) -> str:
    """`url` with exactly one trailing slash, so a prefix test compares segments."""
    return url if url.endswith("/") else f"{url}/"


def _plugin_env(context: str):  # noqa: ANN202 - the plugin's own type, not importable
    """The plugin object `define_env` was handed, or a message saying it is absent."""
    if _env is None:
        msg = (
            f"{context}: docs/_build/macros.py has no plugin environment, so "
            "`define_env` never ran. mkdocs-macros calls it once per build; a caller "
            "that imports this module directly has to call it too, because `site_url` "
            "and the current page are only reachable through it."
        )
        raise MacroError(msg)
    return _env
