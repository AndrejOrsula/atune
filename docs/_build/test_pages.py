"""Pages identity, complete-version export, and publication permission contracts."""

from __future__ import annotations

import copy
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
PAGES = runpy.run_path(ROOT / "docs/_build/pages.py")
CONFIG = {
    "repo_url": "https://github.com/example/atune",
    "repo_name": "example/atune",
    "site_url": "https://example.github.io/atune/",
}
METADATA = {"build_type": "workflow", "html_url": CONFIG["site_url"]}


def test_identity_accepts_exact_repository_and_pages_url() -> None:
    PAGES["check_identity"](CONFIG, "example/atune", METADATA)


@pytest.mark.parametrize(
    ("target", "field", "value"),
    [
        ("config", "repo_url", "https://github.com/old/atune"),
        ("config", "repo_name", "old/atune"),
        ("config", "site_url", "https://example.github.io/atune-internal/"),
        ("config", "site_url", "http://example.github.io/atune/"),
        ("metadata", "build_type", "legacy"),
        ("metadata", "html_url", None),
    ],
)
def test_identity_rejects_mismatch(target: str, field: str, value: str | None) -> None:
    config, metadata = copy.deepcopy(CONFIG), copy.deepcopy(METADATA)
    (config if target == "config" else metadata)[field] = value
    with pytest.raises(ValueError):
        PAGES["check_identity"](config, "example/atune", metadata)


def test_site_config_loader_accepts_current_mkdocs_tags() -> None:
    config = yaml.load(
        (ROOT / "mkdocs.yml").read_text(encoding="utf-8"),
        Loader=PAGES["SiteConfigLoader"],
    )
    assert config["site_url"].startswith("https://")


def git(repository: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repository), *args], text=True, stderr=subprocess.PIPE
    ).strip()


def site_repository(tmp_path: Path) -> Path:
    repository = tmp_path / "repository"
    repository.mkdir()
    git(repository, "init", "--initial-branch=gh-pages")
    for path, contents in {
        "index.html": "root redirect",
        "versions.json": '[{"version":"dev","aliases":["latest"]},{"version":"0.1"}]',
        "latest/index.html": "alias redirect",
        "dev/index.html": "development",
        "0.1/index.html": "retained release",
    }.items():
        target = repository / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(contents, encoding="utf-8")
    commit_site(repository)
    return repository


def commit_site(repository: Path) -> None:
    git(repository, "add", ".")
    git(
        repository,
        "-c",
        "user.name=Pages test",
        "-c",
        "user.email=pages@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=/dev/null",
        "commit",
        "-m",
        "fixture",
    )


def test_export_retains_all_versions_and_binds_committed_bytes(tmp_path: Path) -> None:
    repository = site_repository(tmp_path)
    (repository / "dev/index.html").write_text("uncommitted", encoding="utf-8")
    destination = tmp_path / "export"
    commit = PAGES["export_tree"](repository, destination)
    assert commit == git(repository, "rev-parse", "gh-pages")
    assert (destination / "dev/index.html").read_text() == "development"
    assert (destination / "0.1/index.html").read_text() == "retained release"
    assert (destination / "latest/index.html").read_text() == "alias redirect"
    assert not (destination / ".git").exists()
    with pytest.raises(FileExistsError):
        PAGES["export_tree"](repository, destination)


def test_real_mike_redirect_aliases_export_all_versions(tmp_path: Path) -> None:
    repository = tmp_path / "mike"
    repository.mkdir()
    git(repository, "init", "--initial-branch=dev")
    (repository / "docs").mkdir()
    (repository / "docs/index.md").write_text("# First version\n", encoding="utf-8")
    (repository / "mkdocs.yml").write_text(
        "site_name: Pages smoke\nsite_url: https://example.github.io/atune/\n",
        encoding="utf-8",
    )
    commit_site(repository)
    environment = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Pages test",
        "GIT_AUTHOR_EMAIL": "pages@example.invalid",
        "GIT_COMMITTER_NAME": "Pages test",
        "GIT_COMMITTER_EMAIL": "pages@example.invalid",
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "commit.gpgsign",
        "GIT_CONFIG_VALUE_0": "false",
        "GIT_CONFIG_KEY_1": "core.hooksPath",
        "GIT_CONFIG_VALUE_1": "/dev/null",
    }
    for arguments in (
        ["deploy", "--alias-type", "redirect", "0.1", "latest"],
        ["deploy", "--alias-type", "redirect", "dev"],
        ["set-default", "latest"],
    ):
        result = subprocess.run(
            [sys.executable, "-c", "from mike.driver import main; main()", *arguments],
            cwd=repository,
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
    destination = tmp_path / "mike-export"
    PAGES["export_tree"](repository, destination)
    for name in ("0.1", "dev", "latest"):
        assert (destination / name / "index.html").is_file()
    assert "0.1" in (destination / "latest/index.html").read_text()
    assert "latest" in (destination / "index.html").read_text()


def test_export_adds_the_root_404_only_when_the_commit_has_none(tmp_path: Path) -> None:
    repository = site_repository(tmp_path)
    page = PAGES["not_found_page"]("https://example.github.io/atune/")
    assert 'var base = "/atune/";' in page
    assert 'href="/atune/"' in page
    assert "known.latest" in page, "redirect only to an alias that exists"
    PAGES["export_tree"](repository, tmp_path / "generated", page)
    assert (tmp_path / "generated/404.html").read_text() == page
    PAGES["export_tree"](repository, tmp_path / "plain")
    assert not (tmp_path / "plain/404.html").exists()
    (repository / "404.html").write_text("committed", encoding="utf-8")
    commit_site(repository)
    PAGES["export_tree"](repository, tmp_path / "committed", page)
    assert (tmp_path / "committed/404.html").read_text() == "committed"


def test_the_root_404_base_tolerates_a_missing_trailing_slash() -> None:
    assert 'var base = "/atune/";' in PAGES["not_found_page"](
        "https://example.github.io/atune"
    )
    assert 'var base = "/";' in PAGES["not_found_page"]("https://example.github.io")


@pytest.mark.parametrize("defect", ["symlink", "source", "missing-index"])
def test_export_rejects_unsafe_or_incomplete_tree(tmp_path: Path, defect: str) -> None:
    repository = site_repository(tmp_path)
    if defect == "symlink":
        (repository / "escape").symlink_to("../secret")
    elif defect == "source":
        (repository / "Cargo.toml").write_text("[workspace]", encoding="utf-8")
    else:
        (repository / "versions.json").unlink()
    commit_site(repository)
    destination = tmp_path / "export"
    with pytest.raises(ValueError):
        PAGES["export_tree"](repository, destination)
    assert not destination.exists()


def test_workflow_delivers_pages_with_scoped_permissions() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/docs.yml").read_text())
    deploy = workflow["jobs"]["deploy"]
    assert deploy["permissions"]["pages"] == "write"
    assert deploy["permissions"]["id-token"] == "write"
    assert deploy["environment"]["name"] == "github-pages"
    assert "github.event_name == 'push'" not in deploy["if"]
    assert "github.event.repository.default_branch" in deploy["if"]
    steps = deploy["steps"]
    actions = [step.get("uses", "").split("@")[0] for step in steps]
    assert actions.index("actions/upload-pages-artifact") < actions.index(
        "actions/deploy-pages"
    )
    names = [step.get("name", "") for step in steps]
    # The identity check's token must not carry the deploy job's write scopes.
    assert "verify Pages identity" not in names
    identity = workflow["jobs"]["pages-identity"]
    assert identity["permissions"] == {"contents": "read", "pages": "read"}
    assert identity["if"] == deploy["if"]
    assert "pages-identity" in deploy["needs"]
    assert "verify Pages identity" in [step.get("name") for step in identity["steps"]]
    assert names.index("mike deploy") < names.index("export complete versioned site")
    assert "--alias-type redirect" in steps[names.index("mike deploy")]["run"]
    assert workflow.get("permissions", {}).get("pages") != "write"
    assert workflow["jobs"]["build"].get("permissions", {}).get("pages") != "write"


def test_workflow_keeps_the_versioned_site_out_of_the_repository() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/docs.yml").read_text())
    steps = workflow["jobs"]["deploy"]["steps"]
    names = [step.get("name", "") for step in steps]
    scripts = "\n".join(step.get("run", "") for step in steps)
    # mike commits only to the job's local branch; nothing is pushed.
    assert "--push" not in scripts
    assert "git push" not in scripts
    assert "origin" not in scripts
    checkout = next(
        s for s in steps if s.get("uses", "").startswith("actions/checkout@")
    )
    assert checkout["with"]["persist-credentials"] is False
    restore = steps[names.index("restore the versioned site")]
    assert names.index("restore the versioned site") < names.index("mike deploy")
    assert "docs-site.bundle" in restore["run"]
    assert "git bundle verify" in restore["run"]
    assert "$2 != tag" in restore["run"]
    store = steps[names.index("store the versioned site with the release")]
    actions = [step.get("uses", "").split("@")[0] for step in steps]
    assert actions.index("actions/deploy-pages") < names.index(
        "store the versioned site with the release"
    )
    assert store["if"] == "github.event_name == 'release'"
    assert 'git bundle create "$SITE_BUNDLE" refs/heads/gh-pages' in store["run"]
    assert 'gh release upload "$TAG_NAME" "$SITE_BUNDLE"' in store["run"]
    assert store["env"]["SITE_BUNDLE"].endswith("/docs-site.bundle")
