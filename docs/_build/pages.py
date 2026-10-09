"""Fail-closed identity checks and immutable export for versioned GitHub Pages."""

from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import yaml


class SiteConfigLoader(yaml.SafeLoader):
    """Read configuration as data without executing MkDocs plugin tags."""


SiteConfigLoader.add_constructor(
    "!relative", lambda loader, node: loader.construct_scalar(node)
)


def check_identity(config: dict, repository: str, pages: dict) -> None:
    """Require the configured site to identify this repository's Pages site."""
    if config.get("repo_url") != f"https://github.com/{repository}":
        raise ValueError("mkdocs repo_url does not match the deploying repository")
    if config.get("repo_name") != repository:
        raise ValueError("mkdocs repo_name does not match the deploying repository")
    if pages.get("build_type") != "workflow":
        raise ValueError("GitHub Pages must use workflow publishing")
    site_url = config.get("site_url")
    if not isinstance(site_url, str) or not site_url.startswith("https://"):
        raise ValueError("mkdocs site_url must be an HTTPS URL")
    if site_url != pages.get("html_url"):
        raise ValueError("mkdocs site_url does not match the GitHub Pages URL")


#: The site root's `404.html`. GitHub Pages serves only the root one, and `mike`
#: writes none there (each version's own 404 is never served). A reader who drops
#: the version segment (`/atune/concepts/…`) is sent to `latest/` when a version
#: carries that alias; any other miss shows the page. Redirecting only when the
#: first segment is not a known version or alias, and only to an alias that
#: exists, cannot loop.
NOT_FOUND = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Page not found</title>
<script>
(function () {
  var base = __BASE__;
  var path = window.location.pathname;
  if (path.indexOf(base) !== 0) return;
  var rest = path.slice(base.length);
  var first = rest.split("/")[0];
  if (!first) return;
  fetch(base + "versions.json")
    .then(function (response) { return response.json(); })
    .then(function (versions) {
      var known = {};
      versions.forEach(function (entry) {
        known[entry.version] = true;
        (entry.aliases || []).forEach(function (alias) { known[alias] = true; });
      });
      if (!known[first] && known.latest) {
        window.location.replace(
          base + "latest/" + rest + window.location.search + window.location.hash);
      }
    })
    .catch(function () {});
})();
</script>
</head>
<body>
<h1>Page not found</h1>
<p>Nothing is published at this address. Start from the
<a href="__HREF__">documentation home</a>.</p>
</body>
</html>
"""


def not_found_page(site_url: str) -> str:
    """The root 404 for a site served at `site_url`."""
    base = urlparse(site_url).path or "/"
    if not base.endswith("/"):
        base += "/"
    return NOT_FOUND.replace("__BASE__", json.dumps(base)).replace(
        "__HREF__", html.escape(base, quote=True)
    )


def export_tree(
    repository: Path, destination: Path, not_found: str | None = None
) -> str:
    """Export one immutable gh-pages commit, rejecting links and source trees.

    `not_found`, when given, is written as the root `404.html` if the commit
    carries none; a committed root 404 always wins.
    """
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "gh-pages^{commit}"],
        cwd=repository,
        text=True,
    ).strip()
    entries = subprocess.check_output(["git", "ls-tree", "-rz", commit], cwd=repository)
    paths = set()
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        mode, kind, _ = metadata.split()
        path = raw_path.decode("utf-8")
        if mode not in (b"100644", b"100755") or kind != b"blob":
            raise ValueError(f"Pages tree contains a link or non-file: {path}")
        if any(part in ("", ".", "..", ".git", ".github") for part in path.split("/")):
            raise ValueError(f"unsafe Pages tree path: {path}")
        paths.add(path)
    if not {"index.html", "versions.json"}.issubset(paths):
        raise ValueError("Pages tree lacks the version index or root redirect")
    if "Cargo.toml" in paths or "mkdocs.yml" in paths:
        raise ValueError("refusing to export a source checkout as a Pages site")

    # A new destination prevents merging an older site or unrelated files into
    # the artifact. Every archive member is checked before anything is extracted.
    with tempfile.TemporaryFile() as archive:
        subprocess.run(
            ["git", "archive", "--format=tar", commit],
            cwd=repository,
            stdout=archive,
            check=True,
        )
        archive.seek(0)
        with tarfile.open(fileobj=archive, mode="r:") as contents:
            members = contents.getmembers()
            for member in members:
                path = Path(member.name)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"unsafe archive path: {member.name}")
                if not (member.isfile() or member.isdir()):
                    raise ValueError(f"non-file archive member: {member.name}")
            destination.mkdir(parents=True, exist_ok=False)
            # Avoid extractall's version-dependent link/filter behavior on the
            # supported Python 3.10 floor. Only checked regular files are copied.
            for member in members:
                target = destination / member.name
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                source = contents.extractfile(member)
                if source is None:
                    raise ValueError(f"missing archive file: {member.name}")
                with source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
    if not_found is not None and "404.html" not in paths:
        (destination / "404.html").write_text(not_found, encoding="utf-8")
    return commit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "export"))
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    config = yaml.load(
        (root / "mkdocs.yml").read_text(encoding="utf-8"), Loader=SiteConfigLoader
    )
    if args.command == "check":
        repository = os.environ["GITHUB_REPOSITORY"]
        metadata = subprocess.check_output(
            ["gh", "api", f"repos/{repository}/pages"], text=True
        )
        check_identity(config, repository, json.loads(metadata))
        print("Pages identity and workflow publishing verified")
    else:
        if args.destination is None:
            parser.error("export requires --destination")
        print(export_tree(root, args.destination, not_found_page(config["site_url"])))


if __name__ == "__main__":
    main()
