import re
import subprocess
from pathlib import Path, PurePosixPath

import yaml

from release.export import excluded, release_list
from release.migration import PUBLIC_REPOSITORY

ROOT = Path(__file__).resolve().parents[2]
OWNER, NAME = PUBLIC_REPOSITORY.split("/")
SITE = f"https://{OWNER.lower()}.github.io/{NAME}/"
LICENSE_PARAGRAPH = (
    "This project is licensed under the MIT License together with the [World Bank IGO Rider](WB-IGO-RIDER.md). "
    "The Rider is purely procedural: it reserves all privileges and immunities enjoyed by the World Bank, "
    "without adding restrictions to the MIT permissions. "
    "Please review both files before using, distributing or contributing."
)
_LINK = re.compile(r"\]\(([^)\s]+)\)")
_EXTERNAL = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|#)", re.IGNORECASE)


def _published_pages() -> set[PurePosixPath]:
    config = yaml.safe_load((ROOT / "docs/_config.yml").read_text(encoding="utf-8"))
    off_site = {PurePosixPath("docs") / entry for entry in config.get("exclude", [])}
    tracked = subprocess.run(
        ["git", "ls-files", "docs"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    private = release_list("exclude.txt")
    pages = {
        PurePosixPath(path)
        for path in tracked
        if path.endswith(".md") and not excluded(path, private)
    }
    return {
        page
        for page in pages
        if not any(page == entry or entry in page.parents for entry in off_site)
    }


def _resolve(page: PurePosixPath, target: str) -> PurePosixPath:
    parts: list[str] = []
    for part in (page.parent / target.split("#", 1)[0]).parts:
        if part == "..":
            if parts:
                parts.pop()
            else:
                parts.append(part)
        elif part != ".":
            parts.append(part)
    return PurePosixPath(*parts)


def test_every_relative_link_on_the_docs_site_reaches_a_page_the_site_publishes():
    pages = _published_pages()
    assert PurePosixPath("docs/index.md") in pages
    broken = [
        f"{page}: {target}"
        for page in sorted(pages)
        for target in _LINK.findall((ROOT / page).read_text(encoding="utf-8"))
        if not _EXTERNAL.match(target) and _resolve(page, target) not in pages
    ]
    assert broken == [], (
        "the docs site publishes only docs/ minus what docs/_config.yml excludes, so link anything "
        "else as an absolute link to the repository"
    )


def test_the_readme_and_the_citation_link_the_docs_site():
    assert SITE in (ROOT / "README.md").read_text(encoding="utf-8")
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    assert citation["url"] == SITE
    assert citation["repository-code"] == f"https://github.com/{PUBLIC_REPOSITORY}"


def test_the_readme_ends_with_the_catalogs_license_paragraph():
    readme = (ROOT / "README.md").read_text(encoding="utf-8").rstrip()
    assert readme.endswith(LICENSE_PARAGRAPH)
