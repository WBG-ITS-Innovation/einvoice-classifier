import re
import subprocess
from pathlib import Path

import pytest

from release.export import excluded, release_list

ROOT = Path(__file__).resolve().parents[2]
MARKERS = [re.compile(p) for p in release_list("banned.txt") if p.startswith("(?i)")]
EXCLUDED = release_list("exclude.txt")


def _published_files():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    return [
        p
        for p in out.stdout.split("\n")
        if p and not excluded(p, EXCLUDED) and not (ROOT / p).is_symlink()
    ]


def test_the_country_markers_are_the_banned_list_the_export_refuses():
    if not MARKERS:
        pytest.skip("this tree carries no deployment pack, so no country markers to refuse")
    assert len(MARKERS) >= 10
    capital = " ".join(("Santo", "Domingo"))
    assert any(m.search(f"Ciudad de {capital}") for m in MARKERS)


def test_no_published_file_names_the_country_its_authority_or_its_identifiers():
    found = []
    for path in _published_files():
        try:
            text = (ROOT / path).read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
        found += [
            f"{path}:{n}: {m.pattern}"
            for n, line in enumerate([path, *text.split("\n")])
            for m in MARKERS
            if m.search(line)
        ]
    assert not found, (
        "a published file names the country, its authority, an identifier or a law; "
        "move country data into its pack under an excluded path, or reword:\n"
        + "\n".join(found[:40])
    )
