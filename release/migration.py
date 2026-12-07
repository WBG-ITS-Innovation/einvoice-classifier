from __future__ import annotations

import argparse
import re
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCE_FILE = Path(__file__).resolve().parent / "private" / "source-repository.txt"
PUBLIC_REPOSITORY = "WBG-ITS-Innovation/einvoice-classifier"


@dataclass(frozen=True)
class Link:
    path: str
    line: int
    url: str


def _url_pattern(repository: str) -> re.Pattern[str]:
    owner, name = repository.split("/")
    return re.compile(
        rf"https?://(?:github\.com/{re.escape(owner)}/{re.escape(name)}"
        rf"|{re.escape(owner)}\.github\.io/{re.escape(name)})(?![\w-])[^\s)\"'>]*",
        re.IGNORECASE,
    )


def source_repository() -> str | None:
    if not SOURCE_FILE.is_file():
        return None
    return SOURCE_FILE.read_text(encoding="utf-8").strip() or None


def links_to(repository: str, files: Iterable[tuple[str, str]]) -> list[Link]:
    pattern = _url_pattern(repository)
    found: list[Link] = []
    for path, text in files:
        for number, line in enumerate(text.splitlines(), start=1):
            found.extend(Link(path, number, match.group(0)) for match in pattern.finditer(line))
    return found


def tracked_files(root: Path = ROOT) -> list[tuple[str, str]]:
    result = subprocess.run(
        ["git", "ls-files"],  # noqa: S607 - git from PATH
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    files = []
    for path in result.stdout.splitlines():
        if (root / path).is_symlink():
            continue
        try:
            files.append((path, (root / path).read_text(encoding="utf-8")))
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
    return files


def rewrite(old: str, root: Path = ROOT) -> list[Link]:
    owner, name = old.split("/")
    new_owner, new_name = PUBLIC_REPOSITORY.split("/")
    replacements = {
        f"github.com/{owner}/{name}": f"github.com/{new_owner}/{new_name}",
        f"{owner}.github.io/{name}": f"{new_owner}.github.io/{new_name}",
    }
    pattern = _url_pattern(old)
    moved = links_to(old, tracked_files(root))
    for path in sorted({link.path for link in moved}):
        target = root / path
        text = target.read_text(encoding="utf-8")

        def move(match: re.Match[str]) -> str:
            url = match.group(0)
            for before, after in replacements.items():
                url = re.sub(re.escape(before), after, url, count=1, flags=re.IGNORECASE)
            return url

        target.write_text(pattern.sub(move, text), encoding="utf-8")
    return moved


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m release.migration",
        description=(
            "List every tracked link to the private source repository release/private/source-repository.txt "
            "names, which no file may hold, or with --rewrite move every link to a repository the code "
            f"has left onto PUBLIC_REPOSITORY, {PUBLIC_REPOSITORY}."
        ),
    )
    parser.add_argument(
        "--rewrite",
        metavar="OWNER/NAME",
        help="the repository the links name today; each becomes a link to PUBLIC_REPOSITORY",
    )
    args = parser.parse_args(argv)
    if args.rewrite:
        moved = rewrite(args.rewrite)
        print(f"rewrote {len(moved)} link(s) from {args.rewrite} to {PUBLIC_REPOSITORY}")
        for link in moved:
            print(f"  {link.path}:{link.line} {link.url}")
    source = source_repository()
    if source is None:
        print("no source repository is named here, so there is nothing to refuse")
        return 0
    leaks = links_to(source, tracked_files())
    print(f"{len(leaks)} link(s) to the private {source}:")
    for link in leaks:
        print(f"  {link.path}:{link.line} {link.url}")
    return 1 if leaks else 0


if __name__ == "__main__":
    raise SystemExit(main())
