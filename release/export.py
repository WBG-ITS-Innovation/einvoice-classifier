from __future__ import annotations

import argparse
import io
import re
import subprocess
import sys
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
PRIVATE_LISTS = ("banned.txt", "exclude.txt", "private-pointers.txt")
EMAIL = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:com|org|net|edu|gov|int|[a-z]{2})\b"
)
ALLOWED_EMAIL_DOMAINS = (
    "worldbankgroup.org",
    "worldbank.org",
    "example.com",
    "example.org",
    "corp.com",
    "users.noreply.github.com",
)
LINK = re.compile(r"\]\(([^)\s]+)\)")
PRIVATE_START = "<!-- private -->"
PRIVATE_END = "<!-- /private -->"


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    reason: str


def read_patterns(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def release_list(name: str) -> list[str]:
    sources = [
        HERE / name,
        HERE / "private" / name,
        *sorted(HERE.parent.glob(f"profiles/*/release/{name}")),
    ]
    return [pattern for source in sources if source.is_file() for pattern in read_patterns(source)]


def require_private_lists() -> None:
    for name in PRIVATE_LISTS:
        path = HERE / "private" / name
        if not path.is_file() or not read_patterns(path):
            raise SystemExit(
                f"release/private/{name} is missing or empty, so the export cannot tell what must "
                "stay private; nothing was written. The public tree never carries release/private/: "
                "export from the source checkout, or write lists of your own there."
            )


def excluded(path: str, patterns: list[str]) -> bool:
    candidate = PurePosixPath(path)
    return any(candidate.full_match(pattern) for pattern in patterns)


def strip_private(text: str) -> str:
    kept: list[str] = []
    inside = False
    drop_blank = False
    for line in text.splitlines(keepends=True):
        marker = line.strip()
        if marker == PRIVATE_START:
            if inside:
                return text
            inside = True
        elif marker == PRIVATE_END:
            if not inside:
                return text
            inside = False
            drop_blank = not kept or not kept[-1].strip()
        elif not inside:
            if not (drop_blank and not marker):
                kept.append(line)
            drop_blank = False
    return text if inside else "".join(kept)


def _strip_markdown(out: Path, names: list[str]) -> None:
    for name in names:
        path = out / name
        if name.endswith(".md") and not path.is_symlink():
            text = path.read_text(encoding="utf-8")
            public = strip_private(text)
            if public != text:
                path.write_text(public, encoding="utf-8")


def export(root: Path, rev: str, out: Path, patterns: list[str]) -> list[str]:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    archive = subprocess.run(  # noqa: S603 - a fixed argv, no shell
        ["git", "-C", str(root), "archive", "--format=tar", rev],  # noqa: S607 - git from PATH
        check=True,
        capture_output=True,
    ).stdout
    kept = []
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar.getmembers():
            if member.isdir() or excluded(member.name, patterns):
                continue
            tar.extract(member, out, filter="data")
            kept.append(member.name)
    _strip_markdown(out, kept)
    return sorted(kept)


def _text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, IsADirectoryError):
        return None


def _broken_link(source: Path, target: str, out: Path) -> bool:
    if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
        return False
    relative = target.split("#", 1)[0].split("?", 1)[0]
    if not relative:
        return False
    resolved = (
        (out / relative.lstrip("/")) if relative.startswith("/") else (source.parent / relative)
    )
    return not resolved.exists()


def _markdown_findings(
    name: str, number: int, line: str, pointers: list[re.Pattern[str]]
) -> list[Finding]:
    found = [
        Finding(name, number, f"private pointer {rule.pattern!r}")
        for rule in pointers
        if rule.search(line)
    ]
    if line.strip() in (PRIVATE_START, PRIVATE_END):
        found.append(Finding(name, number, "unmatched private-block marker"))
    return found


def findings(
    out: Path, files: list[str], banned: list[str], pointers: Sequence[str] = ()
) -> list[Finding]:
    rules = [re.compile(pattern) for pattern in banned]
    pointer_rules = [re.compile(pattern) for pattern in pointers]
    found = []
    for name in files:
        path = out / name
        markdown = name.endswith(".md")
        if path.is_symlink():
            continue
        text = _text(path)
        if text is None:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            found += [
                Finding(name, number, f"banned marker {rule.pattern!r}")
                for rule in rules
                if rule.search(line)
            ]
            found += [
                Finding(name, number, f"email address {address!r}")
                for address in EMAIL.findall(line)
                if not address.lower().split("@", 1)[1].endswith(ALLOWED_EMAIL_DOMAINS)
            ]
            if markdown:
                found += _markdown_findings(name, number, line, pointer_rules)
                found += [
                    Finding(name, number, f"broken link {target!r}")
                    for target in LINK.findall(line)
                    if _broken_link(path, target, out)
                ]
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m release.export",
        description="Write the public release tree of one committed revision: every tracked file except those "
        "release/exclude.txt, release/private/exclude.txt and each pack's release/exclude.txt name, then refuse the tree if a banned marker, an unlisted email address, "
        "a broken relative Markdown link, a private pointer or an unmatched private-block marker remains. "
        "Markdown loses every block between <!-- private --> and <!-- /private --> lines. "
        "Nothing is written unless every list in release/private/, which is never published, is there.",
    )
    parser.add_argument(
        "--out", required=True, help="an empty or missing directory to write the tree into"
    )
    parser.add_argument("--rev", default="HEAD", help="the committed revision to export")
    parser.add_argument("--root", default=str(HERE.parent))
    args = parser.parse_args(argv)
    require_private_lists()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = export(Path(args.root), args.rev, out, release_list("exclude.txt"))
    problems = findings(
        out, files, release_list("banned.txt"), release_list("private-pointers.txt")
    )
    for problem in problems:
        print(f"{problem.path}:{problem.line}: {problem.reason}", file=sys.stderr)
    print(f"exported {len(files)} files to {out}; {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
