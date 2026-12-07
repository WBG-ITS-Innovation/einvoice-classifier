import subprocess

import pytest

from release.migration import (
    PUBLIC_REPOSITORY,
    Link,
    links_to,
    rewrite,
    source_repository,
    tracked_files,
)

OWNER, NAME = PUBLIC_REPOSITORY.split("/")
REPOSITORY = "https://github.com/" + PUBLIC_REPOSITORY
PAGES = f"https://{OWNER}.github.io/{NAME}/"


def test_both_the_repository_and_its_pages_site_are_found_and_nothing_else():
    text = (
        f"see {REPOSITORY}/blob/main/README.md\n"
        f"docs at {PAGES} and\n"
        f"[x]({REPOSITORY}-tools) is another repo\n"
        "mail technologyinnovationoffice@worldbankgroup.org\n"
        f"clone {REPOSITORY}.git\n"
    )
    assert links_to(PUBLIC_REPOSITORY, [("a.md", text)]) == [
        Link("a.md", 1, f"{REPOSITORY}/blob/main/README.md"),
        Link("a.md", 2, PAGES),
        Link("a.md", 5, f"{REPOSITORY}.git"),
    ]


def test_a_markdown_link_ends_at_its_closing_parenthesis():
    source = "someone/private-name"
    url = "https://github.com/" + source
    text = f"[README]({url}), the code\n"
    assert links_to(source, [("a.md", text)]) == [Link("a.md", 1, url)]


def test_no_tracked_file_links_to_the_private_source_repository():
    source = source_repository()
    if source is None:
        pytest.skip("the public release does not name its private source repository")
    leaks = links_to(source, tracked_files())
    assert leaks == [], (
        f"{source} is private, so a reader of the public tree cannot follow these; "
        f"point them at {PUBLIC_REPOSITORY}: "
        + ", ".join(f"{link.path}:{link.line}" for link in leaks)
    )


def test_rewrite_moves_repository_and_pages_links_and_leaves_others_alone(tmp_path):
    old = "someone/old-name"
    text = (
        f"clone https://github.com/{old}.git\n"
        f"[guides](https://github.com/{old}/tree/main/docs) and https://someone.github.io/old-name/\n"
        f"https://github.com/{old}-tools stays\n"
    )
    (tmp_path / "README.md").write_text(text, encoding="utf-8")
    for command in (["init", "-q"], ["add", "-A"]):
        subprocess.run(["git", "-C", str(tmp_path), *command], check=True)

    assert len(rewrite(old, tmp_path)) == 3

    owner, name = PUBLIC_REPOSITORY.split("/")
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == (
        f"clone https://github.com/{PUBLIC_REPOSITORY}.git\n"
        f"[guides](https://github.com/{PUBLIC_REPOSITORY}/tree/main/docs) and https://{owner}.github.io/{name}/\n"
        f"https://github.com/{old}-tools stays\n"
    )
