# release/ - the public open-source tree

`release.export` writes the public tree from one committed revision of a source repository, and refuses it when anything that must stay private is left in it.

## Cutting a release

```bash
python -m release.export --out /tmp/public-tree
cd /tmp/public-tree
git init -q && git add -A
python -m pytest -q
```

The `git add` is not optional: the comment and authority-name guards list files with `git ls-files`, so outside a repository they fail, and against an empty index they pass having checked nothing.

`release.export` writes every file `git archive` holds for the revision (`--rev`, default `HEAD`), so uncommitted work never reaches it, except the paths the `exclude.txt` lists name.
It then refuses the tree, with a non-zero exit and one line per problem, if any file, this directory's own included, still holds a marker a `banned.txt` lists, an email address outside the allowed domains, or a relative Markdown link to a file the tree no longer has.
The test suite has to pass inside the exported tree too, since an excluded file a test reads fails there and nowhere else.

## The lists that are never published

A list of what must stay private publishes it, if the list itself is published.
So each list is read from three places: this directory, for generic patterns anyone may read; `release/private/`, for the values and internal names that must not appear even as a pattern; and each pack's `release/` directory, for what would name its country.
`exclude.txt` here holds one line, which keeps `release/private/` out.
The export refuses to start, and writes nothing, when `banned.txt`, `exclude.txt` or `private-pointers.txt` is missing from `release/private/` or empty, since a check with nothing to look for passes.
The public tree therefore cannot be exported from as it stands: a fork that publishes a tree of its own writes its own three lists there first.

**A value that identifies something real goes in `release/private/banned.txt`, never in `banned.txt`, a test or an example.**
The export scans its own directory like any other, so a private marker copied into the tooling, or a private list the exclusion stops covering, is refused by its own pattern.
Tests use invented markers, and a test never splits a real one into pieces to get it past the check.

## Private blocks in Markdown

A Markdown file can hold text for the source repository's own contributors alone, between a line `<!-- private -->` and a line `<!-- /private -->`.
The export drops each such block with its marker lines, and the blank line after it when one is left doubled, so the public copy reads as if the block had never been there.
A marker that is unmatched, or a block opened inside another, leaves the whole file as it was and is reported, so a typo publishes nothing it was meant to hide and fails the export instead.
`release/private/private-pointers.txt` lists, as patterns, what the public copy of a Markdown file must not point at; the export refuses any match left after stripping, `release/AGENTS.md` included.
`test_every_tracked_markdown_file_strips_to_a_public_copy_with_no_private_pointer` runs the same check in the source repository, so a pointer added outside a block fails there before an export is cut.
A marker line must stand alone; a block cannot sit inside a table, since a comment line between rows breaks the table in the source copy.

## Nothing names a country

A deployment pack keeps itself out of the public tree by listing its own directory in `<pack>/release/exclude.txt`, which `release.export` reads beside the lists here.
Its `release/banned.txt` holds the markers that identify its authority, agencies, identifiers, currency and laws, as case-insensitive patterns; the export refuses them beside the generic and private ones, and `einvoice/tests/test_no_authority_name.py` refuses them in every tracked file outside the excluded paths, so a regression fails before an export is cut.
Neither the pack nor the list of what would name its country is published, so in the public tree that test has nothing to refuse and says so.
The few code-level traces of a former name, such as the landing table's name in the migrations that created and renamed it, name no country; the former names of a deployment's artifacts are its pack's `former_names`, not code.

**Taxpayer text never enters a committed file, including tests.**
Before this tree was first published, every quoted string in it was matched against the full invoice corpus, and every line carrying a person, an identifier or one taxpayer's transaction was replaced by a synthetic line of the same shape.
A new test or example needs an invented line from the start, built to exercise the same rule.
No `banned.txt` can catch a pasted invoice line, only the markers that usually travel with one.

**`/data/` in `.gitignore` keeps private data out whatever a file's extension.**
Source extracts and corpora sit under `data/` in a working checkout, and a corpus is mostly `.jsonl` and `.json`, which no extension rule covers.
A checkout whose own `.git/info/exclude` ignores `data/` shows a clean `git status` while a fresh clone would offer every corpus file to `git add -A`, so `test_export.py` checks the tracked rule in a new repository.

**A fingerprint probe can be replaced without moving the fingerprint when the normalization discards what changed.**
`canonical-v1`'s probes carried a plate, two VINs and an affiliate number; the canonical form drops all of them, so same-shape synthetic probes produce byte-identical outputs and `CANONICAL_FINGERPRINT` did not move, leaving every artifact built on it loadable.
Only `RULE_SOURCES_DIGEST` moved, which is that guard doing its job on a behaviour-neutral edit.

## The docs site

The repository's GitHub Pages site, `https://wbg-its-innovation.github.io/einvoice-classifier/`, is built from `docs/` on `main` by `docs/_config.yml`, and is the web documentation for a non-technical reader that `README.md` and `CITATION.cff` link.
It publishes `docs/index.md` and `docs/architecture.md` and nothing else, so a link from either to anything else in the tree is an absolute link to the repository: a relative one works when the page is read on GitHub and breaks on the site.
`einvoice/tests/test_docs_site.py` refuses such a link, and holds the README and the citation file to the site's address and the README to the license paragraph the World Bank's code catalog asks it to end with.

