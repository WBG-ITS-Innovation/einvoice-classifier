# profiles/ - country packs

Everything one tax authority's deployment reads that is that country's text rather than this system's code.
The code directories hold no country data; a pack holds nothing but it.

## What a pack is

A pack is a directory with a `pack.yaml` naming its files, each path relative to the pack:

| Key | Required | Read by |
|---|---|---|
| `name` | yes | nothing yet; it identifies the pack to a reader |
| `taxonomy` | yes | `EINVOICE_TAXONOMY`'s fallback, so every command that loads or promotes a taxonomy, `labeling` and `training` defaults |
| `thresholds` | yes | `EINVOICE_POLICY`'s fallback, and the `training` defaults |
| `intake_rules` | no | `einvoice.intake.pack_intake_rules()`, so `labeling route` and tier-1 training's intake gate, which refuse a pack without one. The cascade still runs rules only when `--intake-rules`/`EINVOICE_INTAKE_RULES` names a file |
| `mojibake_vocabulary` | no | `preprocessor.canonical`, only when the canonical form repairs a word |
| `llm_prompt` | no | `profiles.pack.load_llm_prompt()`, for the LLM tier 3: a YAML file naming the category `excerpts` and the `rule` its prompt carries, each relative to the pack |
| `screen_patterns` | no | `labeling.screen`, through `profiles.pack.load_screen_patterns()`: the country's identifier formats (national id, taxpayer id, phone), tried in file order before the generic vin, email and bank-reference patterns, so a labelling run refuses a line carrying one |
| `former_names` | no | not a file: a mapping from a normalization name or the tier-1 cleaning id to the names it had before a rename, so artifacts the deployment built under an old name still load without the code naming it |

`EINVOICE_COUNTRY_PACK` selects the pack, `profiles/example` by default.
A relative path is read from the install directory, not the working directory, so a command run from anywhere finds the same pack; `/app` in the image.
`EINVOICE_TAXONOMY` and `EINVOICE_POLICY` still override one file when set, and `config show` reports the source of each as `environment` or `country pack`.

`profiles/pack.py` loads a pack and refuses, naming the file, a pack with no `pack.yaml`, an unknown or missing key, a named file that does not exist, or a path that leaves the pack.
A refusal stops every `einvoice` and `labeling` command before it parses its arguments, because each command's defaults are read from the pack.
Nothing reads the pack when a module is imported, so a broken pack is a refusal by name rather than an import traceback.
Defaults resolve to absolute paths, so `config show`, `--help` and a command's recorded arguments name `/app/profiles/example/...` rather than the old relative `taxonomy/v1.yaml`.

`profiles/example/` is the default, an invented pack: the taxonomy's 80 categories, an uncalibrated policy in `XTS` (the currency code reserved for testing), a few intake patterns, a short mojibake vocabulary, a placeholder LLM prompt in `prompt/` and the demonstration inputs.
It runs the whole system from a clean checkout and describes no real tax authority; a deployment replaces every file in it with its own.
A pack may also carry what only its own deployment reads: `fixtures/` (demonstration inputs, with their own guide), `guidelines/` (labelling guidelines, excerpts and decisions), `tests/`, and an `AGENTS.md` beside its data recording which artifacts and policy versions that deployment runs and how it got there.
The image copies the pack but not `fixtures/`, `guidelines/` or `tests/`: `.dockerignore` leaves them out for every pack, and compose mounts `EINVOICE_FIXTURES_DIR`, `profiles/example/fixtures` by default, at `/app/fixtures`.
That mount follows its own variable rather than the pack, because a pack need not ship fixtures and Docker creates a missing bind source as an empty directory rather than refusing it.
The files `llm_prompt.yaml` names sit in `prompt/`, outside `guidelines/`, so the image carries exactly the prompt the LLM tier sends and no other guideline.
`test_the_image_context_ships_the_llm_prompt_files_and_no_other_guideline` reads `.dockerignore` with Docker's last-match-wins rule for every pack in the tree, so pointing any pack's `llm_prompt.yaml` into `guidelines/` fails there rather than at the worker's first start.

## Every intake rule is pack data

One country's bank-statement template families were once regular expressions in the preprocessor, which a rules file could only map to a category, so one country's bank templates were code every other country shipped.
They are now the first patterns of that country's intake rules file, matched like every other pattern: `re.search` on the folded raw description, first match wins.
That is equivalent only because each family opens with a word no other opens with, so their order never decided a line; a family that overlaps another has to be ordered deliberately.
A file with the old `families` mapping is refused with how to rewrite it, and an intake result's `lineage` is the file's version alone.
A pack's own tests sit in `<pack>/tests/` with no `__init__.py`, so pytest imports them by a basename that must stay unique, and they leave the tree with the pack.

## The LLM prompt is pack data

`llm_prompt.yaml` names the category `excerpts` and the abstain `rule` the LLM tier 3 sends, each relative to the pack.
`load_llm_prompt` reads the files with the same readers the labelling run used (`einvoice.llm.prompt.load_descriptions` and `read_rule`, which `labeling` now imports), so a labelling run with the same files sends byte-for-byte the runtime's system block.
Changing either file changes the tier's `version`, which hashes the system block, and is a tier-3 swap with the cache invalidation that requires.
A category with no excerpt is shown by name alone.
A pack whose prompt was measured on gold records, in its own guide, which files were measured and which have changed since.

**`load_llm_prompt` refuses any excerpts file named `excerpts-invoice-*`.**
Those files are built from invoice lines, so they quote taxpayer text: they stay out of the image, and a prompt naming them would send that text to a hosted model on every request.
The refusal is by name because the name is the only thing marking such a file, and it fires before the file is read.

## The mojibake vocabulary is part of the canonical form's fingerprint

`canonical-v1` is a normalization name, and it is the labelling key, the tier-1 input and a cache-key fingerprint.
The pack's vocabulary decides how its repair step spells a garbled word, so its digest, taken over the sorted entries rather than the file's bytes, joins the canonical fingerprint: two packs with different vocabularies give the same name two fingerprints, their cache entries never cross, and an artifact built under one refuses to load under the other.
No code pins a file name or a checksum, so a pack names whatever file it likes in `pack.yaml`.
A pack with none is refused when the canonical form is selected - `get_normalization`, and `labeling`'s entry point, since its key is that form - rather than at the first garbled word of a long run, or silently by repairing nothing.
The vocabulary is read lazily, cached per file, so a pack that never selects the canonical form never needs one, loading the code does not fail for it, and a process that switches packs reads the new pack's file.
Editing the file is a normalization change and follows `preprocessor/AGENTS.md`.

## Adding a pack for another authority

Copy `profiles/example/` to a directory of the new authority's own, replace each file it names with that authority's, and set `EINVOICE_COUNTRY_PACK`.
Promoting its taxonomy is the one cache invalidation that runs itself; a model trained on another country's labels is a tier swap with the invalidation that requires.
