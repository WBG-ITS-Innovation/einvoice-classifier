# taxonomy/ - the label space

How the taxonomy is built from its source workbook, and the three conventions that govern it.

## The taxonomy

`taxonomy/` builds the classifier's label space. `schema.py` holds the `Category`/`Taxonomy` types, YAML loading, and a structural validator (duplicate ids, empty descriptions, unresolved or self-referential parents, parent cycles). `build_yaml.py` generates the artifact from a category spreadsheet supplied on the command line:

```bash
python -m taxonomy.build_yaml <workbook.xlsx>            # writes the selected pack's taxonomy file
python -m taxonomy.build_yaml <workbook.xlsx> --sheet X --output profiles/example/taxonomy/v2.yaml --version v2
```

**The source path is an argument, not a constant** - keep it that way. The sheet must supply a category code column and a category label column (`CODE_COLUMN` / `NAME_COLUMN` in `build_yaml.py`). Source workbooks are gitignored (`*.xlsx`), so they are never committed; each pack's `taxonomy/v1.yaml` is the committed artifact and is what everything downstream reads.

Three conventions worth knowing before editing the taxonomy:

- **Category ids are slugified labels** (`animales_vivos`), as the design specifies. The source workbook's own category code rides along as `source_code` for traceability. It is deliberately *not* the id: that column is a contiguous run, so it is positional, and inserting a category in a later revision would renumber it.
- **Segment / external-classification codes are deliberately not in the taxonomy.** They map a category to an external scheme, which is crosswalk data with its own table and validity windows. The rule: a category's own code in the source of record lives on the category; mappings to external systems would live in a crosswalk, and crosswalks are descoped by decision, so they live nowhere in this repository.
- **`description` is the official label, nothing more.** The include/exclude prose the design wants for human labelers and tier-3 prompt construction has to come from the taxonomy steward. Do not synthesise it, and do not have an LLM invent it.

To verify the committed YAML still matches its source, set `TAXONOMY_SOURCE_XLSX` to the workbook path and run the suite - two integration tests then check the loader and confirm `profiles/example/taxonomy/v1.yaml` is reproducible rather than hand-edited. They skip when the variable is unset, so the suite stays green in a fresh checkout.

The labeled seed corpus is tracker row 0b, owned by this repository's maintainer as of 2026-09-18, and built by `labeling/` from real invoice-line text rather than generated. Synthetic training data is still explicitly not wanted: that value in `reviewed_examples.source` means LLM-*generated* examples, and a machine-proposed label on a real description is a different provenance with its own value.

**`validate_taxonomy` checks neither `source_code` uniqueness nor its range, and downstream code keys on it.** `labeling/prompt.py` names categories to a model by `source_code` rather than by list position, precisely so that reordering this file cannot re-point an answer. That leaves two holes the loader does not close. Two categories sharing a code make an answer ambiguous, and the reader resolves it to whichever the dict comprehension kept last. A category coded 0 collides with the labeller's reserved abstain code and becomes permanently unanswerable, silently, because the abstain branch is checked first. Neither is reachable today - `v1.yaml` carries 80 unique codes from 1 to 80 - and `build_prompt` guards both locally. The repository-wide check belongs here, in the loader, and is not built.
