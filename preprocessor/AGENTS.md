# preprocessor/ - text normalization

The two pipelines and the canonical form.

## The runtime default

The cache key defaults to the conservative form.
Every runtime normalization, `conservative`, `aggressive` and `canonical-v1`, is a `NormalizationConfig` in `einvoice/normalize.py` built from the steps in `steps.py`, and that is where cache keys come from.
`pipeline.py` is not on that path: `cache_pipeline`, `classifier_pipeline` and their `normalize_for_*` wrappers are an older step sequence that only this package's tests call, and `Pipeline.apply_incremental` records each step's output, for reading where a step changes a text.
Do not read `cache_pipeline` as what the cache keys on.
A more aggressive configuration ships available and unselected, and a cache entry is keyed by the normalization's behaviour fingerprint as well as the normalized description, so a change of normalization starts fresh entries and never serves an old one. The fingerprint is computed from the probes, so a rule a probe does not exercise does not move it.

## `canonical.py` - the canonical form

`canonical.py` is what the `canonical-v1` normalization (`einvoice/normalize.py`) runs, and that one string is three keys at once: the cache key, the tier-1 input and the labelling group key (`labeling/`).
A pack may list former names for it under `former_names` in its `pack.yaml`; each resolves to it, so an artifact recorded under that name loads, and its fingerprint is computed without the vocabulary digest, as it was recorded.
The tier-1 cleaning id takes former names the same way, which keeps a deployment's old names out of the code.
**Every rule in `canonical.py` defines that key**, and so do `tier1_cleaning.clean_text`, which it calls, and the selected pack's mojibake vocabulary, the word counts its repair step chooses spellings by.
The vocabulary is pack data rather than code: its digest, taken over its sorted entries rather than its bytes, joins the canonical fingerprint, so two packs with different vocabularies give `canonical-v1` two fingerprints.
Their cache entries never cross, and an artifact built under one pack's vocabulary refuses to load under another's; editing a pack's vocabulary is the same kind of change, and needs that pack's canonical artifacts and labelling frame rebuilt.
A change to a rule, however small, changes keys under the same name. It requires, in the same change: bump `CANONICAL_PREPROCESSING_VERSION` and the normalization name (`canonical-v2`), rebuild every tier-1 bundle trained on the canonical form, rebuild the labelling frame, and optionally reclaim the old normalization's cache rows (the rename moves the fingerprint, so they are never read again).
`test_the_canonical_fingerprint_did_not_move` in `einvoice/tests/test_normalize.py` pins the config's fingerprint under the default pack and fails with that list; a deployment pack pins its own in its `tests/`. Its probes cover each kept rule; a new rule needs a probe that moves the fingerprint, or the pin cannot see a change to it.
**The cache relies on the same fingerprint for every normalization**, and the fingerprint sees only the probes and the vocabulary digest, so a rule edit no probe exercises would serve old entries under new rules. `test_a_rule_edit_moves_the_fingerprint_it_changes` pins a digest of every normalization source file and fails on any edit, naming the step: add a probe the edit changes, update the pinned fingerprint, then the digest.
`docs/runbooks/reference-data-changes.md`, under "Switching to the canonical normalization", is how to switch the runtime onto it.
