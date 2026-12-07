# labeling/ - turning the unlabeled consumption corpus into a labeled one

Turns the unlabeled consumption corpus, a CSV of distinct invoice lines under `data/`, into a labeled training corpus: a labelling key per row, rules that resolve what a rule can resolve, near-duplicate groups for split integrity, and a labeller port the Bedrock backend implements.
A deployment keeps the record of the commands that built its corpus and gold set, and of its labelling loops, in its own pack's guide.
This file is the reasoning behind the stages, each stated once with the measurement that earns it.

## One corpus directory, in the main checkout

Derived corpus files live in `EINVOICE_CORPUS_DIR`, else `data/corpus/` of the main checkout (`python -m labeling corpus-dir`).
It is found by `--git-common-dir`, since `--show-toplevel` names a worktree, which would grow a second corpus that dies with it.

`python -m labeling` runs `labeling/cli/`: `parser`, `commands` (`HANDLERS`, `main`), `common`, and the handlers in `corpus`, `gold`, `guidelines`, `bedrock`, `foundry` and `draw`, with `live` the run both live commands share.
A test patches the module that reads a name, never the package, which re-exports no seam.

## The labelling key is the runtime canonical form

`labeling/normalize.py`'s `LABELING` is `einvoice.normalize.CANONICAL` (`canonical-v1`), the same function the cascade can key its cache by and tier 1 is trained on.
A gold or machine label attaches to the key it was drawn under, and an answer is served by the cascade's key, so a labelling key computed any other way would attach labels to keys the runtime never looks up.
That makes a change to the labelling key the governed act a cache-key change already is: it moves every key in the frame, the strata, the draws and the gold set, and is followed by a frame rebuild rather than patched over.

The canonical form differs from the configuration the frame was first built under (`AGGRESSIVE` plus reference-code stripping) in ways a rule or a stage could have leaned on:
accents are stripped and `ñ` becomes `nn`, but stopwords and month names are kept; standalone numbers, a bare `x` and digit runs of four or more are dropped, while a code with letters and digits in one token (`h90012345`, `e310000012345`) is kept; and units are written in one spelling.
It does no routing: a template line keeps whatever text its stages leave, and a letterless line keys to the empty string.
Keying keeps more distinct keys as a result - 288,019 against 246,670 under the old configuration on the same 505,491-row uniform sample (1.17x) - mostly reference-coded administrative lines that the template families below resolve before they reach a labeller.
No stage after `route` reads a key's text: groups, strata, allocation, draws, slices, the gold pool and the corpus writer treat a key as an opaque identifier, and a 50,000-record run on the new key went through every deterministic stage from `key` to `slices`, scoring and `stratify` included.

`labeling lines` writes each representative as one CRLF-terminated record, because `training.tier1.score_corpus` reads that file with the corpus's own CRLF-only reader.
A representative may hold a bare line feed or a lone carriage return - 82,428 corpus items do - and it is scored as stored, so `stratify`'s row-by-row description check still lines up; only a representative containing CRLF is refused.

## Rules run before models, and every routed row names its rule

The corpus is dominated by templates - one shape, `Comision Afiliados <account> Fecha:<date>`, accounts for 1.75 million raw lines.
A regex answers those exactly, reproducibly and reviewably, where a model asked the same question is none of those.
Routing runs in four steps, the first match winning:

1. **The template families**, the first patterns of the intake rules file, as `Outcome.RESOLVED` with the category it names (read through `einvoice.intake`, the selected pack's intake rules file, and via `labeling route --intake-rules`).
   They are matched on the raw representative, because their patterns are written against the text as it arrives - a template can be recognised by a statute number or other digits the canonical key no longer carries.
   The rule recorded is `intake-<family>`.
   One reader of one file means a template the labelling pipeline resolves and one the cascade serves cannot disagree, and moving a family to another category is an edit to the rules file, not to this package.
2. **The intake patterns** in the same file, on the same raw representative, in file order: a category as `Outcome.RESOLVED`, or an out-of-scope reason as `Outcome.OUT_OF_SCOPE`.
   The rule recorded is `intake-<pattern>`, and the cascade answers the same line the same way before its cache.
3. **The empty key**, `empty-after-normalization`, out of scope: a letterless line, which the cascade answers as unclassifiable.
4. **`labeling/routing.py`'s `RULES`**, on the canonical key: `credit-note`, `early-payment-discount` and `code-only`, all out of scope.

Whatever none of them decides reaches a labeller; every routed row names the rule that fired.

**Every out-of-scope row carries a reason**, the two the gold sheet's decisions name: `not_goods_or_services` for the empty key and every `RULES` row, and for an intake pattern whichever of `not_goods_or_services` and `insufficient_information` (a reference naming a person and not what was bought, say) the pattern states.

A key holds many raw rows and only its representative is matched against the families and patterns, so a key whose rows disagree follows its representative.
On a 505,491-row sample that was 2 keys and 2 rows for the families.

### `code-only`: a key that is nothing but codes

The canonical form keeps a letters-and-digits token as a possible SKU, so a bare reference (`v00130800001234`) keys to itself; these made the frame's two largest groups.
`code-only`, last in `RULES`, routes out a key whose every token **carries a digit and no run of five or more letters**: any-digit took words fused to a number (`2488grill`), and four letters stays a code for container prefixes (`msku7654321`).
**A unit word and a token without digits are words**, so `wd40 oz`, `caja` and `r ca957` reach a labeller.
On a 15.1M-row consumption corpus it took 3.89% of raw rows, and 58,056 of the 88,788 frame keys in groups of 1,000+; the 11 such groups left each keep a word.

**Per-rule shares undercount whichever rule is listed later.**
`RULES` is matched in order and the first hit wins, so a key two patterns would both match is attributed to whichever comes first in the tuple.
Every rule in `RULES` shares the `OUT_OF_SCOPE` outcome, and the template families run before any of them, so only the recorded rule name shifts on such an overlap, never the routing decision (the intake patterns differ: their file order decides the outcome, because two patterns can answer different categories).
Totals - the resolved/out-of-scope/pass-through split, the empty-key share - are exact.
A per-rule breakdown is not, and any rule reordering should be read as changing that breakdown rather than the underlying decision.

**A pattern matches singular and plural alike**: `\bintereses?\b` matched `intereses` and never `interes`, and four more rules once had the same gap at material volume.
A short trigger word collides with product names (`isr` named a router as often as a tax), so a trigger word is read on the probe sample before it is trusted.

## A rule probe measures a candidate pattern before it is trusted

`labeling/rule_probe.py`'s `probe_pattern`, run through `labeling rule-probe --routed routed.jsonl --pattern ...`, counts a candidate pattern's keys and raw rows over pass-through rows only, and samples the 15 heaviest keys by raw count plus 20 more drawn at random, so no single template dominates the read.
**The adoption standard: a pattern is adopted only when its own sample, read in full, gives the wrong outcome at under about one in ten.**
A wrong outcome is judged by what the line bought: a real good or a different service given the pattern's category, or a purchase routed out of scope.
An intake pattern is read through `labeling rule-sample --routed routed.jsonl --rule intake-<name>`, the 15 heaviest keys it caught and 85 at random, and every false match found becomes a `LEAVES` case in the pack's own intake tests (`<pack>/tests/`), seen to fail before the pattern is narrowed.
Reading the sample is not optional and not delegable to the raw-row count - five of ten candidates once measured carried clean majority volume and still failed, because a short abbreviation collides with ordinary product text in the tail the sample is built to surface.
**A rejected candidate is worth narrowing before it is abandoned**: three of the four rejected-as-tested patterns were rescued by restricting them to the clean template shapes their own samples had already shown, then re-probed and re-read in full.

## A label is never propagated across a near-duplicate group

Propagating a leader's label to every member of its near-duplicate group, measured against gold labels on the tier-2 index's 30,129 labeled examples, mislabels 5.04% of items at cosine 0.90 in exchange for 1.14x fewer labelling decisions.
The cause is structural rather than noisy data: in Spanish product text the category lives in the head noun, and the modifiers dominate the string.
`bulto para laptop` (luggage) and `laptop core i5 15 pulgadas` (IT equipment) sit close in embedding space and belong to different categories.
Flavour variation, the case actually worth collapsing, varies the modifier and holds the head noun fixed, and embeddings do not reliably tell the two directions apart.
So `labeling/cluster.py`'s `group` and `group_reference` are never a labelling shortcut.
Nothing in this package calls a group id anything but a stratification key.

## Groups exist for split integrity, training balance and the sampling frame

Three uses, none of them labelling:

- **Split integrity.** Two near-duplicates on either side of a train/test boundary measure memorization the same way two identical descriptions do, less visibly.
  This repository has paid for the unguarded version once already: the tier-1 held-out split is not reproducible, and rebuilding the corpus leaked training rows and inflated accuracy to 0.7061.
  Every split downstream of this package is built to be group-aware for exactly that reason.
- **Training balance.** A near-duplicate group of thousands of flavour variants would otherwise dominate a sample with near-identical rows.
  `labeling/sample.py`'s `stratified` draws at most one item per group before any group gives up a second.
- **The sampling frame.** `stratified`'s draw operates over groups rather than raw keys, so the tail sample actually spans the corpus's diversity instead of whichever cluster happens to have the most singleton-looking members.
  `partition` does not: it sorts keys on `(-raw_count, key)` and slices, with no groups parameter at all, so the heaviest keys land in the head and everything else in the tail regardless of which near-duplicate group a key belongs to.
  A group can therefore split across the head/tail boundary - one member exhaustively labelled in the head, another only reachable through the tail's stratified draw - and only `stratified`'s own draw is what keeps a group from being over-represented once it lands in the tail.
- **Learning-curve slices.** `labeling/slices.py`'s `nested_slices` builds each curve point as a prefix of the next.
  `check_group_disjoint` refuses, naming the first key with no group, before checking anything - a key silently skipped would turn disjointness into a false pass - and `labeling slices` refuses `--sizes` unless strictly ascending.

Group membership depends on the order rows arrive in - a caller needing stable groups across runs must pin a deterministic input order.
That is why `subsample` always writes its pool sorted by key.

**A warmed-up device benchmark answers a question a one-shot caller never asks.** Timing the grouping's torch path on Apple MPS after a throwaway warm-up call showed it competitive with plain numpy at 20,000 to 40,000 rows. In a fresh process, which is the shape every real invocation takes since the corpus is grouped once per run, MPS took 1.0 to 1.4s regardless of row count, all of it device-context initialization the warmed run had already paid and hidden. Benchmark a device path the way its caller will call it.

## The prompt always carries the whole taxonomy, never a retrieved shortlist

The full 80-category taxonomy is always in the prompt, because recall@10 of retrieval over the tier-2 index, measured on that index's own holdout, is 78.3%.
A labeller shown only the top-k retrieved candidates cannot do better than recall@k, and narrowing to 10 candidates would cap correctness at 78% before the labeller made a single mistake of its own.
Presenting the full taxonomy and prompt-caching it costs almost nothing next to that ceiling.
`LabelRequest.examples` can still carry few-shot examples into the prompt as evidence, but since the `label` command and its retriever were removed nothing here fills it, so every run is zero-shot.

## Category prose is the taxonomy steward's, and is never synthesised into the taxonomy

All 80 categories in the shipped taxonomy carry a `description` byte-identical to `name` - there is no inclusion or exclusion prose anywhere in this repository.
The prompt renders category names alone rather than manufacturing definitions to fill the gap; what carries the boundaries instead is the guideline excerpts and rules a run passes in.
It lives in `einvoice/llm/prompt.py` with its parser, so the LLM tier 3 sends the prompt gold measured; `labeling/prompt.py` adapts it to `LabelRequest`s.
A definition invented to make a labeller work becomes the de facto taxonomy without anyone deciding it should; the LLM tier 3 reads the excerpts the country pack names, never prose of its own.
This is a real cost, measured rather than assumed.
It is exactly what the gold-set agreement figures capture, since a labeller guessing at a category's boundary from its name alone will disagree with the gold set more often on categories whose name alone is ambiguous.

**Guidelines are the one exception, and still invent nothing.** `labeling/guidelines.py`'s `render_guidelines` defines each category from the UNSPSC classes and commodities the steward's crosswalk workbook already assigned it, never new prose.
Files live under `<pack>/guidelines/` (`v0.md`, `decisions.md`, `excerpts-*.yaml`), never in `taxonomy/`, each stamped `# Guia de anotacion - version: vN` from `--version`. `decisions.md` is hand-maintained and appended verbatim to every later render, so a rule is learned once.
Excerpts take one name per class in turn, most-bought first in the procurement corpus (`excerpts-v2-*.yaml`), or at random with no purchase data; `excerpts-v1.yaml`'s flat sample read like a catalogue, `excerpts-v0.yaml`'s lowest-numbered classes made medical equipment veterinary.

## Constrained JSON output replaced the numbered-line format, because parse failures were measuring the format, not the model

An earlier benchmark's every parse failure was a batch-shape error, wrong-count numbered `<item>:<code>` lines, at 0/27/40/76% for `gemma3:12b`/`llama3.1:8b`/`mistral-nemo:12b`/`qwen2.5:14b` - eliminating three of four candidates before any was scored on accuracy.
The prompt asks for a JSON object of exactly `expected` `{item, code}` entries, and `parse_answers` refuses any other count, so a parse failure now means a malformed field, not a mis-counted reply.
`labeling/backends/bedrock.py` calls one item at a time with `expected=1`, no batch shape to get wrong.

## The two provenance values, and why neither is `synthetic`

`reviewed_examples.source` today carries `manual_label`, `synthetic`, `hitl_review` and `expert_audit`, and none of them fit a rule- or model-labeled row of real invoice text.
`labeling/corpus_out.py` introduces two more:

- `rule_label` - category assigned by a rule, over real invoice text.
  Re-derivable: given the rule table, these rows can be rebuilt exactly.
- `llm_label` - category proposed by a model, over real invoice text.

Neither is `synthetic`, deliberately.
`synthetic` means an LLM-*generated* example, and no generator in this repository produces one.
What this package writes is always real invoice text with a machine-proposed or rule-derived label.
Collapsing the two into the existing value would make a future reader either discard this corpus as fabricated or trust it as hand-labeled, and both readings are wrong.

## A corpus write is validated first and replaced atomically

`write_corpus` and `write_out_of_scope` validate every row before opening any file, and go through `labeling/io.py`'s shared `_write_jsonl`/`_atomic_write`.
Those write to a temp file beside the target and `os.replace` it into place only once every row has been written without raising.

Validating inside the write loop instead - the first shape this took - left a complete, valid, silently short JSONL file on disk whenever a later row failed.
`read_labeled_corpus` accepted it with no error and no row-count signal.
Two different rows can trigger this: an invalid `Labeled` row surfacing partway through a generator, and an uncaught `UnicodeEncodeError` from a lone surrogate, which lenient decoding of raw invoice text can produce.
At the corpus's actual scale this is the worst failure available, because every stage downstream succeeds silently on short data - nothing re-checks a row count against what the previous stage reported.
The tests for both writers assert what is actually on disk after the raise, not only that the raise fired, because checking only the raise is exactly what let the truncation through the first time.

## `overall` divides by what was predicted, so `attempted` travels with it

`labeling/agreement.py`'s `compare` enforces that `predicted` is a subset of `gold` and never the reverse.
So `overall` - agreement over the keys actually predicted - can report 1.0 for a corpus covering a tenth of the gold set, indistinguishable in that one number from covering all of it correctly.
`AgreementReport.attempted` is the share of the gold set actually attempted, and the acceptance criteria this corpus is measured against turn on both numbers together, never `overall` alone.

## The reference-code rule is still under-eager, confirmed on real data

This section measures the old labelling key, which ran `strip_reference_codes`. The canonical form runs no reference-code step at all, so every code below now stays in its key; the 1.17x key increase on the sample is the measured cost, and a reference-code step in the canonical form would be a change to the runtime normalization, not to this package.

`preprocessor/steps.py`'s `strip_reference_codes` matches a short letter prefix (1 to 4 characters) followed by five or more digits: `v00160300012345`, `h90012345`.
It does not match a reference code with letters and digits interleaved throughout, which real consumption data has.
The largest near-duplicate group at cosine 0.90 in a 59,894-row end-to-end run was `cfumi blancola350s0012345`, `cfumi grisk13012345`, `cfumi kmhe341dbka512345`, `cfumi knarl18bgma012345` - a `cfumi` prefix (a brand or SKU family the corpus repeats) followed by codes the regex cannot see, because they never carry five consecutive digits after the letter prefix.
So grouping is still cleaning up normalization residue that keying was meant to remove: these four rows are one product with four reference codes, forced into four labelling keys instead of one.

**A wider pattern is not a clean win, measured rather than assumed.**
Applying a candidate that strips any token of at least 8 alphanumeric characters mixing letters and digits, in any order, to the full 5,817,424-key set collapses it to 5,400,467 distinct keys, a 1.077x further reduction; loosening to 6 characters reaches 1.115x, tightening to 10 reaches 1.062x.
Requiring at least two separate digit runs inside the token - which `blancola350s0012345` has and a merely-unit-suffixed word does not - cuts the gain roughly in half (1.046x at length 8, 1.039x at length 10).
Most of what the loose version caught was not a reference code at all: `nachos redondos28oz` collapses to `nachos`, dropping the real word `redondos`, and `servicio canteado pvidrio flotadoplcant0x0` collapses to `servicio canteado pvidrio`, dropping `flotado`.
Both are a word run into a quantity or unit token with no separating space - a gap in quantity/unit stripping rather than in reference-code stripping - and a length-and-mixed-character heuristic cannot tell the two apart.
The digit-run-count version still catches the shape the brief flagged: `custodia internacional usp3579ecn50` correctly collapses to `custodia internacional`.
So the case for widening is real, but a safe pattern needs to exclude concatenated-unit residue first, rather than being read off two hand-picked examples.
Not tightened here - the deployment's recorded collapse figures are measured under today's `LABELING`, and changing this step moves them, which is real work for whoever adopts a specific pattern rather than a side effect of documenting the gap.

## Provisional descriptions are a stopgap kept outside the taxonomy

The excerpts files `guidelines excerpts` writes use the provisional-descriptions format: one row per category, each tagged `status: provisional` with `generated_by` naming its source.
`einvoice.llm.prompt.load_descriptions` refuses any row not marked provisional, and `taxonomy.schema.load_taxonomy` never reads such a file, so the pack's taxonomy stays unedited.
The rule above stands: a definition invented to make a labeller work must not become the de facto taxonomy.
`guidelines` refuses an `--output` that would land in the taxonomy's directory, and a prompt carries excerpts only when a run names them, so a run with and without them is a measurable difference in agreement.

## Gold rows are not `Labeled` rows

`labeling/adjudicate.py`'s `import` writes one `gold.jsonl` with source `hitl_review`; a `category` of null means the item is out of scope.
`Labeled` still rejects `hitl_review`, on purpose: the provenance guard exists so a hand-reviewed row cannot be read as a machine-labeled corpus row or the reverse.
`agree` reads gold rows through its own reader and refuses any gold row whose source is not `hitl_review`.
`import` reads the `revision` sheet `adjudicate export` writes, or else the one sheet carrying `key`, `description` and `decision`, because reviewers return the workbook with that sheet renamed (gold-3000's of 2026-11-02 calls it `respuesta`); it refuses a workbook with none or two such sheets rather than guess.

## A corpus row's group comes from a join by key

`bedrock to-corpus --groups groups.jsonl` fills `Labeled.group` by key, None for a key the file lacks (head keys may be absent); keep `groups.jsonl` until the corpus is written, since the join back to it by key is the only way to fill a row's group.

## Gold and every slice are drawn uniformly, one key per near-duplicate group

`draw --uniform` takes one key per near-duplicate group, groups in seeded random order, before any group gives a second; sizes nest, and the slices withhold gold's groups and keys within cosine 0.90 of gold.
So one product's variants count once, and drawing keys rather than raw lines keeps templates out.
No model chooses what is labelled: stratifying on tier 1 carries its procurement mix into a training slice, where no weight undoes it.
A gold figure is read as drawn, over distinct products, and a rare category gets few items.
`weights_for` refuses a uniform `-draw.json`, and an allocation holding fewer rows, overall or in a stratum, than the gold set it would weight: another draw's allocation would otherwise weight every row without an error.
The stratified `draw` (procurement mix, floor 10, Sainte-Lague so sizes nest; a stratum chooses rows and is never shown to a labeller) stays for a top-up drawn as a named set, never merged into gold.

## Bulk labelling runs on Bedrock batch inference, many items per record

Batch inference costs half of on-demand but caches no prompt prefix and enforces no structured output.
So each record carries 25 or 50 items, measured on gold rather than assumed, to spread the taxonomy prefix, and every reply is validated by the same `parse_answers` the real-time path uses.
A run is one model over one item set, written once to its own directory; a retry is a new run naming its parent, and `merge` refuses an item answered twice.
Every record ends as an answer for each of its items or as a failure with a reason (`not_json`, `bad_entry`, `item_out_of_range`, `duplicate_item`, `unknown_code`, `wrong_count`, `error`, `missing`, `bad_output`), so nothing is dropped without a trace.
`bedrock prepare`, `bedrock live` and `foundry live` refuse any item the screen flags; the identifier formats it screens for come from the pack's `screen_patterns`, ahead of the generic vin, email and bank-reference patterns in `labeling/screen.py`.
Gold is answered live (`bedrock live`) under a shared spend cap, because at 3,000 items the cached taxonomy prefix saves more than batch's discount.

## Measured outcomes

A deployment records its gold set's versions, the labeller ranking read on it and its learning-curve points in its own pack's guide, each beside the command that produced it.
Two rules bind every such record: a gold set corrected partly by reading the labellers' votes is split into fixed `tune` and `test` halves, with prompts and thresholds tuned on `tune` and figures reported on `test`; and a one- to two-point gap between two labellers is not a ranking without a paired exact McNemar test over the same rows.

## The adjudication sheet

`adjudicate export` reads `gold_proposals.jsonl` rows, `{key, description, proposals: {name: {category, abstained} | null}, agree}`, and writes one column per proposer in the order the rows list them, then `agree` and `decision`; `import` reads only `key`, `description` and `decision`.
An `.xlsx` sheet picks `decision` from a list (`labeling/review_xlsx.py`).

## The local Ollama route is gone

`label` was the local Ollama labeller, and `gold-propose`, `agree`'s abstain rates and `taxonomy-describe` could run on it too; all of that was removed on 2026-11-19 with the concluded experiments, with `label`'s resumable parts, its few-shot retriever and `label` itself, so no command here calls a local model.
Every labelling call now goes through `labeling bedrock` or `labeling foundry`, whose `live` paths hold a spend cap; `BedrockLabeller` remains only for `bedrock realtime`'s retries of a batch run's failed items.
What each removed tool concluded is in the deployment's own records.

## One live runner, two providers

`labeling/live.py`'s `run_live` sends its calls through the runtime's `LlmProvider` port (`einvoice/llm/provider.py`), so a labelling run and the LLM tier 3 share one prompt, one parser and one Foundry client.
`bedrock live` hands it `labeling/aws_bedrock.py`'s `BedrockProvider`, which owns everything only Bedrock has: the Converse request, the cache point a model may refuse, and the thinking fields.
`foundry live` hands it `einvoice/llm/foundry.py`'s `FoundryProvider`, on the deployment the `EINVOICE_TIER3_LLM_ENDPOINT`, `_MODEL` and `_API_KEY` settings name unless `--endpoint` and `--model-id` say otherwise, so a deployment that runs the LLM tier can label its own gold set without a second credential.
The key is read from the environment only, never from a flag a shell history would keep, and neither the endpoint nor the key is written into the run directory.

The manifest records `provider`, and `body_format` follows it (`converse` or `messages`), so a run started on one provider is refused on the other rather than resumed with answers from two models; a manifest written before `provider` existed reads as `bedrock`.
`foundry live` requires `--thinking`, because a Foundry request always states its effort.

```bash
export EINVOICE_TIER3_LLM_ENDPOINT=... EINVOICE_TIER3_LLM_MODEL=... EINVOICE_TIER3_LLM_API_KEY=...
python -m labeling foundry live --items gold-sendable.jsonl --run-dir runs/gold-foundry --run-id gold-foundry \
    --variant excerpts@50 --excerpts <pack>/prompt/excerpts.yaml --rule <pack>/prompt/rule.txt \
    --thinking low --price IN,OUT,CACHE_READ,CACHE_WRITE --budget-usd 5 --spend-ledger runs/spend.json --workers 8
```

The cap holds what Foundry may have billed, as the LLM tier's does: a reply carrying `uncertain_attempts` (a timeout or 5xx before it) is charged its usage plus each such attempt's worst case, and an unreachable deployment that ends the run is charged those attempts and nothing more.
A 400-class rejection is not an outage: the record is asked one item at a time like any unreadable reply, and the item that still fails is left unanswered under reason `rejected`.
`merge`, `to-corpus` and `training/operating_points.py --tier3-answers` read a Foundry run directory exactly as a Bedrock one.

## Bedrock governance

Every Bedrock run needs an approval row in the deployment's governance review.
Its role trusts the whole AWS account, and a foundation-model ARN does not authorize a cross-region inference profile, which would need the profile ARN added to the policy.
