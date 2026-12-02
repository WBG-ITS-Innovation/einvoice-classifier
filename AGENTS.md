# AGENTS.md

This file guides AI coding agents and contributors through the code in this repository.
Claude Code reads `AGENTS.md` natively, as other agent harnesses do, so there is no `CLAUDE.md` anywhere in this tree.
Never add one: a `CLAUDE.md` in the working directory or any directory above it makes Claude Code read the `CLAUDE.md` files instead of every `AGENTS.md`, which `test_no_directory_carries_a_claude_md` refuses.

This file is orientation and cross-cutting convention.
What binds one package lives in that package's own `AGENTS.md`, because loading the Postgres adapter rules while editing `thresholds/routing.py` costs a session context it cannot spend twice.

## What this repo is

An e-invoice item classification system, built by the World Bank Group with a national tax authority: it classifies free-text invoice line-item descriptions into a structured taxonomy of goods and services. The architecture (multi-tier cascade, Postgres control plane, path-selected model artifacts, taxonomy data model, container-based deployment portable between on-premise and Azure, and confidence thresholds resolved per item from line-item value) is described in `docs/architecture.md` - read it for any question about where a piece of work fits in the design.

The runtime cascade, its Postgres state store, and its CLI control surface (`einvoice/` below) are built and run today. Each tier serves a real model behind the `Classifier` port when its artifact is selected by path, and falls back to `StubClassifier` when that is left unset: tier 1 a trained bundle (`--tier1-model`/`EINVOICE_TIER1_MODEL`, `einvoice/tier1.py`, `docs/runbooks/tier1-model-bundle.md`), trained on a procurement corpus (`data/procurement.csv`) in the taxonomy's own 80-category label space; tier 2 a semantic index together with the embedding model that produced its vectors (`--tier2-index`/`EINVOICE_TIER2_INDEX`, `einvoice/tier2.py`, `docs/runbooks/tier2-semantic-index.md`); tier 3 a fine-tuned transformer exported to ONNX (`--tier3-model`/`EINVOICE_TIER3_MODEL`, `einvoice/tier3.py`, `docs/runbooks/tier3-model.md`), or instead an LLM, `einvoice/llm/`'s `LlmTier3Classifier`, configured by `EINVOICE_TIER3_LLM_*`; never both. `docs/runbooks/end-to-end-walkthrough.md` runs the whole of this path once on one machine, from a clean clone to a classified demonstration file, and is the fastest way to see what is built.

## Where the rest of this guide lives

Each file below loads when you work in its directory. Read the one that owns what you touch; the map shows it exists even when nothing loaded it.

| File | What it governs |
|---|---|
| `einvoice/AGENTS.md` | The cascade and its fixed prelude, the tier loop, the worker loop, the fixtures |
| `einvoice/llm/AGENTS.md` | The LLM tier 3: the shared prompt, the provider port, agreement confidence, re-asks, and why an outage is never contained |
| `einvoice/adapters/AGENTS.md` | The state ports, what every adapter must guarantee, the conformance suite |
| `einvoice/adapters/postgres/AGENTS.md` | Query shapes, index choices, migrations, advisory locks |
| `thresholds/AGENTS.md` | Value bands, admission, the two promotion rules that point opposite ways |
| `taxonomy/AGENTS.md` | How the label space is built, and the three conventions governing it |
| `training/AGENTS.md` | The three corpora, their shapes, what a model trained on each may claim |
| `preprocessor/AGENTS.md` | The two pipelines, the canonical form, the step-search experiment harness |
| `deploy/AGENTS.md` | Images, compose, the demonstration harness |
| `profiles/AGENTS.md` | Country packs: what one tax authority supplies, how `EINVOICE_COUNTRY_PACK` selects it, what a pack may and must name |
| `profiles/example/fixtures/AGENTS.md` | The two committed demonstration inputs, and what each row of them is for |
| `labeling/AGENTS.md` | Turning the unlabeled consumption corpus into a labeled one: the key, the rules, the groups |
| `einvoice/export/AGENTS.md` | The analyst's predictions file: its columns, the full trace, resuming a stopped run |
| `release/AGENTS.md` | The public open-source tree: what the export leaves out, the checks it runs, and the rule that no taxpayer text is ever committed |

Three run-books carry the rules for editing a tier's artifact, beside the procedure for building one: `docs/runbooks/tier1-model-bundle.md`, `docs/runbooks/tier2-semantic-index.md`, `docs/runbooks/tier3-model.md`.
`docs/runbooks/README.md` indexes the rest.

## Invariants you must not break

These are the rules whose breach is silent. Each is stated in full here whatever file carries its reasoning, because discovering them afterwards means discovering them from wrong data in production.

| Before you | Read | Because |
|---|---|---|
| swap a tier-1, tier-2 or tier-3 artifact | that tier's run-book | the swap **must** be followed by `einvoice cache invalidate --source-tier tierN`, and nothing does it for you. With the LLM tier configured a tier-1 swap also needs `--source-tier tier3`, since its confidence is tier 1's; changing its model, effort, lines per request, excerpts or rule is a tier-3 swap |
| change cache-key normalization, including `preprocessor/canonical.py`, its vocabulary file or `preprocessor/tier1_cleaning.py` | `einvoice/AGENTS.md`, `preprocessor/AGENTS.md` | a cache entry is keyed by the normalization's fingerprint and the normalized description, so a change starts fresh entries rather than serving old ones; but `canonical-v1` is also the labelling key and the tier-1 input, so a rule edit needs a new name, a probe that moves the fingerprint, and rebuilt artifacts |
| promote a taxonomy | `thresholds/AGENTS.md` | it invalidates the cache itself, and is the only one of the five that does |
| touch the cascade's prelude | `einvoice/AGENTS.md` | resolve thresholds, normalize, numeric short-circuit, intake rules, cache admission, tiers, in that order. Reordering silently defeats value-band admission |
| change how the cascade batches or chunks items | `einvoice/AGENTS.md` | a chunk whose items are not ordered into rounds denies a row the entry another row in that same chunk wrote, which silently changes the category some rows get |
| touch `admit` or cache admission | `thresholds/AGENTS.md` | the cache is keyed by description alone, so admission is the only thing stopping a lenient band's answer being served to a high-value item |
| add a port or an adapter | `einvoice/adapters/AGENTS.md` | the conformance suite is what makes "the state layer is swappable" checkable rather than claimed |

**The four mandatory cache invalidations**: a taxonomy promotion, a tier-1 model swap, a tier-2 index swap, a tier-3 model swap.
A normalization change is not one of them: entries are keyed by the normalization's behaviour fingerprint, so a different normalization never reads them - provided the edit moves the fingerprint, which `test_a_rule_edit_moves_the_fingerprint_it_changes` forces a developer to check.
Only the taxonomy promotion performs its own. The other three are the operator's to remember, and skipping one serves the previous model's answers for the 85-90% of traffic the cache carries, reported as ordinary cache hits, with nothing but a `model_versions` column naming a version that never ran on those rows.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Commands below assume the venv is active, run from the project root.

**Working copy on synced storage:** if your checkout sits on a cloud-synced folder, keep `.venv` outside it: test collection reads hundreds of `site-packages` files, which a sync layer slows or breaks. Confirm a large or synced data file is readable first.

## Common commands

### Tests

```bash
pytest                                    # default run: no database or built image needed
pytest -m postgres                        # needs EINVOICE_TEST_DSN (a live Postgres)
pytest -m scale                           # same DSN; 2M items (EINVOICE_SCALE_ROWS); opt-in only
pytest -m docker                          # needs EINVOICE_TEST_IMAGE (a built image); the two-container
                                           # replica test also needs EINVOICE_TEST_CONTAINER_DSN
pytest preprocessor/tests/test_steps.py::TestStripAccents::test_basic -v
```

Lint with `ruff check .` and `ruff format --check .`, type-check with `python -m tools.typecheck check`; CI runs these, every suite above and the supply-chain scans in `deploy/AGENTS.md`.

**Some of this file's claims are test-enforced.** `einvoice/tests/test_documentation.py` holds drift guards over documentation that goes stale silently: the README's orientation pointers, that every CLI command `build_parser()` can produce has a `HANDLERS` entry and vice versa, that every `einvoice` command a runbook shows in a fenced block is one `HANDLERS` actually has, that a command a runbook calls out as not built stays not built once it is, and that every runbook file is linked from `docs/runbooks/README.md`. Renaming a file the README points at fails a test - the guard working; update the prose in the same commit. Guards assert behaviour rather than text wherever text would let the drift through: the command-vocabulary one walks `build_parser()`'s own `_SubParsersAction` tree rather than a hardcoded command list.
**A guard that scans a run-book's fenced blocks reads pasted output as well as commands, and has to tell the two apart.** `_EINVOICE_COMMAND` once read Docker's pasted `naming to docker.io/library/einvoice:dev done` as a command `einvoice done`; it now refuses a preceding `/`, `.`, `-` or word character, so `einvoice` counts only where an operator would type it.

Preprocessing experiments are documented in `preprocessor/AGENTS.md`, and the tier-1 training path in `training/AGENTS.md`.

## The command surface

```bash
python -m einvoice classify-batch --input items.csv --output predictions.csv \
    [--description-column description_buyer] [--tier1-confidence 0.0,0.5] [--no-tier3] \
    [--tier1-model models/tier1/<version>] [--no-tier2] \
    [--tier2-index models/tier2/<name> --embedding-model models/embedding/<name>] \
    [--tier3-model models/tier3/<name>] [--intake-rules FILE] \
    [--cache-mode read_write|read_only|write_only|off]

python -m einvoice migrate --dsn postgresql://...
python -m einvoice ingest --dsn postgresql://...
python -m einvoice classify --dsn postgresql://... --tier1-confidence 0.0,0.5 \
    [--tier1-model models/tier1/<version>] [--no-tier2] \
    [--tier2-index models/tier2/<name> --embedding-model models/embedding/<name>] \
    [--tier3-model models/tier3/<name>] [--no-tier3] [--intake-rules FILE]
python -m einvoice janitor --dsn postgresql://... --tier12-after-seconds 300 --tier3-after-seconds 1800
python -m einvoice tier3 run --dsn postgresql://... [--tier3-model models/tier3/<name>] [--limit 1000] [--deadline-seconds 3600]

python -m einvoice worker --dsn postgresql://... [--once] [--poll-seconds 300] [--tier3-chunk 200] [--output-chunk 5000] \
    [--janitor-every 3600] [--metrics-fold-every 60] [--snapshot-every 60] [--purge-at 03:30] [--tier1-model models/tier1/<version>] [--no-tier2] \
    [--tier2-index models/tier2/<name> --embedding-model models/embedding/<name>] \
    [--tier3-model models/tier3/<name>] [--intake-rules FILE]

python -m einvoice output --dsn postgresql://... [--sink postgres] [--limit 1000]

python -m einvoice report --dsn postgresql://... [--since-hours 24]

python -m einvoice config show
python -m einvoice setup [--env-file .env] [--answers FILE] [--yes]

python -m einvoice taxonomy load --file profiles/example/taxonomy/v1.yaml --dsn postgresql://...
python -m einvoice taxonomy promote --dsn postgresql://... --version v1 [--no-cache-invalidation] [--lock-timeout 300]

python -m einvoice threshold-policy load --file profiles/example/thresholds/v1.yaml --dsn postgresql://...
python -m einvoice threshold-policy promote --dsn postgresql://... --version v1 [--lock-timeout 300]
python -m einvoice threshold-policy reapply --policy FILE [--apply]

python -m einvoice tier2 build --corpus corpus.csv --out models/tier2/<name> \
    --embedding-model models/embedding/<name> [--label-kind id|source_code] [--max-per-category 500] \
    [--top-n 25] [--calibration-fraction 0.10] [--holdout-fraction 0.10] [--name tier2.index] [--seed 0]
python -m einvoice tier2 evaluate --index models/tier2/<name> --embedding-model models/embedding/<name> \
    [--corpus corpus.csv] [--policy profiles/example/thresholds/v1.yaml] [--tier1-model models/tier1/<version>] [--json report.json]

python -m einvoice tier3 build --export /path/to/export --out models/tier3/<name> \
    [--taxonomy profiles/example/taxonomy/v1.yaml] [--normalization conservative] [--name tier3.model]
python -m einvoice tier3 evaluate --model models/tier3/<name> \
    [--corpus corpus.csv] [--policy profiles/example/thresholds/v1.yaml] \
    [--tier1-model models/tier1/<version>] [--tier2-index models/tier2/<name> --embedding-model models/embedding/<name>] \
    [--json report.json]

python -m einvoice review submit --dsn postgresql://... --invoice-id INV-1 --line-no 1 (--category alimentos | --out-of-scope not_goods_or_services) [--note "..."]
python -m einvoice review export --dsn postgresql://... --out review.xlsx [--limit 500] [--band B]...
python -m einvoice review import --dsn postgresql://... --file review.xlsx
python -m einvoice review harvest --dsn postgresql://... [--limit 1000]

python -m einvoice cache invalidate --dsn postgresql://... --reason TEXT [--all] [--taxonomy-version V] \
    [--source-tier tier1|tier2|tier3|review] [--cached-before ISO8601] [--key NORMALIZED]... [--lock-timeout 300]
python -m einvoice metrics (fold | backfill-escalated [--chunk 50000]) --dsn postgresql://...

# The LLM tier 3 is configured, not flagged (.env.example): EINVOICE_TIER3_LLM_PROVIDER, _ENDPOINT, _MODEL,
# _API_KEY, _CONCURRENCY, _LINES_PER_REQUEST, _EFFORT, _TIMEOUT_SECONDS, _PRICES, _MONTHLY_CAP_USD

python -m einvoice purge --dsn postgresql://... [--target TARGET] [--chunk N] [--dry-run]

python -m einvoice export predictions (--corpus FILE | --gold FILE [--gold-split FILE]) --out DIR \
    [--mode as-decided|full-trace] [--sample-fraction F --sample-seed S] [--workers N]
```

## Architecture

- `einvoice/` - the runtime: cascade, tiers, worker, CLI and state adapters.
- `preprocessor/` - pure `str -> str` text normalization, including the canonical form.
- `training/` - `tier1/train.py` and `tier1/bundle.py` build a tier-1 bundle, `tier1/evaluate_gold.py` scores one on gold; `tier2/` and `tier3/` prepare the other tiers' inputs.
- `labeling/` - turns the unlabelled consumption corpus into a labelled one.
- `taxonomy/`, `thresholds/` - the schemas that load and validate the label space and the value-band policy.
- `profiles/` - country packs, one per tax authority: its taxonomy, threshold policy, intake rules, text-repair vocabulary, demonstration inputs and labelling guidelines, selected by `EINVOICE_COUNTRY_PACK`.
- `dashboard/`, `deploy/`, `profiles/example/fixtures/` - the operational page, the demonstration harness and its inputs.

A pack may carry its own `AGENTS.md`, recording what only its own deployment runs and how it got there.

## What is built

The Postgres state store, `invoice_landing` ingest, the `classify`/`janitor`/`output` drivers, the `einvoice worker`, the `einvoice` and `einvoice-dashboard` images, the `MetricsStore` port behind `einvoice report` and the dashboard, `review submit`, `review harvest`, `purge` as one of the worker's daily chores, `cache invalidate` as an operator command, and the CLI control surface (`command_runs` writing, `config show`, `taxonomy`/`threshold-policy` load and promote) are built - see the package guides. Tier 1 serves a trained bundle (`einvoice/tier1.py`, `docs/runbooks/tier1-model-bundle.md`), tier 2 a semantic index over labeled examples (`einvoice/tier2.py`, `docs/runbooks/tier2-semantic-index.md`). Tier 3 serves a fine-tuned transformer as ONNX (`einvoice/tier3.py`, `docs/runbooks/tier3-model.md`), drained by the worker or by hand with `einvoice tier3 run`. The canonical normalization `canonical-v1` (`preprocessor/canonical.py`) is registered but not the runtime default (`conservative` still is), and intake rules (`einvoice/intake.py`, a pack's `intake_rules/` file, `--intake-rules`) label template shapes before the cache, or end a line `OUT_OF_SCOPE` with a reason that a reviewer may correct; `training/tier1/train.py` and the labelling key already use the canonical form. Switching a deployment onto it is a procedure, not a flag. Per-band operating points exist for tier 2 and tier 3 (`tier2 evaluate`, `tier3 evaluate`, against a pack's threshold policy); tier 1's and tier 3's are read off gold by a Wilson-bound rule (`training/operating_points.py`) into a pack's policies. The LLM tier 3 (`einvoice/llm/`, Claude on Microsoft Foundry) runs only in the worker and `tier3 run`, under a monthly spend cap held in Postgres, and its tau3 is read off gold the same way. `einvoice setup` writes `.env` for a local Compose stack, checking each answer as the worker would.
Not built and not planned, descoped by decision: a local-LLM tier-3 backend, `warmup` and `backfill` (replaying history through `ingest` and the worker fills the cache instead), crosswalks, `taxonomy migrate` and `taxonomy rollback` (a migration is the manual `taxonomy load`/`taxonomy promote` procedure), self-service tier-2 retraining, `threshold-policy simulate`, a shared `datasets/` module, and the HITL review tool (corrections are `review submit` or a `review export`/`review import` sheet, then `review harvest`); there is no promotion step for a tier artifact either, since artifacts are selected by path with no registry, by design.

## Comment style

**No comments and no docstrings in Python.** Names, types and tests carry the meaning; the reasoning behind a constraint lives in the nearest `AGENTS.md`, which loads when that directory is worked in.
Three exceptions: the port contracts in `einvoice/ports/`, which a second implementer needs and `test_ports.py` requires; tool pragmas (`# noqa: CODE - reason`, `# type:`); and a shebang.
A CLI's `--help` text is a string literal, never `__doc__`.

**Code never names the tax authority**, so the same code can serve another one: say "the tax authority".
Country data may, because it is the text being classified - the intake rules, the guideline excerpts, the parity fixtures and the intake tests' input lines - and lives in `profiles/` where it is data rather than a test's input. `test_no_authority_name.py` holds that line; documents are exempt.

An `AGENTS.md` note may say what an earlier version got wrong - `export_once`'s early return that used to sit before the audit block, `Attempt` replacing six inline constructions - because a guide exists to keep a lesson from being relearned. It never cites a design document's section number, since those move.

## Testing conventions

**A refusal test asserting only a non-zero exit proves that some refusal fired, not that the intended one did.** A command with several refusals can trip the wrong one for the wrong reason and still pass a test that checks only the exit code. Where a command has more than one way to refuse, each test needs `match=` (or equivalent) on its own message, not just on `SystemExit`.

**A test that recomputes a derived key by hand asserts over whatever it computed, which may be a key nothing ever produced.** The cascade's batching equivalence test compares what two runs left in the cache, and built its key set by lower-casing each description instead of calling the normalization the cascade itself keys on. The corpus's whole point is a row differing from another only in case and internal spacing, and that is the entry the comparison most had to reach: lower-casing alone asked for a key neither run had written, got `None` from both, and compared equal. The assertion read as coverage of exactly the case it was blind to. Call the code's own function for a derived value, and where a count is cheap, assert it too - `len(cache)` catches an entry written under a key the test never thought to ask for, which a key-by-key comparison cannot.

**A test written to catch a specific defect has to be run against that defect before it is trusted.** The tier-2 index build shipped two rounds of fixes whose tests passed identically against the code they were written to catch and against the fix, so they pinned nothing while reading as coverage; both were found by hand, one round apart. The cost of catching this is one extra run - revert the fix, watch the test fail with the message it is supposed to produce, restore the fix - and the cost of not catching it is a test that keeps passing after the behaviour regresses. This is the same rule the conformance suite's deliberately broken adapters follow, applied to ordinary tests: a green test proves nothing about a defect it was never shown.

**Watch *which* failure the injected defect produces, not merely that one appears.** Two ways a test survives its own injection. It can depend on what it names only incidentally: a keying test named for the labelling normalization passed with plain `AGGRESSIVE` substituted, because earlier steps collapsed its rows before the labelling-specific one was reached, and a differently-named test was carrying the coverage. And an assertion that filters on a property then asserts that property cannot report what broke: `next(i for i in items if i.raw_count == 2)` followed by `assert grouped.raw_count == 2` raises `StopIteration` and names nothing, where filtering by key fails `assert 1 == 2`. Substituting a dependency finds the first; reading the injected message rather than the exit code finds the second.

**An equivalence test does not establish the behaviour both sides agree on.** This repository leans on three: the conformance suite over two state adapters, the tier-2 parity fixture, and the batched cascade's proof that a chunk of any size answers as a chunk of one. A grouping's chunked path was checked against its reference over 48 combinations of size, threshold and chunk size, reported identical on every one, and the reference returned every row unassigned at threshold 1.0 - a value the sweep never covered, because it was chosen to exercise the chunking rather than the semantics. Pin the reference's own correctness separately, and choose the sweep's boundaries for what the reference could get wrong.

## Adding a country pack

Everything one tax authority supplies - its taxonomy, threshold policy, intake rules, text-repair vocabulary, LLM prompt, identifier formats and demonstration inputs - lives in a pack under `profiles/`, and no code names a country.
Copy `profiles/example/`, replace each file its `pack.yaml` names, and select it with `EINVOICE_COUNTRY_PACK`; `einvoice config show` reports which pack and which files are in force.
`profiles/AGENTS.md` lists every key a pack may and must name, and what each changes: promoting the new taxonomy invalidates the cache itself, and a model trained on that country's labels is a tier swap with the invalidation the table above requires.

## Contributing

`CONTRIBUTING.md` is the procedure: fork, branch, change with tests, run the checks above, and open a pull request against `main`.
Its one rule with no exceptions is that no real taxpayer text is ever committed, in a test, fixture, example or log; write an invented line that exercises the same rule.
CI (`.github/workflows/ci.yml`) runs those checks, with dependency, Semgrep and image scans, on every pull request.

