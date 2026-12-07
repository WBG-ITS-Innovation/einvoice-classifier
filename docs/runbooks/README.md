# Run-books

Procedures for running and maintaining the system.
Start with the walkthrough; it runs the whole pipeline on one machine in a few minutes and links to the rest.

`<data-dir>` in a command is the private data, which git never tracks: the source extracts sit in `data/` of the main checkout, and everything derived from them, the labelled corpus, gold and the run outputs, sits in the corpus directory below it.
`python -m labeling corpus-dir` prints that directory: `EINVOICE_CORPUS_DIR` when set, else `data/corpus/` of the main checkout, also when the command runs in a worktree.

## Run the system

| Run-book | What it covers |
|----------|---------------|
| [end-to-end-walkthrough.md](end-to-end-walkthrough.md) | Run the pipeline once on one machine with the demonstration file, read what it decided, and reset |
| [container-deployment.md](container-deployment.md) | Install and operate the stack: the images, `.env`, the worker's round-robin loop, running a command by hand, swapping a model, corrections and the audit trail |
| [dashboard.md](dashboard.md) | Run the operational dashboard: its missing authentication and the bounds on it, the read-only role, and what each panel reads |
| [replay-pilot.md](replay-pilot.md) | Replay an extract of real lines through the stack with two worker replicas, and read the cache share, the escalation mix and the exactly-once checks |
| [predictions-export.md](predictions-export.md) | Write the cascade's answers per line, every stage's included, to a CSV for an analyst, and pause and resume the run |
| [apply-migration-012.md](apply-migration-012.md) | Apply the dashboard's metric rollup to a deployment with history: what it locks and for how long, the order to stop and start things, and rolling back |
| [apply-migration-014.md](apply-migration-014.md) | Apply the classify claim's index to a deployment with history: why the claim slowed as a backlog drained, what the index costs to build at 15M items, and rolling back |
| [deploy-throughput-changes.md](deploy-throughput-changes.md) | Put the per-chunk writes, migration 014, Postgres's sizes and `pg_stat_statements`, and the tier-3 thread and dashboard settings on a stack with data, in order, with the downtime each step costs and rolling each back |
| [reference-data-changes.md](reference-data-changes.md) | Change the taxonomy or the threshold policy, set per-band operating points, and switch to the canonical normalization |
| [reapply-threshold-policy.md](reapply-threshold-policy.md) | Re-decide the items a policy held for review under a new one, from the answers already stored and with no model run, how to read its threshold off gold, and republishing what moves |

## Build and evaluate the models

| Run-book | What it covers |
|----------|---------------|
| [tier1-model-bundle.md](tier1-model-bundle.md) | Train, package, verify and evaluate a tier-1 model bundle |
| [tier2-semantic-index.md](tier2-semantic-index.md) | Export an embedding model, then build and evaluate the tier-2 semantic index |
| [tier3-model.md](tier3-model.md) | Fine-tune, export, build and evaluate the tier-3 transformer |

## Develop

| Run-book | What it covers |
|----------|---------------|
| [postgres-local-development.md](postgres-local-development.md) | Run the local Postgres database the state-store tests need |

The development environment and the test commands are in the repository's `CONTRIBUTING.md`.
