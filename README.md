# E-Invoice Item Classification

An open-source system that sorts the free-text line items of electronic invoices into a structured taxonomy of goods and services.
It was built by the World Bank Group with a national tax authority, whose electronic invoices carry millions of line descriptions a month in no fixed vocabulary.
It is meant for tax administrations and their technical teams who want item-level data they can aggregate and analyse, and for anyone adapting the approach to another country's invoices.

**Documentation for a general audience:** <https://wbg-its-innovation.github.io/einvoice-classifier/>, published from [`docs/index.md`](docs/index.md)

## What it does

Each line description, such as `ARROZ  SELECTO SACO 125 LB`, passes through a cascade that tries the cheapest method first and escalates only what it cannot settle:

```mermaid
flowchart LR
    A[Invoice line] --> B[Normalize text]
    B --> C{Numbers only?}
    C -- yes --> R[Unclassifiable]
    C -- no --> D{Known template?}
    D -- yes --> Z[Category]
    D -- no --> E{Seen before?<br/>cache}
    E -- yes --> Z
    E -- no --> F[Tier 1<br/>linear model]
    F -- confident --> Z
    F -- unsure --> G[Tier 2<br/>similar examples]
    G -- confident --> Z
    G -- unsure --> H[Tier 3<br/>transformer]
    H -- confident --> Z
    H -- unsure --> Q[Human review]
```

How confident the system must be before it accepts an answer depends on the line's monetary value, so a high-value line needs stronger evidence than a trivial one.
Every answer records the model, taxonomy and threshold-policy versions that produced it.
Everything runs on CPU in containers, on modest on-premise hardware or in the cloud, with no third-party model API required.
Tier 3 can optionally be an LLM (Claude on Microsoft Foundry, under a monthly spend cap) that suggests a category for each line it reaches, and reviewers decide lines in bulk through an `.xlsx` sheet with `review export` and `review import`; see `docs/runbooks/tier3-model.md`.

A sample of what it produces, classifying eight synthetic lines with `python -m einvoice classify-batch`, a tier-1 model trained on public procurement data, and the example pack's intake rules:

| Description | State | Category | Decided by |
|---|---|---|---|
| Arroz selecto saco 125 lb | DONE | `alimentos` | tier 1 (0.82) |
| ARROZ  SELECTO SACO 125 LB | DONE | `alimentos` | tier 1 (0.82) |
| Servicio de mantenimiento de aire acondicionado | DONE | `servicios_de_construccion` | tier 1 (0.78) |
| Tóner HP 85A negro original | DONE | `equipos_de_oficina_y_suministros` | tier 1 (0.87) |
| Papel bond 8.5x11 resma 500 hojas | DONE | `materiales_y_productos_de_papel` | tier 1 (0.79) |
| Guantes de nitrilo talla M caja 100 | AWAITING_TIER3 | - | tier 1 unsure (0.68), sent on |
| 1234567 | UNCLASSIFIABLE_NUMERIC | - | numeric check |
| Cargo por servicio cuenta corriente | DONE | `servicios_financieros_y_de_seguros` | intake rule |

## Getting started

### Prerequisites

- Python 3.13
- Docker with Compose, for the containerized stack
- PostgreSQL 17, which the Compose stack provides, for anything beyond batch classification of a file

### Install

```bash
git clone https://github.com/WBG-ITS-Innovation/einvoice-classifier.git
cd einvoice-classifier
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
pytest
```

### Classify a file

```bash
printf 'description\nArroz selecto saco 125 lb\nCargo por servicio cuenta corriente\n' > items.csv
python -m einvoice classify-batch --input items.csv --output predictions.csv \
    --intake-rules profiles/example/intake_rules/v1.yaml
```

The repository ships no trained models, since a model is trained on one tax authority's labelled lines and carries its label space.
Until an artifact is configured, each tier falls back to a deterministic placeholder classifier that exercises every routing path but whose categories are not meaningful.
The tier run-books below explain how to train and install each model.

### Run the full pipeline

There are two ways to run the system:

1. **The `python -m einvoice` command surface**: database migration, ingest, classification, the worker loop, publishing results, human review, taxonomy and threshold-policy management, and batch classification from a file.
   "The command surface" in `AGENTS.md` lists every command.
2. **The `compose.yaml` stack**: Postgres plus the pipeline's containers.
   `python -m einvoice setup` writes `.env` by asking for the database, the models and the rest, checking each; or `cp .env.example .env` and set the passwords by hand.
   Then `docker compose build` and `docker compose up -d`.
   See `docs/runbooks/container-deployment.md`.

## Documentation

- [General-audience documentation](https://wbg-its-innovation.github.io/einvoice-classifier/) (source: [`docs/index.md`](docs/index.md)): what the system is for and how it decides, without code.
- [`docs/runbooks/end-to-end-walkthrough.md`](docs/runbooks/end-to-end-walkthrough.md): run the pipeline once on one machine, from a clean clone, and read what it decided for each demonstration line.
- [`docs/runbooks/`](docs/runbooks/README.md): operating guides, including `docs/runbooks/container-deployment.md` for the stack, `docs/runbooks/dashboard.md` for the operational dashboard (which ships without authentication), `docs/runbooks/postgres-local-development.md` for a database to develop against, `docs/runbooks/reference-data-changes.md` for changing the taxonomy, thresholds or models, and one run-book per model tier.
- [`docs/architecture.md`](docs/architecture.md): the architecture, its components and the rules that hold them together.
- [`AGENTS.md`](AGENTS.md): the codebase guide, with the invariants that must not be broken and a map to each package's own guide.
- [`profiles/`](profiles/AGENTS.md): country packs. Everything specific to one tax authority (its taxonomy, thresholds, intake rules, text-repair vocabulary, identifier formats) lives in a pack, so adapting the system to another country starts there. `profiles/example/` is an invented pack to copy from.

## Data

This repository contains no taxpayer data.
Example invoice lines in tests and documentation are synthetic.
The invoice data the models were developed against belongs to the tax authority that holds it and is not distributed.

## Contributing

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md).
Report security issues as [SECURITY.md](SECURITY.md) describes, not in a public issue.

## Citation

If you use this software, please cite it as [CITATION.cff](CITATION.cff) describes; GitHub's "Cite this repository" button reads that file.
Works the project draws on are in [docs/bibliography.bib](docs/bibliography.bib).

## Contact

World Bank Group, Technology and Innovation Office: technologyinnovationoffice@worldbankgroup.org

## License

This project is licensed under the MIT License together with the [World Bank IGO Rider](WB-IGO-RIDER.md). The Rider is purely procedural: it reserves all privileges and immunities enjoyed by the World Bank, without adding restrictions to the MIT permissions. Please review both files before using, distributing or contributing.
