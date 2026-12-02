# Contributing

Thank you for your interest in E-Invoice Item Classification.
Contributions of every size are welcome: a bug report, a fix to a run-book, a new country pack, or a change to the cascade itself.
By contributing you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to contribute

- **Report a bug.**
  Open an issue with what you ran, what you expected, what happened, and the exact output.
  For a classification that looks wrong, include the description text (invented or public, never a taxpayer's; see below), the category it got, the one you expected, and the model and threshold-policy versions from the output file's `model_versions` and `threshold_policy_version` columns.
- **Suggest a feature.**
  Open an issue labelled `enhancement` saying what problem it solves.
  `docs/architecture.md` records what is built and what was left out by decision, so check there first.
- **Improve the documentation.**
  A run-book step that did not work as written is a bug, and a fix to it is as welcome as a fix to code.
- **Adapt it to another country.**
  Everything specific to one tax authority lives in a country pack under `profiles/`; `profiles/AGENTS.md` says what a pack must and may contain.
  A new pack is the usual way to start, and questions about one are a good first issue.
- **Report a security issue** as [SECURITY.md](SECURITY.md) describes, never in a public issue.

## Never commit taxpayer data

This is the one rule with no exceptions.
Real invoice lines are confidential taxpayer data, including in a test, a fixture, a comment in a rules file, an example in a run-book or a pasted log, and including lines with the names and numbers removed.
Write an invented line that exercises the same rule instead, or use a line from a public source such as government procurement records.
Datasets, labelled corpora and gold sets stay outside the repository, and `.gitignore` refuses the common data formats.
If you find what looks like real taxpayer data already in the repository, report it privately as [SECURITY.md](SECURITY.md) describes.

## Making a change

1. **Fork the repository** and create a branch named for the change, such as `fix/intake-rule-anchor` or `feature/new-country-pack`.
2. **Set up the environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   python -m pip install ruff
   ```
3. **Read the guide for what you touch.**
   `AGENTS.md` is the codebase guide, and each package carries its own `AGENTS.md` with the rules that bind it.
   The table "Invariants you must not break" in `AGENTS.md` lists the changes whose mistakes are silent, such as swapping a model without invalidating the cache or reordering the cascade's prelude; read it before changing any of them.
4. **Make the change, with tests.**
   A bug fix comes with a test that fails without the fix: run it against the unfixed code once and watch it fail with the message you expect.
5. **Run the checks CI runs:**
   ```bash
   ruff check .
   ruff format --check .
   python -m tools.typecheck check
   pytest
   ```
   Keep every module outside the tests at most 600 lines and every function within ruff's complexity limits; `einvoice/tests/test_module_limits.py` fails on a longer module or a complexity `noqa`, so split the code rather than waive the rule.
   The type check needs `python -m pip install -r requirements-types.txt` once, and fails on a new mypy error, on a fixed one still listed in `mypy-baseline.txt` (remove it), and in CI on an added module missing from the strict section of `mypy.ini`.
   `pytest -m postgres` needs a live database (`EINVOICE_TEST_DSN`; see `docs/runbooks/postgres-local-development.md`), and `pytest -m docker` a built image (`EINVOICE_TEST_IMAGE`).
   CI runs both, so you can leave them to it if your change does not touch the Postgres adapters or the images.
   CI also audits the Python dependencies with `pip-audit` and scans both images with Trivy, so a change that adds or raises a requirement, or edits a Dockerfile, can fail on a published vulnerability rather than on a test.
6. **Open a pull request against `main`** describing what changed and why, and linking the issue it addresses.
   A pull request is merged as a single squashed commit, so its title should describe the change as a whole.
   Expect review comments, and iterate on the same branch.

## Conventions

- **No comments or docstrings in Python.**
  Names, types and tests carry the meaning, and the reasoning behind a constraint goes in the nearest `AGENTS.md`.
  The exceptions are the port contracts in `einvoice/ports/`, tool pragmas and a shebang; a test enforces this.
- **Code never names a tax authority.**
  Country-specific text belongs in a country pack under `profiles/`, so the same code can serve another country; a test enforces this too.
- **Model weights are never committed.**
  `models/` holds each artifact's manifest and parity fixture only; the tier run-books in `docs/runbooks/` describe how to build and install one.
- **A change to a normalization changes cache keys and model inputs.**
  `preprocessor/AGENTS.md` and `einvoice/AGENTS.md` describe the fingerprint guard that catches it and what a deliberate change requires.
- **In long Markdown files, put each sentence on its own line.**

## License

By contributing, you agree that your contributions are licensed under the project's [MIT License](LICENSE) together with the [World Bank IGO Rider](WB-IGO-RIDER.md).
