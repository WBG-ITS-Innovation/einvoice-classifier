# Security policy

This system is built to classify confidential tax data inside a tax administration's own infrastructure, so security findings are taken seriously, in the deployment configuration and CI as much as in the code.
The repository itself contains no taxpayer data: example invoice lines are invented or come from public procurement records.

## Reporting a vulnerability

**Do not** open a public GitHub issue for a security vulnerability.

Use GitHub's **private vulnerability reporting** on this repository (the Security tab, then "Report a vulnerability").
If that is unavailable, email **technologyinnovationoffice@worldbankgroup.org** with the repository name, a description, the affected file, commit or tag, and steps to reproduce.

You should receive an acknowledgement within five business days.
Please allow the maintainers reasonable time to remediate before public disclosure.

**Report real taxpayer data the same way.**
If you find what looks like a real invoice line, a taxpayer identifier, or any other personal or confidential data in the repository or its history, report it privately rather than in an issue or pull request, which would copy it further.

## Scope

In scope:

- the classification runtime and its command-line interface (`einvoice/`), including the Postgres state adapters and their migrations;
- text normalization and the training and labelling code (`preprocessor/`, `training/`, `labeling/`), including the cloud infrastructure definition under `labeling/infra/`;
- the operational dashboard (`dashboard/`);
- the container images, the Compose stack and `.env.example` (`Dockerfile`, `Dockerfile.dashboard`, `compose.yaml`, `deploy/`);
- the CI workflows (`.github/workflows/`);
- leaks of credentials or taxpayer text into logs, audit records, cache entries or output files.

Out of scope:

- the dashboard's lack of authentication on its own: it ships without authentication by design, and `docs/runbooks/dashboard.md` requires it to stay off the network or behind an authenticating proxy, so a report that it can be reached when exposed contrary to that run-book is out of scope, while a way around those bounds is in scope;
- vulnerabilities that require an already compromised host, database or development environment;
- findings in third-party dependencies with no demonstrated impact on this project, which belong with the upstream project.

## Supported versions

Only the `main` branch is supported; there are no maintained release branches.
