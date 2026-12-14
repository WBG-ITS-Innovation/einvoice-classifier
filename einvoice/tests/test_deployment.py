import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "profiles" / "example" / "fixtures" / "smoke-items.jsonl"
FIXTURE_MOUNT = "./${EINVOICE_FIXTURES_DIR:-profiles/example/fixtures}:/app/fixtures:ro"

RUNTIME_ROOTS = ("einvoice", "taxonomy", "thresholds", "preprocessor", "profiles")

NOT_SHIPPED = ("tests", "conformance", "experiments", "build_yaml.py", "canonical_measure.py")

DISTRIBUTION = {
    "yaml": "pyyaml",
    "psycopg": "psycopg",
    "psycopg_pool": "psycopg-pool",
    "sklearn": "scikit-learn",
}

FIRST_PARTY = {
    "einvoice",
    "taxonomy",
    "thresholds",
    "preprocessor",
    "profiles",
    "classifier",
    "training",
}

DASHBOARD_FIRST_PARTY = FIRST_PARTY | {"dashboard"}


def _runtime_files():
    for root in RUNTIME_ROOTS:
        for path in sorted((ROOT / root).rglob("*.py")):
            relative = path.relative_to(ROOT)
            if any(part in NOT_SHIPPED for part in relative.parts):
                continue
            yield path


def _imported_modules(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module


def _imported_top_level(path):
    for dotted in _imported_modules(path):
        yield dotted.split(".")[0]


def _module_file(dotted: str) -> Path | None:
    base = ROOT / Path(*dotted.split("."))
    for candidate in (base / "__init__.py", base.with_suffix(".py")):
        if candidate.exists():
            return candidate
    return None


def _import_closure(entry_points) -> tuple[set[str], set[str]]:
    seen: set[Path] = set()
    roots: set[str] = set()
    distributions: set[str] = set()
    queue = list(entry_points)
    while queue:
        path = queue.pop()
        if path in seen:
            continue
        seen.add(path)
        for dotted in _imported_modules(path):
            parts = dotted.split(".")
            if parts[0] in DASHBOARD_FIRST_PARTY:
                roots.add(parts[0])
                for depth in range(1, len(parts) + 1):
                    reached = _module_file(".".join(parts[:depth]))
                    if reached:
                        queue.append(reached)
            elif parts[0] not in sys.stdlib_module_names:
                distributions.add(DISTRIBUTION.get(parts[0], parts[0]))
    return roots, distributions


def _dependency_groups() -> dict[str, list]:
    with (ROOT / "pyproject.toml").open("rb") as file:
        return tomllib.load(file)["dependency-groups"]


def _declared_distributions(group: str = "runtime") -> set[str]:
    names = set()
    for entry in _dependency_groups()[group]:
        if isinstance(entry, dict):
            names |= _declared_distributions(entry["include-group"])
            continue
        names.add(re.split(r"[\[<>=!~;\s]", entry, maxsplit=1)[0].lower())
    return names


def _locked(group: str) -> dict[str, str]:
    uv = shutil.which("uv")
    assert uv, "uv is not on PATH; it is in the dev dependency group"
    exported = subprocess.run(
        [
            uv,
            "export",
            "--frozen",
            "--only-group",
            group,
            "--no-emit-project",
            "--no-header",
            "--no-hashes",
            "--no-annotate",
            "--format",
            "requirements.txt",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    pins = {}
    for line in exported.splitlines():
        match = re.match(r"^([A-Za-z0-9._-]+)(?:\[[^\]]*\])?==([^\s;]+)", line)
        if match:
            pins[re.sub(r"[-_.]+", "-", match[1]).lower()] = match[2]
    return pins


def test_the_runtime_requirements_cover_every_import_the_image_ships():
    declared = _declared_distributions()
    needed = set()
    for path in _runtime_files():
        for name in _imported_top_level(path):
            if name in FIRST_PARTY or name in sys.stdlib_module_names:
                continue
            needed.add(DISTRIBUTION.get(name, name))

    missing = sorted(n for n in needed if n.lower() not in declared)
    assert not missing, f"runtime imports not declared in the runtime group: {missing}"


def test_the_dependency_check_would_notice_a_training_package():
    declared = _declared_distributions()

    assert "psycopg" in declared
    assert "pyyaml" in declared
    assert "pandas" not in declared
    assert "torch" not in declared


def test_the_runtime_requirements_are_the_only_declaration():
    development = _dependency_groups()["dev"]

    assert {"include-group": "runtime"} in development
    for duplicated in (
        "psycopg",
        "pyyaml",
        "scikit-learn",
        "joblib",
        "numpy",
        "onnxruntime",
        "tokenizers",
    ):
        entries = [
            entry
            for entry in development
            if isinstance(entry, str) and entry.lower().startswith(duplicated)
        ]
        assert not entries, f"{duplicated} is declared in both groups: {entries}"


def test_the_runtime_lock_carries_no_training_or_dashboard_package():
    locked = set(_locked("runtime"))

    assert {"scikit-learn", "onnxruntime", "psycopg", "anthropic"} <= locked
    assert not locked & {"pandas", "torch", "transformers", "streamlit", "matplotlib"}


def test_the_lock_holds_the_scikit_learn_every_committed_bundle_was_trained_under():
    manifests = sorted((ROOT / "models" / "tier1").glob("*/manifest.json"))
    if not manifests:
        pytest.skip("no tier-1 bundle is committed")
    locked = _locked("runtime")["scikit-learn"]
    trained = {
        manifest.parent.name: json.loads(manifest.read_text(encoding="utf-8"))["libraries"][
            "scikit-learn"
        ]
        for manifest in manifests
    }

    assert set(trained.values()) == {locked}, (
        f"uv.lock pins scikit-learn {locked}, the committed tier-1 bundles were trained "
        f"under {trained}; see docs/runbooks/tier1-model-bundle.md"
    )


def test_only_torch_is_taken_from_the_pytorch_index():
    with (ROOT / "uv.lock").open("rb") as file:
        packages = tomllib.load(file)["package"]
    from_pytorch = sorted(
        {
            package["name"]
            for package in packages
            if urlsplit(package.get("source", {}).get("registry", "")).hostname
            == "download.pytorch.org"
        }
    )

    assert from_pytorch == ["torch"]


def test_the_image_ships_only_the_runtime_packages():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    copied = set(re.findall(r"^COPY (\S+)/ ", dockerfile, flags=re.MULTILINE))

    assert copied == set(RUNTIME_ROOTS)


def test_the_image_excludes_data_and_the_legacy_poc():
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8")

    for path in ("data", "knowledge", ".venv", "*.csv", "*.xlsx"):
        assert path in ignored, f"{path} is not excluded from the build context"


def _dockerignore_pattern(pattern: str) -> re.Pattern:
    parts = []
    for piece in re.split(r"(\*\*/?|\*|\?)", pattern.strip("/")):
        if piece.startswith("**"):
            parts.append("(?:.*/)?" if piece.endswith("/") else ".*")
        elif piece == "*":
            parts.append("[^/]*")
        elif piece == "?":
            parts.append("[^/]")
        else:
            parts.append(re.escape(piece))
    return re.compile("".join(parts))


def _in_build_context(relative: str) -> bool:
    rules = []
    for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rules.append((line.startswith("!"), _dockerignore_pattern(line.lstrip("!"))))
    pieces = relative.split("/")
    candidates = ["/".join(pieces[: n + 1]) for n in range(len(pieces))]
    included = True
    for negated, pattern in rules:
        if any(pattern.fullmatch(candidate) for candidate in candidates):
            included = negated
    return included


def test_the_build_context_reader_follows_the_last_matching_rule():
    assert not _in_build_context("data/procurement.csv")
    assert not _in_build_context("einvoice/tests/test_cli.py")
    assert not _in_build_context("einvoice/cli/__pycache__/commands.cpython-314.pyc")
    assert not _in_build_context("profiles/example/fixtures/smoke-items.jsonl")
    assert _in_build_context("einvoice/cli/commands.py")
    assert _in_build_context("profiles/example/pack.yaml")


def test_the_image_context_ships_the_llm_prompt_files_and_no_other_guideline():
    from profiles.pack import DEFAULT_PACK, MANIFEST, load_pack

    shipped = []
    for manifest in sorted((ROOT / "profiles").glob(f"*/{MANIFEST}")):
        pack = load_pack(manifest.parent)
        root = manifest.parent.relative_to(ROOT).as_posix()
        shipped.append(f"{root}/{MANIFEST}")
        if pack.llm_prompt is not None:
            prompt = yaml.safe_load(pack.llm_prompt.read_text(encoding="utf-8"))
            shipped.append(f"{root}/{pack.llm_prompt.name}")
            shipped += [f"{root}/{prompt[key]}" for key in ("excerpts", "rule")]
    assert f"{DEFAULT_PACK}/llm_prompt.yaml" in shipped

    for relative in shipped:
        assert (ROOT / relative).is_file(), f"{relative} is named but absent"
        assert _in_build_context(relative), f"{relative} is left out of the image"
    for folder in ("guidelines", "fixtures", "tests"):
        assert not _in_build_context(f"{DEFAULT_PACK}/{folder}/any.yaml")
        for path in (ROOT / "profiles").glob(f"*/{folder}/**/*"):
            if path.is_file():
                relative = path.relative_to(ROOT).as_posix()
                assert not _in_build_context(relative), f"{relative} is in the image"


def test_the_image_bakes_in_no_model_weights():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    for pattern in (".gguf", ".joblib", "ADD http", "curl ", "wget "):
        assert pattern not in dockerfile, f"the image fetches or bakes an artifact: {pattern}"


def test_the_image_does_not_run_as_root():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    users = re.findall(r"^USER (\S+)", dockerfile, flags=re.MULTILINE)

    assert users, "no USER directive: the container would reach the database as root"
    assert users[-1] != "root"


def test_the_entrypoint_is_the_cli():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert 'ENTRYPOINT ["python", "-m", "einvoice"]' in dockerfile


IMAGE = os.environ.get("EINVOICE_TEST_IMAGE")
needs_image = pytest.mark.skipif(
    not IMAGE, reason="set EINVOICE_TEST_IMAGE to a built tag to run the image tests"
)


@pytest.mark.docker
@needs_image
def test_the_image_runs_the_cli():
    result = subprocess.run(
        ["docker", "run", "--rm", IMAGE, "config", "show"],
        capture_output=True,
        text=True,
        check=True,
    )

    assert "EINVOICE_DSN" in result.stdout


@pytest.mark.docker
@needs_image
@pytest.mark.parametrize(
    "command",
    [
        "classify-batch",
        "migrate",
        "ingest",
        "classify",
        "janitor",
        "config",
        "taxonomy",
        "threshold-policy",
    ],
)
def test_every_command_is_importable_inside_the_image(command):
    result = subprocess.run(
        ["docker", "run", "--rm", IMAGE, command, "--help"],
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.returncode == 0


@pytest.mark.docker
@needs_image
def test_the_image_reports_its_own_tag():
    result = subprocess.run(
        ["docker", "run", "--rm", IMAGE, "config", "show"],
        capture_output=True,
        text=True,
        check=True,
    )

    assert "EINVOICE_IMAGE_TAG" in result.stdout
    assert "(unset)" not in [
        line.split()[-2]
        for line in result.stdout.splitlines()
        if line.startswith("EINVOICE_IMAGE_TAG")
    ]


import yaml

COMPOSE = ROOT / "compose.yaml"


def _compose():
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


def test_postgres_keeps_its_data_in_a_named_volume():
    mounts = _compose()["services"]["postgres"]["volumes"]

    assert any(m.startswith("einvoice_pgdata:") for m in mounts)


def _postgres_parameters() -> dict[str, str]:
    command = _compose()["services"]["postgres"]["command"]
    assert command[0] == "postgres"
    flags, assignments = command[1::2], command[2::2]
    assert set(flags) == {"-c"} and len(flags) == len(assignments)
    return dict(assignment.split("=", 1) for assignment in assignments)


def test_postgres_takes_every_sizing_setting_from_env_with_its_mid_host_default():
    from einvoice.setup.postgres_sizing import FIXED_PARAMETERS, SETTINGS

    parameters = _postgres_parameters()

    for setting in SETTINGS:
        assert parameters.pop(setting.parameter) == f"${{{setting.variable}:-{setting.default}}}"
    assert parameters == dict(FIXED_PARAMETERS)


def test_postgres_loads_pg_stat_statements_and_a_fresh_volume_creates_it():
    assert "pg_stat_statements" in _postgres_parameters()["shared_preload_libraries"]
    mounts = _compose()["services"]["postgres"]["volumes"]
    initdb = [m for m in mounts if m.endswith(":/docker-entrypoint-initdb.d:ro")]
    assert len(initdb) == 1
    directory = ROOT / initdb[0].split(":", 1)[0]
    scripts = sorted(directory.glob("*.sql"))
    assert [p.read_text(encoding="utf-8").strip() for p in scripts] == [
        "CREATE EXTENSION IF NOT EXISTS pg_stat_statements;"
    ]


def test_no_migration_creates_an_extension():
    migrations = ROOT / "einvoice/adapters/postgres/migrations"

    for path in sorted(migrations.glob("*.sql")):
        assert "CREATE EXTENSION" not in path.read_text(encoding="utf-8").upper(), (
            f"{path.name} creates an extension, which fails where the role may not"
        )


def _mount_strings(service) -> list[str]:
    strings = []
    for mount in service.get("volumes", []):
        if isinstance(mount, str):
            strings.append(mount)
        else:
            strings.extend(str(value) for value in mount.values())
    return strings


def test_the_einvoice_service_can_reach_the_smoke_fixture():
    service = _compose()["services"]["einvoice"]
    mounts = _mount_strings(service)

    assert FIXTURE_MOUNT in mounts, (
        "the einvoice service cannot see profiles/example/fixtures/ at /app, so acceptance "
        f"criterion 1 fails on a missing input file; mounts are {mounts}"
    )
    assert FIXTURE.exists(), f"{FIXTURE} is mounted but absent from the repository"


def test_no_service_mounts_the_docker_socket():
    for name, service in _compose()["services"].items():
        for mount in _mount_strings(service):
            assert "docker.sock" not in mount, f"{name} mounts the Docker socket"


def test_the_docker_socket_guard_catches_both_mount_syntaxes():
    compact = {"volumes": ["/var/run/docker.sock:/var/run/docker.sock"]}
    long_form = {
        "volumes": [
            {"type": "bind", "source": "/var/run/docker.sock", "target": "/var/run/docker.sock"}
        ]
    }

    for service in (compact, long_form):
        assert any("docker.sock" in mount for mount in _mount_strings(service))


def test_the_network_and_volumes_are_named_explicitly():
    compose = _compose()

    assert compose["networks"]["einvoice_net"]["name"] == "einvoice_net"
    assert compose["volumes"]["einvoice_pgdata"]["name"] == "einvoice_pgdata"


def test_up_starts_postgres_and_the_worker_and_nothing_else():
    compose = _compose()
    unprofiled = {name for name, svc in compose["services"].items() if "profiles" not in svc}
    assert unprofiled == {"postgres", "worker"}


def test_the_worker_runs_the_worker_command():
    from einvoice.cli import HANDLERS

    worker = _compose()["services"]["worker"]
    assert worker["command"] == ["worker"]
    assert "worker" in HANDLERS


def test_the_worker_restarts_and_gets_a_grace_period():
    worker = _compose()["services"]["worker"]
    assert worker["restart"] == "unless-stopped"
    assert worker["stop_grace_period"] == "120s"


def test_the_worker_healthcheck_reads_the_heartbeat():
    check = _compose()["services"]["worker"]["healthcheck"]
    assert "/tmp/einvoice-worker-heartbeat" in " ".join(check["test"])
    assert "-mmin -10" in " ".join(check["test"])


def test_models_are_bind_mounted_read_only_for_every_job_service():
    compose = _compose()
    for name in ("worker", "einvoice"):
        assert "./models:/models:ro" in compose["services"][name]["volumes"]


def test_no_named_models_volume_remains():
    assert "einvoice_models" not in COMPOSE.read_text(encoding="utf-8")
    assert not (ROOT / "deploy" / "onprem").exists()


def test_postgres_declares_a_healthcheck():
    assert "healthcheck" in _compose()["services"]["postgres"]


def test_the_demo_loader_is_not_part_of_the_delivered_pipeline():
    service = _compose()["services"]["demo-loader"]

    assert service.get("profiles") == ["demo"]


def test_the_demo_loader_can_import_the_package_it_runs_on():
    service = _compose()["services"]["demo-loader"]

    assert service["environment"]["PYTHONPATH"] == "/app"
    assert service["entrypoint"] == ["python", "/demo/load_landing.py"]


def test_the_demo_loader_reaches_both_the_script_and_the_fixture():
    service = _compose()["services"]["demo-loader"]
    mounts = _mount_strings(service)

    assert "./deploy/demo:/demo:ro" in mounts, mounts
    assert FIXTURE_MOUNT in mounts, mounts


def test_the_pipeline_service_carries_no_demonstration_harness():
    mounts = _mount_strings(_compose()["services"]["einvoice"])

    assert not any("/demo" in mount for mount in mounts), mounts


def test_every_job_service_reads_the_same_env_file_the_worker_reads():
    compose = _compose()

    for name in ("worker", "einvoice", "demo-loader"):
        assert compose["services"][name]["env_file"] == ".env"


def test_no_service_is_a_scheduler():
    text = COMPOSE.read_text(encoding="utf-8").lower()

    for scheduler in ("cron", "ofelia", "swarm-cronjob"):
        assert scheduler not in text


def test_the_env_template_does_not_blank_the_image_tag():
    text = (ROOT / ".env.example").read_text(encoding="utf-8")

    assert not re.search(r"^EINVOICE_IMAGE_TAG=", text, flags=re.MULTILINE)


DASHBOARD = ROOT / "dashboard"


def test_the_dashboard_does_not_start_with_the_stack():
    service = _compose()["services"]["dashboard"]

    assert "dashboard" in service.get("profiles", [])


def test_the_dashboard_is_not_published_to_the_network():
    service = _compose()["services"]["dashboard"]

    for mapping in service.get("ports", []):
        assert str(mapping).startswith("127.0.0.1:"), (
            f"dashboard port {mapping} is reachable off-host and the page has no auth"
        )


def test_the_dashboard_is_not_in_the_runtime_image():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "dashboard" not in dockerfile
    assert "streamlit" not in _locked("runtime")
    assert "pandas" not in _declared_distributions()


def test_the_dashboard_requirements_cover_every_import_it_ships():
    declared = _declared_distributions("dashboard")
    _, needed = _import_closure(sorted(DASHBOARD.rglob("*.py")))

    assert needed <= declared, f"undeclared: {sorted(needed - declared)}"


def test_the_dashboard_image_ships_what_its_imports_reach():
    dockerfile = (ROOT / "Dockerfile.dashboard").read_text(encoding="utf-8")
    copied = set(re.findall(r"^COPY (\S+)/ ", dockerfile, flags=re.MULTILINE))
    reached, _ = _import_closure(sorted(DASHBOARD.rglob("*.py")))

    assert reached | {"dashboard"} <= copied, (
        f"the dashboard image does not ship {sorted((reached | {'dashboard'}) - copied)}"
    )
    assert "PYTHONPATH=/app" in dockerfile, (
        "the copied roots are not importable: streamlit's sys.path holds /app/dashboard, not /app"
    )


def test_the_import_walk_follows_ancestor_packages():
    reached, needed = _import_closure(sorted(DASHBOARD.rglob("*.py")))
    named_directly = {
        dotted.split(".")[0]
        for path in DASHBOARD.rglob("*.py")
        for dotted in _imported_modules(path)
    }

    assert "taxonomy" not in named_directly
    assert "taxonomy" in reached
    assert "pyyaml" in needed


DASHBOARD_IMAGE = os.environ.get("EINVOICE_TEST_DASHBOARD_IMAGE")
needs_dashboard_image = pytest.mark.skipif(
    not DASHBOARD_IMAGE,
    reason="set EINVOICE_TEST_DASHBOARD_IMAGE to a built tag to run the image tests",
)


@pytest.mark.docker
@needs_dashboard_image
def test_the_dashboard_image_imports_the_whole_page():
    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--entrypoint",
            "python",
            DASHBOARD_IMAGE,
            "-P",
            "-c",
            "import dashboard.app",
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_the_dashboard_holds_no_sql():
    for path in sorted(DASHBOARD.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        for mechanism in (".execute(", ".cursor(", "import psycopg"):
            assert mechanism not in source, (
                f"{path.name} reaches the database outside the metrics store: {mechanism}"
            )
