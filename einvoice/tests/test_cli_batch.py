from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path

import pytest

from einvoice.cli import main
from einvoice.tests._cli_helpers import POLICY, TAXONOMY, _write_csv


def test_an_item_with_no_value_follows_the_policy_by_default(tmp_path: Path) -> None:
    path = tmp_path / "in.csv"
    path.write_text("description\nACEITE DE OLIVA\n", encoding="utf-8")
    output = tmp_path / "out.csv"

    main(
        [
            "classify-batch",
            "--input",
            str(path),
            "--output",
            str(output),
            "--taxonomy",
            TAXONOMY,
            "--policy",
            POLICY,
            "--no-tier3",
        ]
    )

    rows = list(csv.DictReader(output.open(encoding="utf-8")))
    assert [r["threshold_band_id"] for r in rows] == ["standard"]


def test_strict_unknown_value_holds_that_item_to_the_top_band(tmp_path: Path) -> None:
    path = tmp_path / "in.csv"
    path.write_text("description\nACEITE DE OLIVA\n", encoding="utf-8")
    output = tmp_path / "out.csv"

    main(
        [
            "classify-batch",
            "--input",
            str(path),
            "--output",
            str(output),
            "--taxonomy",
            TAXONOMY,
            "--policy",
            POLICY,
            "--no-tier3",
            "--strict-unknown-value",
        ]
    )

    rows = list(csv.DictReader(output.open(encoding="utf-8")))
    assert [r["threshold_band_id"] for r in rows] == ["critical"]


def test_strict_unknown_value_leaves_a_row_that_carries_a_value_alone(tmp_path: Path) -> None:
    path = tmp_path / "in.csv"
    path.write_text("description,line_value\nACEITE,100\n", encoding="utf-8")
    output = tmp_path / "out.csv"

    main(
        [
            "classify-batch",
            "--input",
            str(path),
            "--output",
            str(output),
            "--taxonomy",
            TAXONOMY,
            "--policy",
            POLICY,
            "--no-tier3",
            "--strict-unknown-value",
        ]
    )

    rows = list(csv.DictReader(output.open(encoding="utf-8")))
    assert [r["threshold_band_id"] for r in rows] == ["low"]


def test_default_tiers_can_omit_tier_two() -> None:
    from einvoice.classifiers import StubClassifier
    from einvoice.tiers import default_tiers

    stub = StubClassifier(name="t1", version="1", taxonomy_version="v1", categories=["a", "b"])
    specs = default_tiers(stub)

    assert [spec.name for spec in specs] == ["tier1"]
    assert specs[0].threshold == "tau1"


def test_default_tiers_still_builds_all_three() -> None:
    from einvoice.classifiers import StubClassifier
    from einvoice.tiers import default_tiers

    def stub(n: str) -> StubClassifier:
        return StubClassifier(name=n, version="1", taxonomy_version="v1", categories=["a", "b"])

    specs = default_tiers(stub("1"), stub("2"), stub("3"))

    assert [spec.name for spec in specs] == ["tier1", "tier2", "tier3"]


def _input_file(tmp_path: Path, n: int = 40) -> str:
    return _write_csv(
        tmp_path / "in.csv",
        [
            {"description": f"articulo numero {i}", "line_value": str(100 * (i + 1))}
            for i in range(n)
        ],
        ["description", "line_value"],
    )


def _read(path: Path | str) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_cli_classifies_a_file_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _input_file(tmp_path)
    out = tmp_path / "out.csv"

    exit_code = main(
        [
            "classify-batch",
            "--input",
            source,
            "--output",
            str(out),
            "--taxonomy",
            TAXONOMY,
            "--policy",
            POLICY,
            "--tier1-confidence",
            "0.95,1.0",
        ]
    )

    assert exit_code == 0
    rows = _read(out)
    assert len(rows) == 40
    assert all(r["state"] == "DONE" for r in rows)
    assert all(r["final_category"] for r in rows)
    assert all(r["threshold_policy_version"] == "v1" for r in rows)

    summary = capsys.readouterr().out
    assert "by final_source" in summary
    assert "by threshold band" in summary


def test_cli_output_is_byte_identical_across_runs(tmp_path: Path) -> None:
    source = _input_file(tmp_path)
    first, second = tmp_path / "a.csv", tmp_path / "b.csv"

    for out in (first, second):
        main(
            [
                "classify-batch",
                "--input",
                source,
                "--output",
                str(out),
                "--taxonomy",
                TAXONOMY,
                "--policy",
                POLICY,
                "--tier1-confidence",
                "0.6,0.9",
            ]
        )

    assert first.read_bytes() == second.read_bytes()


def test_a_declining_tier1_shifts_work_to_later_tiers(tmp_path: Path) -> None:
    source = _input_file(tmp_path)
    accepting, declining = tmp_path / "acc.csv", tmp_path / "dec.csv"

    main(
        [
            "classify-batch",
            "--input",
            source,
            "--output",
            str(accepting),
            "--taxonomy",
            TAXONOMY,
            "--policy",
            POLICY,
            "--tier1-confidence",
            "0.95,1.0",
        ]
    )
    main(
        [
            "classify-batch",
            "--input",
            source,
            "--output",
            str(declining),
            "--taxonomy",
            TAXONOMY,
            "--policy",
            POLICY,
            "--tier1-confidence",
            "0.0,0.2",
            "--tier2-confidence",
            "0.95,1.0",
        ]
    )

    accepting_sources = {r["final_source"] for r in _read(accepting)}
    declining_sources = {r["final_source"] for r in _read(declining)}

    assert accepting_sources <= {"tier1", "cache"}
    assert "tier2" in declining_sources
    assert "tier1" not in declining_sources


def test_no_tier3_defers_instead_of_marking_low_confidence(tmp_path: Path) -> None:
    source = _input_file(tmp_path)
    out = tmp_path / "out.csv"

    main(
        [
            "classify-batch",
            "--input",
            source,
            "--output",
            str(out),
            "--taxonomy",
            TAXONOMY,
            "--policy",
            POLICY,
            "--no-tier3",
            "--tier1-confidence",
            "0.0,0.1",
            "--tier2-confidence",
            "0.0,0.1",
        ]
    )

    assert {r["state"] for r in _read(out)} == {"AWAITING_TIER3"}


def test_numeric_only_descriptions_are_short_circuited(tmp_path: Path) -> None:
    source = _write_csv(
        tmp_path / "in.csv",
        [{"description": "12345"}, {"description": "ACEITE"}],
        ["description"],
    )
    out = tmp_path / "out.csv"

    main(
        [
            "classify-batch",
            "--input",
            source,
            "--output",
            str(out),
            "--taxonomy",
            TAXONOMY,
            "--policy",
            POLICY,
            "--tier1-confidence",
            "0.95,1.0",
        ]
    )

    rows = _read(out)
    assert rows[0]["state"] == "UNCLASSIFIABLE_NUMERIC"
    assert rows[1]["state"] == "DONE"


def test_repeated_descriptions_are_served_from_cache(tmp_path: Path) -> None:
    source = _write_csv(
        tmp_path / "in.csv",
        [{"description": "ACEITE DE OLIVA"} for _ in range(5)],
        ["description"],
    )
    out = tmp_path / "out.csv"

    main(
        [
            "classify-batch",
            "--input",
            source,
            "--output",
            str(out),
            "--taxonomy",
            TAXONOMY,
            "--policy",
            POLICY,
            "--tier1-confidence",
            "0.95,1.0",
        ]
    )

    sources = [r["final_source"] for r in _read(out)]
    assert sources[0] == "tier1"
    assert set(sources[1:]) == {"cache"}


def test_cache_mode_off_reclassifies_every_repeated_description(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _write_csv(
        tmp_path / "in.csv",
        [{"description": "ACEITE DE OLIVA"} for _ in range(5)],
        ["description"],
    )
    out = tmp_path / "out.csv"

    main(
        [
            "classify-batch",
            "--input",
            source,
            "--output",
            str(out),
            "--taxonomy",
            TAXONOMY,
            "--policy",
            POLICY,
            "--tier1-confidence",
            "0.95,1.0",
            "--cache-mode",
            "off",
        ]
    )

    assert [r["final_source"] for r in _read(out)] == ["tier1"] * 5
    summary = capsys.readouterr().out
    assert "cache: off" in summary
    assert "entries: 0" in summary


def test_cli_rejects_an_unknown_cache_mode(tmp_path: Path) -> None:
    source = _input_file(tmp_path, n=1)

    with pytest.raises(SystemExit):
        main(
            [
                "classify-batch",
                "--input",
                source,
                "--output",
                str(tmp_path / "out.csv"),
                "--taxonomy",
                TAXONOMY,
                "--policy",
                POLICY,
                "--cache-mode",
                "sometimes",
            ]
        )


def test_cli_rejects_an_unknown_normalization(tmp_path: Path) -> None:
    source = _input_file(tmp_path, n=1)

    with pytest.raises(SystemExit, match=r"unknown normalization .nope."):
        main(
            [
                "classify-batch",
                "--input",
                source,
                "--output",
                str(tmp_path / "o.csv"),
                "--taxonomy",
                TAXONOMY,
                "--policy",
                POLICY,
                "--normalization",
                "nope",
            ]
        )


def test_cli_rejects_a_malformed_confidence_range(tmp_path: Path) -> None:
    source = _input_file(tmp_path, n=1)

    with pytest.raises(SystemExit):
        main(
            [
                "classify-batch",
                "--input",
                source,
                "--output",
                str(tmp_path / "o.csv"),
                "--taxonomy",
                TAXONOMY,
                "--policy",
                POLICY,
                "--tier1-confidence",
                "0.9",
            ]
        )


def test_classify_batch_without_a_model_still_uses_the_stub(tmp_path: Path) -> None:
    output = tmp_path / "out.csv"
    main(
        [
            "classify-batch",
            "--input",
            "profiles/example/fixtures/smoke-items.jsonl",
            "--output",
            str(output),
            "--taxonomy",
            TAXONOMY,
            "--policy",
            POLICY,
            "--no-tier3",
        ]
    )

    assert "stub-tier1" in output.read_text(encoding="utf-8")


def test_classify_batch_runs_a_bundle_when_given_one(tmp_path: Path, tier1_bundle: Path) -> None:
    output = tmp_path / "out.csv"
    exit_code = main(
        [
            "classify-batch",
            "--input",
            "profiles/example/fixtures/smoke-items.jsonl",
            "--output",
            str(output),
            "--taxonomy",
            TAXONOMY,
            "--policy",
            POLICY,
            "--tier1-model",
            str(tier1_bundle),
            "--no-tier2",
            "--no-tier3",
        ]
    )

    assert exit_code == 0
    text = output.read_text(encoding="utf-8")
    assert tier1_bundle.name in text, "the bundle's version is not recorded on results"
    assert "stub-tier1" not in text


def test_a_bundle_built_under_another_normalization_is_refused(
    tmp_path: Path, tier1_bundle: Path
) -> None:
    from einvoice.bundles import BundleError

    with pytest.raises(BundleError, match="normalization"):
        main(
            [
                "classify-batch",
                "--input",
                "profiles/example/fixtures/smoke-items.jsonl",
                "--output",
                str(tmp_path / "out.csv"),
                "--taxonomy",
                TAXONOMY,
                "--policy",
                POLICY,
                "--tier1-model",
                str(tier1_bundle),
                "--normalization",
                "aggressive",
                "--no-tier2",
                "--no-tier3",
            ]
        )


def test_a_bundle_for_another_taxonomy_is_refused_before_any_item_is_read(
    tmp_path: Path, tier1_bundle: Path
) -> None:
    from einvoice.bundles import BundleError

    other = tmp_path / "taxonomy_v2.yaml"
    other.write_text(
        "version: v2\n"
        "categories:\n"
        "- id: animales_vivos\n"
        "  source_code: 1\n"
        "  name: Animales vivos\n"
        "  description: Animales vivos\n",
        encoding="utf-8",
    )

    with pytest.raises(BundleError, match="taxonomy"):
        main(
            [
                "classify-batch",
                "--input",
                "profiles/example/fixtures/smoke-items.jsonl",
                "--output",
                str(tmp_path / "out.csv"),
                "--tier1-model",
                str(tier1_bundle),
                "--taxonomy",
                str(other),
                "--policy",
                POLICY,
                "--no-tier3",
            ]
        )

    assert not (tmp_path / "out.csv").exists()


INTAKE_RULES = "profiles/example/intake_rules/v1.yaml"


TEMPLATE_ROWS = [
    {
        "description": "Cargo por servicio mensual 000001234567890 Fecha:2026/03/11",
        "line_value": "100",
    },
    {
        "description": "Comision por tarjeta 000001234567891 Fecha:2025/06/17",
        "line_value": "900000",
    },
    {"description": "aceite de oliva", "line_value": "100"},
    {"description": "12345", "line_value": "100"},
]


def _batch(tmp_path: Path, *extra: str) -> list[dict[str, str]]:
    source = _write_csv(tmp_path / "in.csv", TEMPLATE_ROWS, ["description", "line_value"])
    out = tmp_path / "out.csv"
    main(
        [
            "classify-batch",
            "--input",
            source,
            "--output",
            str(out),
            "--taxonomy",
            TAXONOMY,
            "--policy",
            POLICY,
            *extra,
        ]
    )
    return _read(out)


def test_classify_batch_labels_templates_by_rule_when_given_rules(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = _batch(tmp_path, "--intake-rules", INTAKE_RULES)

    assert [r["final_source"] for r in rows[:2]] == ["intake_rule", "intake_rule"]
    assert {r["final_category"] for r in rows[:2]} == {"servicios_financieros_y_de_seguros"}
    assert all(r["state"] == "DONE" for r in rows[:2])
    assert json.loads(rows[0]["model_versions"]) == {"intake_rule": "v1"}
    assert rows[2]["final_source"] != "intake_rule"
    assert rows[3]["final_source"] == "numeric_fallback"
    assert "intake rules: v1" in capsys.readouterr().out


def test_classify_batch_reads_the_rules_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EINVOICE_INTAKE_RULES", INTAKE_RULES)

    rows = _batch(tmp_path)

    assert rows[0]["final_source"] == "intake_rule"


def test_classify_batch_runs_no_rules_unless_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("EINVOICE_INTAKE_RULES", raising=False)

    rows = _batch(tmp_path)

    assert "intake_rule" not in {r["final_source"] for r in rows}
    assert "intake rules" not in capsys.readouterr().out


FIXTURE = (
    Path(__file__).resolve().parents[2] / "profiles" / "example" / "fixtures" / "smoke-items.jsonl"
)


def test_the_smoke_fixture_runs_a_full_classification_cycle(tmp_path: Path) -> None:
    output = tmp_path / "predictions.jsonl"

    assert main(["classify-batch", "--input", str(FIXTURE), "--output", str(output)]) == 0

    written = [line for line in output.read_text(encoding="utf-8").splitlines() if line]
    source = [line for line in FIXTURE.read_text(encoding="utf-8").splitlines() if line]
    assert len(written) == len(source)
    assert len(source) >= 5

    rows = [json.loads(line) for line in written]

    assert len({row["threshold_band_id"] for row in rows}) > 1
    assert "numeric_fallback" in {row["final_source"] for row in rows}


DEMO_FIXTURE = (
    Path(__file__).resolve().parents[2] / "profiles" / "example" / "fixtures" / "demo-landing.jsonl"
)


def test_the_demo_fixture_carries_every_property_the_walkthrough_shows() -> None:
    from einvoice.normalize import CONSERVATIVE, is_numeric_only, normalize
    from thresholds.routing import resolve_thresholds
    from thresholds.schema import load_policy

    rows = [
        json.loads(line)
        for line in DEMO_FIXTURE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 10

    keys = {(row["invoice_id"], row["line_no"]) for row in rows}
    assert len(keys) == len(rows), "a repeated natural key collapses two rows into one item"

    policy = load_policy("profiles/example/thresholds/v1.yaml")
    bands = {
        resolve_thresholds(
            policy,
            Decimal(str(row["line_value"])) if "line_value" in row else None,
            row.get("currency"),
        ).band_id
        for row in rows
    }
    assert len(bands) >= 3

    assert sum(1 for row in rows if is_numeric_only(row["description"])) == 1
    assert any("line_value" not in row for row in rows)
    assert any(row.get("currency") not in (None, policy.currency) for row in rows)
    assert any(row.get("seller_activity_code") for row in rows)

    normalized = [normalize(row["description"], CONSERVATIVE) for row in rows]
    assert len(set(normalized)) == len(rows) - 1, (
        "exactly one pair of rows must share a normalized cache key, so the "
        "walkthrough's cache section has a hit to show"
    )


MODELS_ROOT = Path(__file__).resolve().parents[2] / "models"


def _the_one_dir(root: Path, *, weight_file: str) -> Path | None:
    if not root.is_dir():
        return None
    dirs = [p for p in root.iterdir() if p.is_dir()]
    if len(dirs) != 1:
        return None
    return dirs[0] if (dirs[0] / weight_file).exists() else None


def _embedding_dir_for(tier2_index_dir: Path) -> Path | None:
    manifest = json.loads((tier2_index_dir / "manifest.json").read_text(encoding="utf-8"))
    model_id = manifest["embedding_model_id"]
    embedding_root = MODELS_ROOT / "embedding"
    if not embedding_root.is_dir():
        return None
    for candidate in embedding_root.iterdir():
        if not candidate.is_dir():
            continue
        candidate_manifest = json.loads((candidate / "manifest.json").read_text(encoding="utf-8"))
        if candidate_manifest.get("model_id") == model_id and (candidate / "model.onnx").exists():
            return candidate
    return None


def test_the_demo_fixture_escalates_at_least_one_row_to_tier_three(tmp_path: Path) -> None:
    tier1_model = _the_one_dir(MODELS_ROOT / "tier1", weight_file="pipeline.joblib")
    tier2_index = _the_one_dir(MODELS_ROOT / "tier2", weight_file="embeddings.npy")
    embedding_model = _embedding_dir_for(tier2_index) if tier2_index else None
    if tier1_model is None or tier2_index is None or embedding_model is None:
        pytest.skip(
            "a trained tier-1 bundle and tier-2 index are not both present in this checkout"
        )

    output = tmp_path / "demo-out.jsonl"
    code = main(
        [
            "classify-batch",
            "--input",
            str(DEMO_FIXTURE),
            "--output",
            str(output),
            "--tier1-model",
            str(tier1_model),
            "--tier2-index",
            str(tier2_index),
            "--embedding-model",
            str(embedding_model),
            "--no-tier3",
        ]
    )
    assert code == 0

    rows = [
        json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert any(row["state"] == "AWAITING_TIER3" for row in rows)
