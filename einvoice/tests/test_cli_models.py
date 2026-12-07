from __future__ import annotations

import json
import signal
from datetime import UTC
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from einvoice import cli, jobs
from einvoice.adapters.postgres.items import PostgresItemStore
from einvoice.adapters.postgres.reference import PostgresAuditLog
from einvoice.cache import InMemoryCache
from einvoice.cascade import build_item_classifier
from einvoice.classifiers import StubClassifier
from einvoice.cli import main
from einvoice.cli import pipeline as cli_pipeline
from einvoice.tests._cli_helpers import POLICY, TAXONOMY, _stub_tier3
from einvoice.tiers import TierSpec
from einvoice.types import Item, ItemState
from thresholds.schema import load_policy

if TYPE_CHECKING:
    from psycopg_pool import ConnectionPool


class _StubEmbeddingModel:
    def verify_artifacts(self) -> None:
        pass

    def verify_probes(self, probes: object) -> None:
        pass


class TestTier2Commands:
    def test_the_parser_offers_build_and_evaluate(self) -> None:
        parser = cli.build_parser()

        assert (
            parser.parse_args(
                ["tier2", "build", "--corpus", "c.csv", "--out", "o", "--embedding-model", "m"]
            ).subcommand
            == "build"
        )
        assert (
            parser.parse_args(
                ["tier2", "evaluate", "--index", "i", "--embedding-model", "m"]
            ).subcommand
            == "evaluate"
        )

    def test_an_index_without_an_embedding_model_is_refused(self, tmp_path: Path) -> None:
        args = cli.build_parser().parse_args(
            [
                "classify-batch",
                "--input",
                "in.jsonl",
                "--output",
                "out.csv",
                "--tier2-index",
                str(tmp_path),
            ]
        )
        args.embedding_model = None

        with pytest.raises(SystemExit, match="--embedding-model"):
            cli.classify_batch(args)

    def test_a_typed_index_together_with_no_tier2_is_refused(self, tmp_path: Path) -> None:
        args = cli.build_parser().parse_args(
            [
                "classify-batch",
                "--input",
                "in.jsonl",
                "--output",
                "out.csv",
                "--tier2-index",
                str(tmp_path),
                "--embedding-model",
                str(tmp_path),
                "--no-tier2",
            ]
        )

        with pytest.raises(SystemExit, match="--no-tier2"):
            cli.classify_batch(args)

    def test_no_tier2_wins_over_an_index_the_environment_supplied(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EINVOICE_TIER2_INDEX", str(tmp_path / "index"))
        monkeypatch.setenv("EINVOICE_EMBEDDING_MODEL", str(tmp_path / "model"))
        output = tmp_path / "out.csv"

        code = cli.main(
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
                "--no-tier2",
                "--no-tier3",
            ]
        )

        assert code == 0
        assert "stub-tier2" not in output.read_text(encoding="utf-8")

    def test_evaluate_without_an_embedding_model_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EINVOICE_EMBEDDING_MODEL", raising=False)
        args = cli.build_parser().parse_args(["tier2", "evaluate", "--index", str(tmp_path)])

        with pytest.raises(SystemExit, match="tier2 evaluate needs --embedding-model"):
            cli.tier2_evaluate_command(args)

    def test_a_corpus_label_the_taxonomy_does_not_carry_is_refused_not_raised(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "einvoice.embeddings.read_embedding_model", lambda path: _StubEmbeddingModel()
        )
        monkeypatch.setattr(
            "einvoice.embeddings.OnnxTextEncoder", lambda model, threads=None: object()
        )
        corpus = tmp_path / "corpus.csv"
        corpus.write_text("description,category\narroz,1\n", encoding="utf-8")
        args = cli.build_parser().parse_args(
            [
                "tier2",
                "build",
                "--corpus",
                str(corpus),
                "--out",
                str(tmp_path / "out"),
                "--embedding-model",
                str(tmp_path / "model"),
                "--taxonomy",
                TAXONOMY,
            ]
        )

        with pytest.raises(SystemExit, match="does not carry as a category id"):
            cli.tier2_build_command(args)

    def test_fractions_that_leave_no_remainder_are_refused_not_raised(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "einvoice.embeddings.read_embedding_model", lambda path: _StubEmbeddingModel()
        )
        monkeypatch.setattr(
            "einvoice.embeddings.OnnxTextEncoder", lambda model, threads=None: object()
        )
        corpus = tmp_path / "corpus.csv"
        corpus.write_text(
            "description,category\narroz blanco de primera calidad,animales_vivos\n",
            encoding="utf-8",
        )
        args = cli.build_parser().parse_args(
            [
                "tier2",
                "build",
                "--corpus",
                str(corpus),
                "--out",
                str(tmp_path / "out"),
                "--embedding-model",
                str(tmp_path / "model"),
                "--taxonomy",
                TAXONOMY,
                "--calibration-fraction",
                "0.6",
                "--holdout-fraction",
                "0.5",
            ]
        )

        with pytest.raises(SystemExit, match="leave a remainder"):
            cli.tier2_build_command(args)

    def test_the_placeholder_still_runs_when_no_index_is_configured(self, tmp_path: Path) -> None:
        output = tmp_path / "out.csv"
        code = cli.main(
            [
                "classify-batch",
                "--input",
                "profiles/example/fixtures/smoke-items.jsonl",
                "--output",
                str(output),
            ]
        )

        assert code == 0
        assert output.exists()


class TestTier3Commands:
    def test_the_parser_offers_build(self) -> None:
        parser = cli.build_parser()

        assert (
            parser.parse_args(["tier3", "build", "--export", "e", "--out", "o"]).subcommand
            == "build"
        )

    def test_an_export_directory_with_no_export_record_is_refused_not_raised(
        self, tmp_path: Path
    ) -> None:
        export = tmp_path / "export"
        export.mkdir(parents=True)
        args = cli.build_parser().parse_args(
            [
                "tier3",
                "build",
                "--export",
                str(export),
                "--out",
                str(tmp_path / "out"),
                "--taxonomy",
                TAXONOMY,
            ]
        )

        with pytest.raises(SystemExit, match="does not exist"):
            cli.tier3_build_command(args)

    def test_the_parser_offers_evaluate(self) -> None:
        parser = cli.build_parser()

        assert parser.parse_args(["tier3", "evaluate", "--model", "m"]).subcommand == "evaluate"

    def test_a_tier2_index_without_tier1_model_is_refused(self, tmp_path: Path) -> None:
        args = cli.build_parser().parse_args(
            ["tier3", "evaluate", "--model", str(tmp_path), "--tier2-index", str(tmp_path)]
        )

        with pytest.raises(SystemExit, match="--tier2-index needs --tier1-model"):
            cli.tier3_evaluate_command(args)

    def test_a_tier2_index_without_an_embedding_model_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EINVOICE_EMBEDDING_MODEL", raising=False)
        args = cli.build_parser().parse_args(
            [
                "tier3",
                "evaluate",
                "--model",
                str(tmp_path),
                "--tier1-model",
                str(tmp_path),
                "--tier2-index",
                str(tmp_path),
            ]
        )

        with pytest.raises(SystemExit, match="--tier2-index needs --embedding-model"):
            cli.tier3_evaluate_command(args)

    def test_a_model_directory_that_is_not_a_tier3_model_is_refused_not_raised(
        self, tmp_path: Path
    ) -> None:
        args = cli.build_parser().parse_args(
            ["tier3", "evaluate", "--model", str(tmp_path), "--taxonomy", TAXONOMY]
        )

        with pytest.raises(SystemExit, match="is not a tier-3 model"):
            cli.tier3_evaluate_command(args)

    def test_the_parser_offers_run(self) -> None:
        parser = cli.build_parser()

        assert parser.parse_args(["tier3", "run"]).subcommand == "run"

    def test_tier3_run_refuses_with_no_model_configured_and_no_database_needed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EINVOICE_DSN", raising=False)
        monkeypatch.delenv("EINVOICE_TIER3_MODEL", raising=False)

        with pytest.raises(SystemExit, match="tier3 run needs --tier3-model"):
            cli.main(["tier3", "run"])

    def test_worker_refuses_a_contradictory_tier3_selection_before_touching_a_database(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EINVOICE_DSN", raising=False)
        with pytest.raises(SystemExit, match="opposite things"):
            cli.main(["worker", "--tier3-model", "x", "--no-tier3"])

    def test_worker_refuses_an_unknown_trigger_before_touching_a_database(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EINVOICE_DSN", raising=False)
        monkeypatch.setenv("EINVOICE_TRIGGER", "bogus")
        with pytest.raises(SystemExit, match="EINVOICE_TRIGGER"):
            cli.main(["worker", "--no-tier3"])

    def test_worker_restores_signal_handlers_even_when_the_connection_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("EINVOICE_DSN", raising=False)
        before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}

        def boom(dsn: str | None, **kwargs: object) -> None:
            raise SystemExit("could not connect")

        monkeypatch.setattr(cli_pipeline, "_connect", boom)

        with pytest.raises(SystemExit, match="could not connect"):
            cli.main(["worker", "--no-tier3", "--dsn", "postgresql://unused"])

        after = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        assert after == before

    def test_a_typed_model_together_with_no_tier3_is_refused(self, tmp_path: Path) -> None:
        args = cli.build_parser().parse_args(
            [
                "classify-batch",
                "--input",
                "in.jsonl",
                "--output",
                "out.csv",
                "--tier3-model",
                str(tmp_path),
                "--no-tier3",
            ]
        )

        with pytest.raises(SystemExit, match="--no-tier3"):
            cli.classify_batch(args)

    def test_no_tier3_wins_over_a_model_the_environment_supplied(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("EINVOICE_TIER3_MODEL", str(tmp_path / "model"))
        output = tmp_path / "out.csv"

        code = cli.main(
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

        assert code == 0
        assert "stub-tier3" not in output.read_text(encoding="utf-8")


class TestTier3EvaluateOnGold:
    def _corpus(self, tmp_path: Path) -> tuple[Path, str, str]:
        from taxonomy.schema import load_taxonomy

        first, second = (c.id for c in load_taxonomy(TAXONOMY).categories[:2])
        path = tmp_path / "gold.jsonl"
        path.write_text(
            "".join(
                json.dumps(row) + "\n"
                for row in [
                    {"description": "arroz blanco saco", "category": first},
                    {"description": "llavero", "category": second},
                    {"description": "comision afiliados fecha", "category": None},
                    {"description": "nota de credito", "category": None},
                ]
            ),
            encoding="utf-8",
        )
        return path, first, second

    def _scripted(self, monkeypatch: pytest.MonkeyPatch, first: str, second: str) -> None:
        from einvoice.classifiers import ScriptedClassifier
        from einvoice.types import Prediction

        model = ScriptedClassifier(
            "tier3",
            "scripted-1",
            "v1",
            {
                "arroz blanco saco": [Prediction(first, 0.9)],
                "llavero": [Prediction(second, 0.8)],
                "comision afiliados fecha": [Prediction(first, 0.95)],
                "nota de credito": [Prediction(first, 0.1)],
            },
        )
        monkeypatch.setattr("einvoice.tier3.load_tier3", lambda *a, **k: model)

    def _run(self, tmp_path: Path, *extra: str) -> Any:
        corpus, _, _ = self._corpus(tmp_path)
        report = tmp_path / "report.json"
        args = cli.build_parser().parse_args(
            [
                "tier3",
                "evaluate",
                "--model",
                str(tmp_path),
                "--taxonomy",
                TAXONOMY,
                "--policy",
                POLICY,
                "--normalization",
                "conservative",
                "--corpus",
                str(corpus),
                "--json",
                str(report),
                *extra,
            ]
        )
        cli.tier3_evaluate_command(args)
        return json.loads(report.read_text(encoding="utf-8"))

    def test_a_gold_row_with_no_category_is_refused_by_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        corpus, first, second = self._corpus(tmp_path)
        self._scripted(monkeypatch, first, second)
        args = cli.build_parser().parse_args(
            [
                "tier3",
                "evaluate",
                "--model",
                str(tmp_path),
                "--taxonomy",
                TAXONOMY,
                "--corpus",
                str(corpus),
            ]
        )

        with pytest.raises(SystemExit, match="row 3 carries label ''"):
            cli.tier3_evaluate_command(args)

    def test_rows_with_no_category_are_reported_by_how_many_the_model_answers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, first, second = self._corpus(tmp_path)
        self._scripted(monkeypatch, first, second)

        payload = self._run(tmp_path, "--allow-uncategorised")

        assert payload["rows"] == 1
        assert payload["uncategorised"] == {"rows": 2, "tau3": 0.5, "answered": 1}

    def test_a_lower_token_floor_scores_a_one_word_line(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, first, second = self._corpus(tmp_path)
        self._scripted(monkeypatch, first, second)

        payload = self._run(tmp_path, "--allow-uncategorised", "--min-tokens", "1")

        assert payload["rows"] == 2
        assert payload["tier3"]["accuracy"] == 1.0

    def _earlier_tiers(self, monkeypatch: pytest.MonkeyPatch, first: str, second: str) -> None:
        from einvoice.classifiers import ScriptedClassifier
        from einvoice.types import Prediction

        weak = {"arroz blanco saco": [Prediction(first, 0.1)], "llavero": [Prediction(second, 0.1)]}
        monkeypatch.setattr(
            "einvoice.tier1.load_tier1",
            lambda *a, **k: ScriptedClassifier("tier1", "scripted-t1", "v1", weak),
        )
        monkeypatch.setattr(
            "einvoice.tier2.load_tier2",
            lambda *a, **k: ScriptedClassifier("tier2", "scripted-t2", "v1", weak),
        )

    def _holdout(self, monkeypatch: pytest.MonkeyPatch, first: str, second: str) -> None:
        class _Model:
            def holdout_rows(self) -> list[dict[str, str]]:
                return [
                    {"normalized": "arroz blanco saco", "category": first},
                    {"normalized": "llavero", "category": second},
                ]

        monkeypatch.setattr("einvoice.tier3_models.read_tier3_model", lambda path: _Model())

    def _evaluate(self, tmp_path: Path, *extra: str) -> int:
        args = cli.build_parser().parse_args(
            [
                "tier3",
                "evaluate",
                "--model",
                str(tmp_path),
                "--taxonomy",
                TAXONOMY,
                "--normalization",
                "conservative",
                *extra,
            ]
        )
        return cli.tier3_evaluate_command(args)

    def test_with_no_corpus_the_model_s_own_holdout_is_measured_and_no_report_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _, first, second = self._corpus(tmp_path)
        self._scripted(monkeypatch, first, second)
        self._holdout(monkeypatch, first, second)

        assert self._evaluate(tmp_path, "--policy", POLICY, "--allow-uncategorised") == 0

        out = capsys.readouterr().out
        assert (
            out.splitlines()[0] == "model scripted-1 on 2 rows from the model's own held-out slice"
        )
        assert "  accuracy 1.0000  macro F1 1.0000" in out
        assert "uncategorised" not in out
        assert "cascade" not in out
        assert "report written" not in out
        assert list(tmp_path.glob("*.json")) == []

    def test_tier1_ahead_of_tier3_is_measured_as_two_stages(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _, first, second = self._corpus(tmp_path)
        self._scripted(monkeypatch, first, second)
        self._earlier_tiers(monkeypatch, first, second)

        payload = self._run(tmp_path, "--allow-uncategorised", "--tier1-model", "unused")

        assert payload["cascade"]["band_id"] == "standard"
        assert [stage["name"] for stage in payload["cascade"]["stages"]] == ["tier1", "tier3"]
        assert [stage["tau"] for stage in payload["cascade"]["stages"]] == [0.7, 0.5]
        out = capsys.readouterr().out
        assert "cascade at band standard (tau1 0.7, tau3 0.5), tier 2 not included\n  tier1 " in out
        assert "  tier3  received      1  accepted      1 (correct      1)" in out

    def test_tier1_and_tier2_ahead_of_tier3_are_measured_as_three_stages(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _, first, second = self._corpus(tmp_path)
        self._scripted(monkeypatch, first, second)
        self._earlier_tiers(monkeypatch, first, second)

        payload = self._run(
            tmp_path,
            "--allow-uncategorised",
            "--tier1-model",
            "unused",
            "--tier2-index",
            "unused",
            "--embedding-model",
            "unused",
        )

        stages = payload["cascade"]["stages"]
        assert [stage["name"] for stage in stages] == ["tier1", "tier2", "tier3"]
        assert [stage["tau"] for stage in stages] == [0.7, 0.6, 0.5]
        assert payload["cascade"]["band_id"] == "standard"
        assert (
            "cascade at band standard (tau1 0.7, tau2 0.6, tau3 0.5)\n" in capsys.readouterr().out
        )

    def test_with_no_policy_the_cascade_reads_the_default_thresholds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _, first, second = self._corpus(tmp_path)
        self._scripted(monkeypatch, first, second)
        self._earlier_tiers(monkeypatch, first, second)
        self._holdout(monkeypatch, first, second)
        report = tmp_path / "report.json"

        for extra in ((), ("--tier2-index", "unused", "--embedding-model", "unused")):
            code = self._evaluate(
                tmp_path, "--policy", "", "--tier1-model", "unused", "--json", str(report), *extra
            )
            assert code == 0
            assert json.loads(report.read_text(encoding="utf-8"))["cascade"]["band_id"] is None

        out = capsys.readouterr().out
        assert "cascade at band default (tau1 0.7, tau3 0.5), tier 2 not included\n" in out
        assert "cascade at band default (tau1 0.7, tau2 0.5, tau3 0.5)\n" in out
        assert out.count(f"report written to {report}\n") == 2


@pytest.mark.postgres
class TestTier3RunCommand:
    @pytest.fixture(autouse=True)
    def _db(
        self, clean_db: ConnectionPool, postgres_dsn: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.pool = clean_db
        monkeypatch.setenv("EINVOICE_DSN", postgres_dsn)

    def _land_one(self, invoice_id: str = "INV-1", line_value: int | None = 100) -> None:
        with self.pool.connection() as conn:
            conn.execute(
                """
                INSERT INTO invoice_landing (invoice_id, line_no, description, line_value, currency)
                VALUES (%s, 1, 'ACEITE DE OLIVA', %s, 'XTS')
                """,
                (invoice_id, line_value),
            )
            conn.commit()

    def test_tier3_run_finishes_an_item_a_classify_pass_deferred(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._land_one()
        assert main(["ingest"]) == 0
        assert (
            main(
                [
                    "classify",
                    "--no-tier3",
                    "--tier1-confidence",
                    "0.0,0.05",
                    "--tier2-confidence",
                    "0.0,0.05",
                ]
            )
            == 0
        )

        store = PostgresItemStore(self.pool)
        assert store.get_result("INV-1", 1).state is ItemState.AWAITING_TIER3

        monkeypatch.setattr("einvoice.tier3.load_tier3", lambda *a, **k: _stub_tier3())

        assert main(["tier3", "run", "--tier3-model", "unused"]) == 0

        assert store.get_result("INV-1", 1).state is ItemState.DONE

        [entry] = list(PostgresAuditLog(self.pool).entries("tier3_run"))
        assert entry["exit_reason"] == "drained"

    def test_tier3_once_claims_the_null_valued_item_before_a_known_high_value(self) -> None:
        from datetime import datetime, timedelta

        base = datetime.now(UTC)
        store = PostgresItemStore(self.pool)
        store.insert_items(
            [
                Item(
                    invoice_id="INV-low",
                    line_no=1,
                    description="articulo barato",
                    line_value=Decimal("10"),
                    currency="XTS",
                    arrived_at=base,
                ),
                Item(
                    invoice_id="INV-high",
                    line_no=1,
                    description="articulo caro",
                    line_value=Decimal("5000000"),
                    currency="XTS",
                    arrived_at=base + timedelta(seconds=1),
                ),
                Item(
                    invoice_id="INV-null",
                    line_no=1,
                    description="articulo sin valor",
                    arrived_at=base + timedelta(seconds=2),
                ),
            ]
        )
        categories = ["animales_vivos", "material_textil"]
        declining_cache = InMemoryCache()
        declining = build_item_classifier(
            cache=declining_cache,
            taxonomy_version="v1",
            policy=load_policy("profiles/example/thresholds/v1.yaml"),
            tiers=(
                TierSpec(
                    name="tier1",
                    classifier=StubClassifier(
                        name="stub-tier1",
                        version="stub-tier1-1",
                        taxonomy_version="v1",
                        categories=categories,
                        confidence_range=(0.0, 0.05),
                        seed=1,
                    ),
                    threshold="tau1",
                ),
                TierSpec(
                    name="tier2",
                    classifier=StubClassifier(
                        name="stub-tier2",
                        version="stub-tier2-1",
                        taxonomy_version="v1",
                        categories=categories,
                        confidence_range=(0.0, 0.05),
                        seed=2,
                    ),
                    threshold="tau2",
                ),
            ),
        )
        jobs.classify_once(store, declining_cache, declining, limit=3)
        assert all(
            store.get_result(ref, 1).state is ItemState.AWAITING_TIER3
            for ref in ("INV-low", "INV-high", "INV-null")
        )

        tier3_cache = InMemoryCache()
        finisher = build_item_classifier(
            cache=tier3_cache,
            taxonomy_version="v1",
            policy=load_policy("profiles/example/thresholds/v1.yaml"),
            tiers=(
                TierSpec(
                    name="tier3",
                    classifier=_stub_tier3(),
                    threshold="tau3",
                    receives_candidates=True,
                ),
            ),
        )

        jobs.tier3_once(store, tier3_cache, finisher, limit=1, batch_size=1)
        assert store.get_result("INV-null", 1).state is not ItemState.AWAITING_TIER3
        assert store.get_result("INV-high", 1).state is ItemState.AWAITING_TIER3
        assert store.get_result("INV-low", 1).state is ItemState.AWAITING_TIER3

        jobs.tier3_once(store, tier3_cache, finisher, limit=1, batch_size=1)
        assert store.get_result("INV-high", 1).state is not ItemState.AWAITING_TIER3
        assert store.get_result("INV-low", 1).state is ItemState.AWAITING_TIER3
