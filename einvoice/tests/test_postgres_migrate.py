import re
import uuid
from contextlib import contextmanager

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from einvoice.adapters.postgres.migrate import MIGRATIONS_DIR, apply_migrations
from einvoice.types import TERMINAL_STATES

pytestmark = pytest.mark.postgres


@contextmanager
def _fresh_database(postgres_dsn):
    name = f"einvoice_fresh_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(postgres_dsn, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
    try:
        yield make_conninfo(**{**conninfo_to_dict(postgres_dsn), "dbname": name})
    finally:
        with psycopg.connect(postgres_dsn, autocommit=True) as admin:
            admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


def test_applying_migrations_creates_the_schema(pg_pool):
    with pg_pool.connection() as conn:
        apply_migrations(conn)
        present = {
            row[0]
            for row in conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
            ).fetchall()
        }

    assert {
        "invoice_landing",
        "invoice_items",
        "predictions_log",
        "classification_cache",
        "taxonomy_versions",
        "taxonomy_categories",
        "threshold_policies",
        "threshold_bands",
        "command_runs",
        "schema_migrations",
    } <= present


def test_reapplying_migrations_is_a_no_op(pg_pool):
    with pg_pool.connection() as conn:
        apply_migrations(conn)
        assert apply_migrations(conn) == []


def test_one_current_taxonomy_version_is_enforced_by_the_schema(pg_pool, clean_db):
    with pg_pool.connection() as conn:
        conn.execute(
            "INSERT INTO taxonomy_versions (version, released_at, category_count, is_current)"
            " VALUES ('v1', now(), 1, TRUE)"
        )
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute(
                "INSERT INTO taxonomy_versions (version, released_at, category_count, is_current)"
                " VALUES ('v2', now(), 1, TRUE)"
            )
        conn.rollback()


def test_the_unconsumed_landing_index_exists(pg_pool):
    with pg_pool.connection() as conn:
        apply_migrations(conn)
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT indexname FROM pg_indexes WHERE tablename = 'invoice_landing'"
            ).fetchall()
        }

    assert "idx_landing_unconsumed" in indexes


@pytest.mark.postgres
def test_the_output_table_exists_with_the_contract_columns(clean_db):
    with clean_db.connection() as conn:
        columns = {
            row[0]
            for row in conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'classified_items_output'"
            ).fetchall()
        }
    assert {
        "invoice_id",
        "line_no",
        "final_category",
        "final_confidence",
        "final_source",
        "state",
        "taxonomy_version",
        "threshold_policy_version",
        "threshold_band_id",
        "finalized_at",
        "reviewed_at",
        "reviewed_by",
        "superseded_category",
        "superseded_confidence",
    } <= columns


@pytest.mark.postgres
def test_items_carry_an_export_marker(clean_db):
    with clean_db.connection() as conn:
        row = conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'invoice_items' AND column_name = 'exported_at'"
        ).fetchone()
    assert row is not None


@pytest.mark.postgres
def test_one_item_yields_at_most_one_training_example(clean_db):
    with clean_db.connection() as conn:
        conn.execute(
            "INSERT INTO invoice_items (invoice_id, line_no, description, "
            "normalized_description, is_numeric_only) VALUES "
            "('INV-1', 1, 'x', 'x', FALSE)"
        )
        item_id = conn.execute(
            "SELECT id FROM invoice_items WHERE invoice_id = 'INV-1' AND line_no = 1"
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO reviewed_examples (item_id, normalized_description, "
            "final_category, taxonomy_version, source) VALUES "
            "(%s, 'x', 'cat', 'v1', 'review')",
            (item_id,),
        )
        with pytest.raises(psycopg.errors.UniqueViolation):
            conn.execute(
                "INSERT INTO reviewed_examples (item_id, normalized_description, "
                "final_category, taxonomy_version, source) VALUES "
                "(%s, 'x', 'cat', 'v1', 'review')",
                (item_id,),
            )
        conn.rollback()

        conn.execute(
            "INSERT INTO reviewed_examples (item_id, normalized_description, "
            "final_category, taxonomy_version, source) VALUES "
            "(NULL, 'y', 'cat', 'v1', 'review')"
        )
        conn.execute(
            "INSERT INTO reviewed_examples (item_id, normalized_description, "
            "final_category, taxonomy_version, source) VALUES "
            "(NULL, 'z', 'cat', 'v1', 'review')"
        )
        conn.commit()


@pytest.mark.postgres
def test_the_readonly_role_can_read_the_output_table(clean_db):
    with clean_db.connection() as conn:
        granted = conn.execute(
            "SELECT has_table_privilege('einvoice_readonly', 'classified_items_output', 'SELECT')"
        ).fetchone()[0]
    assert granted is True


def test_the_migration_grants_the_readonly_role_explicitly():
    text = (MIGRATIONS_DIR / "003_output_and_review.sql").read_text(encoding="utf-8")
    assert "GRANT SELECT ON classified_items_output TO einvoice_readonly" in text


@pytest.mark.postgres
def test_the_purge_runs_table_exists(clean_db):
    with clean_db.connection() as conn:
        row = conn.execute("SELECT 1 FROM pg_tables WHERE tablename = 'purge_runs'").fetchone()
    assert row is not None


@pytest.mark.postgres
def test_the_readonly_role_can_read_purge_runs(clean_db):
    with clean_db.connection() as conn:
        granted = conn.execute(
            "SELECT has_table_privilege('einvoice_readonly', 'purge_runs', 'SELECT')"
        ).fetchone()[0]
    assert granted is True


def test_a_cache_row_from_before_the_normalization_key_is_never_served(postgres_dsn, tmp_path):
    import shutil
    import uuid

    from psycopg.conninfo import conninfo_to_dict, make_conninfo
    from psycopg_pool import ConnectionPool

    from einvoice.adapters.postgres.cache import PostgresCache
    from einvoice.normalize import DEFAULT_NORMALIZATION, behaviour_fingerprint

    name = f"einvoice_legacy_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(postgres_dsn, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
    dsn = make_conninfo(**{**conninfo_to_dict(postgres_dsn), "dbname": name})
    before = tmp_path / "before"
    before.mkdir()
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        if path.name < "006":
            shutil.copy(path, before / path.name)
    try:
        with psycopg.connect(dsn) as conn:
            apply_migrations(conn, directory=before)
            conn.execute(
                "INSERT INTO classification_cache (normalized_description, category, confidence, source_tier)"
                " VALUES ('aceite', 'alimentos', 0.9, 'tier1')"
            )
            conn.commit()
            assert apply_migrations(conn)[0] == "006_cache_normalization_key.sql"
            assert (
                conn.execute("SELECT normalization FROM classification_cache").fetchone()[0]
                == "unrecorded"
            )
            conn.commit()
            with pytest.raises(psycopg.errors.NotNullViolation):
                conn.execute(
                    "INSERT INTO classification_cache (normalized_description, category, confidence, source_tier)"
                    " VALUES ('arroz', 'alimentos', 0.9, 'tier1')"
                )
            conn.rollback()

        with ConnectionPool(dsn, open=True) as legacy_pool:
            default = behaviour_fingerprint(DEFAULT_NORMALIZATION)
            assert PostgresCache(legacy_pool).lookup("aceite", normalization=default) is None
    finally:
        with psycopg.connect(postgres_dsn, autocommit=True) as admin:
            admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


def test_the_migration_grants_the_readonly_role_explicitly_for_purge_runs():
    text = (MIGRATIONS_DIR / "004_retention_and_purge_runs.sql").read_text(encoding="utf-8")
    assert "GRANT SELECT ON purge_runs TO einvoice_readonly" in text


def test_the_item_state_enum_matches_the_runtime_states(clean_db):
    from einvoice.types import ItemState

    with clean_db.connection() as conn:
        labels = conn.execute("SELECT unnest(enum_range(NULL::item_state))::text").fetchall()
    assert [row[0] for row in labels] == [s.value for s in ItemState]


@pytest.mark.parametrize(
    "state, reason",
    [
        ("OUT_OF_SCOPE", None),
        ("DONE", "not_goods_or_services"),
        ("LOW_CONFIDENCE", "insufficient_information"),
    ],
)
def test_an_out_of_scope_reason_and_the_out_of_scope_state_go_together(clean_db, state, reason):
    with clean_db.connection() as conn:
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                "INSERT INTO invoice_items (invoice_id, line_no, description, normalized_description,"
                " is_numeric_only, state, out_of_scope_reason) VALUES ('INV-1', 1, 'x', 'x', FALSE, %s, %s)",
                (state, reason),
            )
        conn.rollback()


def test_a_reviewed_item_keeps_the_reason_it_was_ruled_out_of_scope_for(clean_db):
    with clean_db.connection() as conn:
        conn.execute(
            "INSERT INTO invoice_items (invoice_id, line_no, description, normalized_description,"
            " is_numeric_only, state, out_of_scope_reason)"
            " VALUES ('INV-1', 1, 'x', 'x', FALSE, 'REVIEWED', 'not_goods_or_services')"
        )
        conn.commit()


@pytest.mark.postgres
def test_the_readonly_role_can_read_llm_spend(clean_db):
    with clean_db.connection() as conn:
        granted = conn.execute(
            "SELECT has_table_privilege('einvoice_readonly', 'llm_spend', 'SELECT')"
        ).fetchone()[0]
    assert granted is True


def test_the_migration_grants_the_readonly_role_explicitly_for_llm_spend():
    text = (MIGRATIONS_DIR / "009_llm_spend.sql").read_text(encoding="utf-8")
    assert "GRANT SELECT ON llm_spend TO einvoice_readonly" in text


def test_the_owed_new_index_names_exactly_the_terminal_states():
    text = (MIGRATIONS_DIR / "011_export_at_scale.sql").read_text(encoding="utf-8")
    statement = re.search(r"CREATE INDEX idx_items_owed_new\b.*?;", text, re.DOTALL)
    assert statement is not None
    states = re.findall(r"'([A-Z0-9_]+)'", statement.group(0))
    assert sorted(states) == sorted(s.value for s in TERMINAL_STATES)
    assert len(states) == len(set(states))


def test_the_pending_claim_index_and_the_claim_spell_the_same_literal_state():
    from einvoice.adapters.postgres.items._sql import _ARRIVAL_ORDER_SQL
    from einvoice.adapters.postgres.items.claims import claim_candidates_sql
    from einvoice.types import ItemState

    text = (MIGRATIONS_DIR / "014_classify_claim_index.sql").read_text(encoding="utf-8")
    statement = re.search(r"CREATE INDEX idx_items_pending_claim\b.*?;", text, re.DOTALL)
    assert statement is not None
    assert re.findall(r"'([A-Z0-9_]+)'", statement.group(0)) == [ItemState.PENDING.value]
    assert "(arrived_at)" in statement.group(0)

    claim = claim_candidates_sql([ItemState.PENDING], _ARRIVAL_ORDER_SQL)
    assert f"state IN ('{ItemState.PENDING.value}')" in claim
    assert f"ORDER BY {_ARRIVAL_ORDER_SQL}" in claim
    assert claim.count("%s") == 1


def test_the_owed_indexes_replace_the_loose_export_indexes(clean_db):
    with clean_db.connection() as conn:
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT indexname FROM pg_indexes WHERE tablename = 'invoice_items'"
            ).fetchall()
        }
    assert {"idx_items_owed_new", "idx_items_owed_review"} <= indexes
    assert not {"idx_items_unexported", "idx_items_re_export"} & indexes


def test_every_migration_applies_to_an_empty_database(postgres_dsn):
    with _fresh_database(postgres_dsn) as dsn, psycopg.connect(dsn) as conn:
        applied = apply_migrations(conn)
    assert applied == sorted(p.name for p in MIGRATIONS_DIR.glob("*.sql"))


def test_a_failing_migration_leaves_the_files_before_it_applied_and_itself_unrecorded(
    postgres_dsn, tmp_path
):
    (tmp_path / "001_good.sql").write_text("CREATE TABLE migrated_ok (id int);", encoding="utf-8")
    (tmp_path / "002_bad.sql").write_text(
        "CREATE TABLE half_done (id int);\nSELECT * FROM no_such_table;", encoding="utf-8"
    )
    with _fresh_database(postgres_dsn) as dsn, psycopg.connect(dsn) as conn:
        with pytest.raises(psycopg.errors.UndefinedTable, match="no_such_table"):
            apply_migrations(conn, directory=tmp_path)
        conn.rollback()
        recorded = [
            row[0]
            for row in conn.execute("SELECT filename FROM schema_migrations ORDER BY 1").fetchall()
        ]
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
            ).fetchall()
        }
    assert recorded == ["001_good.sql"]
    assert "migrated_ok" in tables
    assert "half_done" not in tables
