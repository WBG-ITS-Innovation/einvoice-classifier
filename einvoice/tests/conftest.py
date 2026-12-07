import os

import pytest

TEST_DSN_ENV_VAR = "EINVOICE_TEST_DSN"
TEST_IMAGE_ENV_VAR = "EINVOICE_TEST_IMAGE"
TEST_CONTAINER_DSN_ENV_VAR = "EINVOICE_TEST_CONTAINER_DSN"
SCALE_ROWS_ENV_VAR = "EINVOICE_SCALE_ROWS"


def pytest_collection_modifyitems(config, items):
    if "scale" in (config.option.markexpr or ""):
        return
    deselected = [item for item in items if item.get_closest_marker("scale") is not None]
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = [item for item in items if item.get_closest_marker("scale") is None]


@pytest.fixture(scope="session")
def postgres_dsn():
    dsn = os.environ.get(TEST_DSN_ENV_VAR)
    if not dsn:
        pytest.skip(f"set {TEST_DSN_ENV_VAR} to run the Postgres contracts")
    return dsn


@pytest.fixture(scope="session")
def pg_pool(postgres_dsn):
    from einvoice.adapters.postgres.connection import pool

    created = pool(postgres_dsn)
    yield created
    created.close()


@pytest.fixture(scope="session")
def migrated(pg_pool):
    from einvoice.adapters.postgres.migrate import apply_migrations

    with pg_pool.connection() as conn:
        apply_migrations(conn)
    return pg_pool


@pytest.fixture
def clean_db(migrated):
    with migrated.connection() as conn:
        names = [
            row[0]
            for row in conn.execute(
                """
                SELECT tablename FROM pg_tables
                WHERE schemaname = current_schema() AND tablename <> 'schema_migrations'
                """
            ).fetchall()
        ]
        if names:
            conn.execute(
                "TRUNCATE " + ", ".join(f'"{n}"' for n in names) + " RESTART IDENTITY CASCADE"
            )
        conn.commit()
    return migrated


@pytest.fixture
def unreachable_pool():
    import socket

    from psycopg_pool import ConnectionPool

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    created = ConnectionPool(
        f"postgresql://u:pw@127.0.0.1:{port}/x?connect_timeout=1",
        min_size=1,
        timeout=0.2,
        open=True,
    )
    yield created
    created.close()


@pytest.fixture(scope="session")
def tier1_bundle(tmp_path_factory):
    pytest.importorskip("sklearn")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import LabelEncoder

    from preprocessor.tier1_cleaning import clean_text
    from taxonomy.schema import load_taxonomy
    from training.tier1.bundle import build_bundle

    corpus = [
        ("cerdos ovejas ganado vacuno vivo", 1),
        ("ovejas vivas de granja", 1),
        ("ganado vacuno vivo en pie", 1),
        ("hilo de algodon tela de lino", 5),
        ("tela de algodon por metro", 5),
        ("hilo de poliester industrial", 5),
    ]
    encoder = LabelEncoder().fit([c for _, c in corpus])
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=64, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", OneVsRestClassifier(LogisticRegression(solver="liblinear"))),
        ]
    )
    pipeline.fit([clean_text(t) for t, _ in corpus], encoder.transform([c for _, c in corpus]))
    return build_bundle(
        pipeline=pipeline,
        label_encoder=encoder,
        taxonomy=load_taxonomy("profiles/example/taxonomy/v1.yaml"),
        raw_samples=["Ovejas vivas de granja", "Tela de algodón"],
        out_root=tmp_path_factory.mktemp("bundles") / "tier1",
        metrics={},
        training={},
        divergence={},
    )


@pytest.fixture(autouse=True)
def _isolate_einvoice_env(monkeypatch):
    exempt = {TEST_DSN_ENV_VAR, TEST_IMAGE_ENV_VAR, TEST_CONTAINER_DSN_ENV_VAR, SCALE_ROWS_ENV_VAR}
    for name in [k for k in os.environ if k.startswith("EINVOICE_")]:
        if name not in exempt:
            monkeypatch.delenv(name, raising=False)
