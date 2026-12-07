import pytest


@pytest.mark.postgres
def test_the_pool_hands_out_working_connections(pg_pool):
    with pg_pool.connection() as conn:
        assert conn.execute("SELECT 1").fetchone()[0] == 1


def test_resolve_dsn_prefers_an_explicit_value(monkeypatch):
    from einvoice.adapters.postgres import connection

    monkeypatch.setenv("EINVOICE_DSN", "postgresql:///from-env")
    assert connection.resolve_dsn("postgresql:///explicit") == "postgresql:///explicit"
    assert connection.resolve_dsn() == "postgresql:///from-env"


def test_resolve_dsn_without_configuration_is_a_clear_error(monkeypatch):
    from einvoice.adapters.postgres import connection

    monkeypatch.delenv("EINVOICE_DSN", raising=False)
    with pytest.raises(ValueError, match="EINVOICE_DSN"):
        connection.resolve_dsn()
