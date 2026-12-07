from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol

import pytest
from psycopg_pool import ConnectionPool

from einvoice.adapters.postgres.connection import pool
from einvoice.tests.scale import load


@dataclass(frozen=True)
class ScaleDatabase:
    dsn: str
    pool: ConnectionPool
    shape: load.ScaleShape


class ScaleFactory(Protocol):
    def __call__(
        self,
        rows: int | None = None,
        *,
        predictions: bool = False,
        pending: int = 0,
        landing: int = 0,
    ) -> ScaleDatabase: ...


@dataclass
class _Templates:
    dsn: str
    rows: int
    built: dict[load.ScaleShape, str] = field(default_factory=dict)
    created: list[str] = field(default_factory=list)

    def name_for(self, shape: load.ScaleShape) -> str:
        if shape not in self.built:
            name = load.unique_name("einvoice_scale_template")
            self.created.append(name)
            load.build(self.dsn, name, shape)
            self.built[shape] = name
        return self.built[shape]


@pytest.fixture(scope="session")
def scale_rows() -> int:
    return int(os.environ.get(load.SCALE_ROWS_ENV_VAR, load.DEFAULT_SCALE_ROWS))


@pytest.fixture(scope="session")
def _scale_templates(postgres_dsn: str, scale_rows: int) -> Iterator[_Templates]:
    templates = _Templates(dsn=postgres_dsn, rows=scale_rows)
    yield templates
    for name in templates.created:
        load.drop_database(postgres_dsn, name)


@pytest.fixture
def scale_db(_scale_templates: _Templates) -> Iterator[ScaleFactory]:
    dsn = _scale_templates.dsn
    names: list[str] = []
    pools: list[ConnectionPool] = []

    def make(
        rows: int | None = None,
        *,
        predictions: bool = False,
        pending: int = 0,
        landing: int = 0,
    ) -> ScaleDatabase:
        shape = load.ScaleShape(
            rows=_scale_templates.rows if rows is None else rows, predictions=predictions
        )
        template = _scale_templates.name_for(shape)
        name = load.unique_name("einvoice_scale")
        names.append(name)
        clone = load.create_database(dsn, name, template=template)
        if pending:
            load.leave_pending(clone, pending, distinct=shape.distinct)
        if landing:
            load.land(clone, landing, distinct=shape.distinct)
        created = pool(clone, max_size=4)
        pools.append(created)
        return ScaleDatabase(dsn=clone, pool=created, shape=shape)

    try:
        yield make
    finally:
        for created in pools:
            created.close()
        for name in names:
            load.drop_database(dsn, name)
