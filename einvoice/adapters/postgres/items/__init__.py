from einvoice.adapters.postgres.items._base import POSTGRES_CAPABILITIES
from einvoice.adapters.postgres.items._sql import (
    _HAS_UNEXPORTED_SQL,
    _OWES_A_SINK_SQL,
    _PURGE_CANDIDATES_SQL,
    _UNEXPORTED_AFTER_SQL,
    _UNEXPORTED_SQL,
)
from einvoice.adapters.postgres.items.claims import _ClaimsMixin
from einvoice.adapters.postgres.items.output import _OutputMixin
from einvoice.adapters.postgres.items.purge import _PurgeMixin
from einvoice.adapters.postgres.items.reapply import _ReapplyMixin
from einvoice.adapters.postgres.items.results import _ResultsMixin
from einvoice.adapters.postgres.items.review import _ReviewMixin
from einvoice.adapters.postgres.items.tier3 import _Tier3Mixin


class PostgresItemStore(
    _ClaimsMixin,
    _ReviewMixin,
    _ResultsMixin,
    _Tier3Mixin,
    _PurgeMixin,
    _OutputMixin,
    _ReapplyMixin,
):
    pass


__all__ = [
    "POSTGRES_CAPABILITIES",
    "_HAS_UNEXPORTED_SQL",
    "_OWES_A_SINK_SQL",
    "_PURGE_CANDIDATES_SQL",
    "_UNEXPORTED_AFTER_SQL",
    "_UNEXPORTED_SQL",
    "PostgresItemStore",
]
