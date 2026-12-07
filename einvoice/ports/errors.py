from __future__ import annotations

from collections.abc import Sequence


class StoreError(Exception):
    """Base for a refusal by a state port.

    An adapter must translate its backend's failure into one of these, so a
    caller never has to catch `psycopg.errors.UniqueViolation` on Postgres and
    `ValueError` in memory for the same condition.

    Covers refusals that depend on what the store currently holds - a version
    already loaded, a version never loaded, a policy that fails validation.
    An argument rejected before any store is consulted, such as a state absent
    from `CLAIMED_STATE`, is caller misuse, not a store refusal, and raises
    `ValueError` in every adapter.
    """


class UnknownVersion(StoreError):
    """A reference-data version was named that was never loaded."""


class VersionExists(StoreError):
    """A reference-data version was loaded a second time.

    Distinct from `UnknownVersion` because the operator's next move differs:
    publish under a new version, rather than load the one you meant.
    """


class InvalidPolicy(StoreError):
    """A threshold policy was refused because it failed validation.

    Carries `errors`, since "invalid" is not actionable on its own.
    """

    def __init__(self, version: str, errors: Sequence[str]):
        self.version = version
        self.errors = list(errors)
        super().__init__(f"invalid threshold policy {version!r}: " + "; ".join(errors))


class InvalidTaxonomy(StoreError):
    """A taxonomy was refused because it failed structural validation.

    Mirrors `InvalidPolicy`: carries `errors`, since "invalid" is not
    actionable on its own.
    """

    def __init__(self, version: str, errors: Sequence[str]):
        self.version = version
        self.errors = list(errors)
        super().__init__(f"invalid taxonomy {version!r}: " + "; ".join(errors))


class UnknownCommandRun(StoreError):
    """A command run was named that this log never opened.

    Distinct from an unrecognised trigger, which is caller misuse decided
    without consulting the log and stays a `ValueError`.
    """


class StoreUnavailable(Exception):
    """The store could not be reached at all, so no item's write or read can succeed.

    Distinct from `StoreError`, which a store raises over what it holds, and
    from a refusal of one row's data: a caller that answers a failed batch by
    retrying it one item at a time must re-raise this at once instead, because
    every item would wait out the same connection timeout and fail the same
    way. `ItemStore.record_results` and `Cache.lookup_many`/`put_many` raise it
    for a connection-level failure; an adapter that cannot lose its backend,
    such as the in-memory one, never does.
    """
