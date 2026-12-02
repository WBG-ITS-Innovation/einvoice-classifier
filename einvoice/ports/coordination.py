from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Protocol, runtime_checkable

from einvoice.ports.capabilities import StoreCapabilities


@runtime_checkable
class LockService(Protocol):
    """Mutual exclusion for operations that must not overlap.

    A port because the reference implementation uses session-scoped advisory
    locks, which release when a holder dies - a property suiting ephemeral
    containers that another store may have to reach by different means, such as a
    lease with a timeout.
    """

    @property
    def capabilities(self) -> StoreCapabilities:
        """What this adapter guarantees."""
        ...

    def acquire_exclusive(
        self, name: str, *, timeout: float | None = None
    ) -> AbstractContextManager[None]:
        """Hold `name` exclusively for the duration of the context.

        Must exclude both other exclusive holders and all shared holders, and must
        wait for existing shared holders to finish rather than interrupting them -
        that is what lets a promotion drain in-flight work instead of changing
        state underneath it.

        Must release on exit **and on process death**: a lock surviving a crashed
        holder deadlocks the operation it protects.
        """
        ...

    def acquire_shared(
        self, name: str, *, timeout: float | None = None
    ) -> AbstractContextManager[None]:
        """Hold `name` alongside other shared holders.

        Must admit concurrent shared holders and exclude exclusive ones. Same
        release-on-death guarantee.
        """
        ...


@runtime_checkable
class Waker(Protocol):
    """Something that ends a wait early when there may be new work.

    A port because the reference implementation is a Postgres `LISTEN`, which
    another store has to reach by different means, such as a queue's long poll.
    """

    def wait(self, timeout: float) -> bool:
        """Block until woken or until `timeout` seconds pass.

        Returns True when a wake arrived, False on timeout.

        `timeout` is an upper bound, and a shorter one must return sooner.
        Nothing interrupts a waiter, so a caller acts on a shutdown between
        waits and bounds how long a stop waits by asking for a short timeout
        repeatedly; a waker free to sleep some fixed longer interval would
        hold that shutdown open for it.

        Must coalesce: any number of wakes that arrive while no one is waiting
        produce exactly one True on the next call, not one per wake, so a burst
        of deliveries costs one pass rather than one pass per delivery.

        Must never raise on a transport failure. A lost transport is reported as
        a timeout, because the caller reads state rather than trusting the
        event: a missed wake is bounded by the caller's timeout, and a raised
        exception would turn a latency optimization into an outage.

        May wake spuriously. A caller must treat True as "look", never as
        "there is work".
        """
        ...

    def close(self) -> None:
        """Release whatever transport the waker holds. Idempotent."""
        ...
