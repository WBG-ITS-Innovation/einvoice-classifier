from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from einvoice.types import Prediction


@runtime_checkable
class Classifier(Protocol):
    """One tier of the cascade: text and context in, ranked categories out."""

    @property
    def name(self) -> str:
        """Stable human-readable identifier, used in logs and summaries."""
        ...

    @property
    def version(self) -> str:
        """Identifies the exact artifact producing predictions.

        Must change whenever the model or its preprocessing changes: two
        artifacts that would answer differently must not share a version.
        """
        ...

    @property
    def taxonomy_version(self) -> str:
        """The taxonomy version this classifier predicts into.

        A classifier must only return category ids belonging to this version.
        """
        ...

    @property
    def supports_batching(self) -> bool:
        """Whether `classify_batch` is more efficient than repeated `classify`.

        The cascade reads this. A tier that answers False is asked one item at a
        time, so an implementation whose `classify_batch` is a loop over
        `classify` should say so: a raise part way through such a loop discards
        the answers already computed, and the retry that finds out which item
        raised recomputes every one of them.

        Answering True is a claim that one call for many items costs materially
        less than many calls for one, which is what makes it worth assembling a
        batch at all.
        """
        ...

    @property
    def consumes_context_keys(self) -> tuple[str, ...]:
        """The context keys this classifier actually reads.

        Empty means context-independent, which makes its answers reusable for any
        item.

        Must be **exact**. Declaring an unused key narrows caching for no benefit;
        using an undeclared key gets the answer cached as context-independent and
        then served to items whose context differs.
        """
        ...

    def classify(self, text: str, context: Mapping[str, Any]) -> list[Prediction]:
        """Rank candidate categories for one item.

        Must return predictions sorted by confidence descending, and an **empty
        list to decline** rather than a low-confidence guess - the caller reads
        empty as "escalate to the next tier".

        Must not mutate `context`, and must degrade gracefully when a declared key
        is absent from it.

        Confidence semantics are per-implementation and are only ever compared
        against this tier's own threshold, never another tier's.
        """
        ...

    def classify_batch(
        self, items: Sequence[tuple[str, Mapping[str, Any]]]
    ) -> list[list[Prediction]]:
        """Classify many items, returning one prediction list per input.

        Must return a list of exactly the same length and order as `items`, and
        each element must equal what `classify` would return for that input.

        The length clause is the one with teeth, because an implementation that
        filters its batch - dropping empty texts, skipping a row it cannot
        tokenize - arrives at a short answer naturally. Decline with an empty
        list in that element's own position instead. The cascade refuses an
        answer of the wrong length rather than pairing it off positionally, and
        charges the mismatch to the items it re-asks one at a time.
        """
        ...
