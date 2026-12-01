# SPDX-License-Identifier: Apache-2.0
"""A set of request ids that forgets the oldest ids first once it grows too large."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import islice

BOUNDED_ID_SET_LIMIT = 10000
BOUNDED_ID_SET_RETAINED = 5000


class BoundedIdSet:
    """Insertion-ordered id set. Past limit ids, the oldest are dropped down to retained.

    Not thread-safe: callers hold the lock they already use for the set.
    """

    def __init__(
        self,
        *,
        limit: int = BOUNDED_ID_SET_LIMIT,
        retained: int = BOUNDED_ID_SET_RETAINED,
    ) -> None:
        assert 0 < retained <= limit
        self.limit = limit
        self.retained = retained
        self.insertion_ordered_ids: dict[str, None] = {}

    def add(self, request_id: str) -> None:
        # Re-adding an id makes it the newest again.
        self.insertion_ordered_ids.pop(request_id, None)
        self.insertion_ordered_ids[request_id] = None
        if len(self.insertion_ordered_ids) > self.limit:
            excess = len(self.insertion_ordered_ids) - self.retained
            for stale_request_id in list(islice(self.insertion_ordered_ids, excess)):
                self.insertion_ordered_ids.pop(stale_request_id)
        else:
            pass

    def discard(self, request_id: str) -> None:
        self.insertion_ordered_ids.pop(request_id, None)

    def clear(self) -> None:
        self.insertion_ordered_ids.clear()

    def __contains__(self, request_id: object) -> bool:
        return request_id in self.insertion_ordered_ids

    def __len__(self) -> int:
        return len(self.insertion_ordered_ids)

    def __iter__(self) -> Iterator[str]:
        return iter(self.insertion_ordered_ids)
