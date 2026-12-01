# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from sglang_omni.utils.bounded_id_set import (
    BOUNDED_ID_SET_LIMIT,
    BOUNDED_ID_SET_RETAINED,
    BoundedIdSet,
)


def test_set_operations_below_limit() -> None:
    ids = BoundedIdSet()
    ids.add("a")
    ids.add("b")

    assert "a" in ids and "b" in ids and "c" not in ids
    assert len(ids) == 2
    assert list(ids) == ["a", "b"]

    ids.discard("a")
    ids.discard("missing")
    assert list(ids) == ["b"]

    ids.clear()
    assert len(ids) == 0


def test_exactly_limit_ids_are_not_evicted() -> None:
    ids = BoundedIdSet()
    for i in range(BOUNDED_ID_SET_LIMIT):
        ids.add(f"req-{i}")

    assert len(ids) == BOUNDED_ID_SET_LIMIT


def test_past_limit_drops_oldest_down_to_retained() -> None:
    ids = BoundedIdSet()
    total = BOUNDED_ID_SET_LIMIT + 1
    for i in range(total):
        ids.add(f"req-{i}")

    assert len(ids) == BOUNDED_ID_SET_RETAINED
    assert list(ids) == [
        f"req-{i}" for i in range(total - BOUNDED_ID_SET_RETAINED, total)
    ]
    assert f"req-{total - 1}" in ids
    assert "req-0" not in ids


def test_newest_ids_survive_repeated_eviction() -> None:
    ids = BoundedIdSet()
    total = 3 * BOUNDED_ID_SET_LIMIT
    for i in range(total):
        ids.add(f"req-{i}")
        assert f"req-{i}" in ids

    assert len(ids) <= BOUNDED_ID_SET_LIMIT
    assert all(f"req-{i}" in ids for i in range(total - 100, total))


def test_re_adding_an_id_makes_it_newest() -> None:
    ids = BoundedIdSet()
    ids.add("old")
    for i in range(BOUNDED_ID_SET_LIMIT - 1):
        ids.add(f"req-{i}")
    ids.add("old")
    ids.add("trigger")

    assert len(ids) == BOUNDED_ID_SET_RETAINED
    assert "old" in ids and "trigger" in ids
    assert "req-0" not in ids


def test_custom_limits() -> None:
    ids = BoundedIdSet(limit=4, retained=2)
    for name in "abcde":
        ids.add(name)

    assert list(ids) == ["d", "e"]
