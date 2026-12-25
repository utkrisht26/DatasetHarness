"""The index must never miss a text that comparing with every one would have found."""

from __future__ import annotations

import random

import pytest

from adh.curation import Decontaminator
from adh.curation.dedup import jaccard
from adh.overlap import OverlapIndex


def _sets(n: int, rng: random.Random) -> list[frozenset[str]]:
    """Random word sets; a third of them are earlier ones with a few words changed."""
    out: list[frozenset[str]] = []
    for _ in range(n):
        words = [f"w{int(rng.paretovariate(0.6)) % 200}" for _ in range(rng.randint(1, 30))]
        if out and rng.random() < 1 / 3:
            words = [w for w in rng.choice(out) if rng.random() < 0.85] + words[:2]
        out.append(frozenset(words))
    return out


@pytest.mark.parametrize("share", [0.0, 0.1, 0.5, 0.7, 0.8, 1.0])
def test_near_holds_every_set_that_reaches_the_share(share):
    rng = random.Random(7)
    earlier = _sets(300, rng)
    index = OverlapIndex()
    for items in earlier:
        index.add(items)
    for items in _sets(200, rng):
        near = list(index.near(items, share))
        assert near == sorted(set(near))
        for n, other in enumerate(earlier):
            if jaccard(items, other) >= share or len(items & other) / len(items) >= share:
                assert n in near


def test_near_leaves_out_what_shares_too_little():
    index = OverlapIndex()
    index.add({"a", "b", "c", "d"})
    index.add({"x", "y", "z"})
    assert list(index.near({"a", "b", "c", "q"}, 0.7)) == [0]
    assert list(index.near({"q", "r", "s"}, 0.1)) == []
    assert list(index.near((), 0.7)) == [0, 1]  # nothing to go by


def test_the_first_matching_span_is_named():
    """A later span that matches better, or in another way, does not change the reason."""
    held_out = "the borrow checker rejects two mutable borrows of one value at a time"
    guard = Decontaminator()
    guard.add("tokio spawns tasks onto a pool of worker threads that steal work from each other")
    guard.add(held_out.replace("rejects", "refuses"))
    guard.add(held_out)
    reason = guard.contamination_reason(held_out.replace("time", "moment"))
    assert reason is not None and reason.startswith("paraphrase of held-out span 1:")
