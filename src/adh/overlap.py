"""Finds the earlier texts a new one can resemble, without comparing it with all of them.

Texts are sets of words or phrases here. Two that are alike share many, and most of what a
text says is rare, so its rarest phrases lead to the few texts worth comparing.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Collection, Iterable


class OverlapIndex:
    """Which sets hold an item. Sets are known by their position: the first added is 0."""

    def __init__(self) -> None:
        self._n = 0
        self._holders: defaultdict[str, list[int]] = defaultdict(list)

    def add(self, items: Collection[str]) -> None:
        for item in items:
            self._holders[item].append(self._n)
        self._n += 1

    def near(self, items: Collection[str], share: float) -> Iterable[int]:
        """The sets, in order, that can hold at least ``share`` of the distinct ``items``.

        None is missing, but some may hold less: the caller still compares. A set whose
        Jaccard similarity to ``items`` is at least ``share`` is always among them.
        """
        needed = math.ceil(share * len(items) - 1e-9)  # 0.7 * 10 must not make 8
        if needed <= 0:
            return range(self._n)
        held = [self._holders[item] for item in items if item in self._holders]
        # A set with ``needed`` of them lacks at most the rest, so it holds one of any
        # ``len(held) - needed + 1``. The rarest lead to the fewest sets.
        held.sort(key=len)
        return sorted({n for holders in held[: max(len(held) - needed + 1, 0)] for n in holders})
