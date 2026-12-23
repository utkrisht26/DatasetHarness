"""Drops menus and boilerplate from a page without taking words out of its sentences.

Crawl4AI's filter scores every element on its own, also the ones within a sentence. A linked
term has a long address and little text, so it was cut out: "They checked levels with a
*chorobates*, a wooden frame" lost its subject, and a writer that saw the rest made one up.
Import this lazily, it needs Crawl4AI.
"""

from __future__ import annotations

from typing import Any

from bs4 import NavigableString
from crawl4ai.content_filter_strategy import PruningContentFilter

# Elements that mark up words. Anything else is a block, and is judged on its own.
_INLINE = frozenset(
    "a abbr b bdi bdo cite code data del dfn em i ins kbd mark q ruby s samp small span "
    "strong sub sup time u var".split()
)


def _within_sentence(node: Any) -> bool:
    """Whether words stand next to the element, directly or around the markup it is in."""
    while node.name in _INLINE and node.parent is not None:
        if any(
            type(text) is NavigableString and any(c.isalnum() for c in text)
            for text in node.parent.find_all(string=True, recursive=False)
        ):
            return True
        node = node.parent
    return False


def _is_footnote_mark(node: Any) -> bool:
    links = node.find_all("a")
    return (
        node.name == "sup"
        and bool(links)
        and all(str(a.get("href", "")).startswith("#") for a in links)
    )


class SentencePruningFilter(PruningContentFilter):
    """Judges a block as a whole. What it keeps loses its footnote marks and nothing else."""

    def _prune_tree(self, node: Any) -> None:
        if getattr(node, "name", None) and _within_sentence(node):
            if _is_footnote_mark(node):
                node.decompose()
            else:
                for mark in node.find_all("sup"):
                    if _is_footnote_mark(mark):
                        mark.decompose()
            return
        super()._prune_tree(node)
