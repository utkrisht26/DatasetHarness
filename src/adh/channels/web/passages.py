"""Cut a page into the passages worth grounding on.

A record is written from the first 4,000 characters of its chunk. Kept whole, a page of
60,000 characters gives every record the same introduction and the rest of the download is
wasted. Cut at its headings, the same page grounds several different records, so a dataset
needs far fewer pages.

Which passages to keep is decided by how much of the topic's vocabulary they use. That is
retrieval over a page already judged worth reading, not a verdict: whoever writes the
record still declines material that teaches nothing.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

PASSAGE_CHARS = 3_500  # with its headings, under what the generator reads
MAX_PASSAGES_PER_PAGE = 6
_MIN_CHARS = 400  # a shorter piece joins its neighbour instead of standing alone
_FULL_LINE_WORDS = 12  # a line this long may say something; a menu entry or a link does not
_MIN_SUBSTANCE = 0.65  # share of the words that must stand in such lines, or in code

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_TITLE_RE = re.compile(r"^#\s.*$", re.MULTILINE)
_WORD_RE = re.compile(r"[a-z0-9]+")
# In any script; those written without spaces count by the character.
_ANY_WORD_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]|[^\W_]+")


def relevant_passages(
    markdown: str, terms: Iterable[str], *, most: int = MAX_PASSAGES_PER_PAGE
) -> list[str]:
    """The passages of ``markdown`` that use ``terms`` most, in page order.

    A page that fits in one passage is returned as it is. When nothing matches, the
    opening is returned: a page can cover a topic in words of its own.

    Lists of links or of books are left out, even if that leaves nothing. "See also" names the
    topic in every line and explains nothing, and a model that has to write from it makes
    things up.
    """
    if len(markdown) <= PASSAGE_CHARS + _MIN_CHARS:
        return [markdown]
    passages = split_passages(markdown)
    # The page title names the topic above every passage, whatever the passage is about.
    bodies = [_TITLE_RE.sub("", p.body) for p in passages]
    scores = _coverage(bodies, set(_words(" ".join(terms))))
    substance = [_substance(body) for body in bodies]
    readable = [i for i in range(len(passages)) if substance[i] >= _MIN_SUBSTANCE]
    best = sorted(readable, key=lambda i: (-scores[i] * substance[i], i))[:most]
    chosen = [i for i in sorted(best) if scores[i] > 0] or readable[:1]
    return [passages[i].text for i in chosen]


@dataclass(frozen=True)
class Passage:
    """A piece of a page, and the headings above it that say what it is part of."""

    headings: tuple[str, ...]
    body: str

    @property
    def text(self) -> str:
        return "\n\n".join([*self.headings, self.body])


def split_passages(markdown: str) -> list[Passage]:
    """The page in pieces of at most about ``PASSAGE_CHARS``, cut at headings if possible."""
    out: list[Passage] = []
    trail: dict[int, str] = {}  # heading level -> heading line, for the current position
    above: list[str] = []  # the headings that lead to the piece being filled
    piece: list[str] = []
    size = 0

    def close() -> None:
        nonlocal piece, size
        body = "\n\n".join(piece).strip()
        if body:
            out.append(Passage(tuple(line for line in above if line not in piece), body))
        piece, size = [], 0

    for block in _blocks(markdown):
        heading = _HEADING_RE.match(block)
        if size + len(block) > PASSAGE_CHARS or (heading and size >= PASSAGE_CHARS // 2):
            if size >= _MIN_CHARS or not heading:
                close()
        if heading:
            level = len(heading.group(1))
            trail = {n: line for n, line in trail.items() if n < level}
            trail[level] = block
        if not piece:
            above = [line for line in trail.values() if line != block]
        piece.append(block)
        size += len(block) + 2
    close()
    return out


def _blocks(markdown: str) -> list[str]:
    """Paragraphs, with headings and fenced code on their own and long ones cut up."""
    out: list[str] = []
    lines: list[str] = []
    fenced = False

    def close() -> None:
        text = "\n".join(lines).strip("\n")
        lines.clear()
        for start in range(0, len(text), PASSAGE_CHARS):
            out.append(text[start : start + PASSAGE_CHARS])

    for line in markdown.splitlines():
        fence = line.lstrip().startswith("```")
        if not fenced and (not line.strip() or _HEADING_RE.match(line)):
            close()
            if line.strip():
                out.append(line.strip())
            continue
        lines.append(line)
        if fence:
            fenced = not fenced
    close()
    return out


def _substance(body: str) -> float:
    """The share of a passage's words that stand in sentences or in code.

    No list of headings to skip ("References"), which would hold for one language and site.
    A line of a sentence is long and mostly plain words; one that cites a book is long too,
    but made of names, titles and numbers.
    """
    full = total = 0
    fenced = False
    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        words = _ANY_WORD_RE.findall(line)
        plain = sum(1 for word in words if word[0].isalpha() and not word[0].isupper())
        total += len(words)
        if fenced or (len(words) >= _FULL_LINE_WORDS and plain >= len(words) / 2):
            full += len(words)
    return full / total if total else 0.0


def _coverage(passages: list[str], terms: set[str]) -> list[float]:
    """Topic words per passage; a word found in few passages tells them apart, so it counts more."""
    counts = [Counter(w for w in _words(p) if w in terms) for p in passages]
    spread = Counter(word for found in counts for word in found)
    weight = {w: math.log(1 + len(passages) / n) for w, n in spread.items()}
    return [sum(weight[w] * n / (n + 1) for w, n in found.items()) for found in counts]


def _words(text: str) -> list[str]:
    words = (w for w in _WORD_RE.findall(text.lower()) if len(w) > 1)
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]
