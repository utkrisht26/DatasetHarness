"""Heuristic quality filters — the cheapest verification stage (OUTLINE §2.3 step 2).

A deterministic Gopher/C4-style gate that rejects degenerate content before any
model or verifier is spent on it: too short, symbol soup, heavy line/n-gram
repetition, and (for prose) unnaturally low stopword ratio. Prose-specific checks are
relaxed for ``code`` modality. Thresholds are lenient by design — this stage removes
junk, it does not judge quality (that is the jury's job). RESEARCH §QC flags dialect
skew in stopword filters, so the stopword floor only applies to long-enough English.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

_WORD_RE = re.compile(r"\S+")
_HAS_CONTENT_RE = re.compile(r"\w")
_CODE_FENCE_RE = re.compile(r"^(?:```|~~~)[\w+#.-]*$")


def _is_structural(line: str) -> bool:
    """A stripped line with no content of its own: punctuation only, or a code fence."""
    return not _HAS_CONTENT_RE.search(line) or bool(_CODE_FENCE_RE.match(line))


# A record that talks about "the provided index" / "the supplied listing" / "this
# excerpt" is about its grounding document, not the domain — it is meaningless to a
# reader who never saw that context. "provided"/"supplied" alone are not enough
# ("calls the provided closure" is fine), so a document noun must follow closely.
_SOURCE_REFERENCE_RE = re.compile(
    r"\b(?:the|this)\s+(?:provided|supplied)\s+(?:[\w'-]+\s+){0,4}?"
    r"(?:context|source|text|excerpt|passage|document|index|listing|page|snippet|material|article)s?\b"
    r"|\b(?:the|this)\s+excerpt\b"
    r"|\bsource\s+context\b"
    r"|\breference\s+material\b"
    # "... though the material does not explain why", "according to the text"
    r"|\b(?:the|this)\s+(?:source\s+)?(?:material|passage|text|article|source)\s+"
    r"(?:(?:does|do|did)\s+not\s+|doesn't\s+|only\s+|also\s+)?"
    r"(?:explain|mention|state|say|describe|specif(?:y|ie))s?\b"
    r"|\b(?:according\s+to|as\s+(?:described|stated|mentioned|noted|explained)\s+in)\s+"
    r"(?:the|this)\s+(?:material|passage|text|article|source)\b"
    # "as seen in Figure 1e": a text record has no figures
    r"|\b(?:in|see|by|from)\s+fig(?:ures?|s)?\.?\s+S?\d+[a-z]?\b"
    r"|\b(?:see|(?:as|seen|shown|given|listed)\s+in)\s+table\s+S?\d+[a-z]?\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    "the a an and or but of to in on for with is are was were be been it this that "
    "as at by from you i we they he she".split()
)


@dataclass(frozen=True)
class QualityResult:
    ok: bool
    reason: str = ""


@dataclass(frozen=True)
class QualityFilter:
    """Bounded, deterministic degenerate-content rejector."""

    min_words: int = 2
    max_words: int = 100_000
    max_symbol_ratio: float = 0.30
    max_dup_line_ratio: float = 0.35
    max_top_ngram_ratio: float = 0.25
    min_stopword_ratio: float = 0.03
    ngram: int = 8

    def check(self, text: str, *, modality: str = "text") -> QualityResult:
        text = (text or "").strip()
        if not text:
            return QualityResult(False, "empty output")
        words = _WORD_RE.findall(text)
        n = len(words)
        if n < self.min_words:
            return QualityResult(False, f"too short: {n} words < {self.min_words}")
        if n > self.max_words:
            return QualityResult(False, f"too long: {n} words > {self.max_words}")

        alpha = sum(c.isalnum() or c.isspace() for c in text)
        symbol_ratio = 1.0 - alpha / len(text)
        if symbol_ratio > self.max_symbol_ratio:
            return QualityResult(
                False, f"symbol ratio {symbol_ratio:.2f} > {self.max_symbol_ratio}"
            )

        dup = self._dup_line_ratio(text)
        if dup > self.max_dup_line_ratio:
            return QualityResult(
                False, f"duplicate-line ratio {dup:.2f} > {self.max_dup_line_ratio}"
            )

        top = self._top_ngram_ratio(words)
        if top > self.max_top_ngram_ratio:
            return QualityResult(False, f"repetition: top {self.ngram}-gram ratio {top:.2f}")

        # prose-only: natural English has stopwords; code does not.
        if modality != "code" and n >= 20:
            sw = sum(1 for w in words if w.lower().strip(".,;:!?") in _STOPWORDS) / n
            if sw < self.min_stopword_ratio:
                return QualityResult(False, f"stopword ratio {sw:.3f} < {self.min_stopword_ratio}")

        return QualityResult(True, "")

    def check_standalone(self, text: str) -> QualityResult:
        """Reject text that refers to its grounding source instead of the subject."""
        match = _SOURCE_REFERENCE_RE.search(text or "")
        if match:
            return QualityResult(False, f"refers to its source document: {match.group(0)!r}")
        return QualityResult(True, "")

    def _dup_line_ratio(self, text: str) -> float:
        # Structural lines (closing braces, code fences) repeat in any code answer;
        # only lines that carry content count toward repetition.
        lines = [s for s in (ln.strip() for ln in text.splitlines()) if s and not _is_structural(s)]
        if len(lines) < 2:
            return 0.0
        counts = Counter(lines)
        duplicated = sum(c for c in counts.values() if c > 1)
        return duplicated / len(lines)

    def _top_ngram_ratio(self, words: list[str]) -> float:
        if len(words) < self.ngram * 2:
            return 0.0
        grams = Counter(
            tuple(words[i : i + self.ngram]) for i in range(len(words) - self.ngram + 1)
        )
        top = grams.most_common(1)[0][1]
        return top / sum(grams.values())
