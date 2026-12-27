"""Train/test leakage guard (OUTLINE §2.4, PHASE0-CONTRACT §0.3 invariant).

Builds an n-gram index from the held-out eval sets named in ``decontaminate_against``
and flags any candidate that shares an n-gram with them (``contamination_flag``).
Decontamination is **mandatory before anything enters an eval split**; the format
stage uses the flag to keep contaminated records out of validation/test.

Two detection layers:

* **Exact n-gram** (deterministic core) — any shared ``ngram``-gram with a held-out
  span flags the candidate outright.
* **Paraphrase gate** (OUTLINE §2.4 step 9, deterministic stand-in for LLM-paraphrase
  decontamination) — normalized **token-set Jaccard** plus **contiguous
  ``paraphrase_ngram``-gram containment ratio** against each held-out span. Catches
  rephrased copies (synonym swaps, light rewording) that defeat every exact window:
  a single well-placed synonym can break all shared 13-grams while leaving the token
  sets near-identical. Below :data:`MIN_FUZZY_TOKENS` there is too little signal for
  reliable fuzzy matching, so only the exact index decides.

The thresholds default to the documented :data:`DEFAULT_PARAPHRASE_*` values.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from adh.overlap import OverlapIndex

from .dedup import jaccard, word_ngrams

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[^\W_]+")  # letters and digits of any script
_TEXT_KEYS = ("input", "output", "text", "question", "answer", "prompt", "completion")

# Sane paraphrase-gate defaults when no spec config supplies them. 0.7 token-set
# Jaccard / 0.5 contiguous 8-gram containment flag rephrased copies while sparing
# topically-similar-but-distinct text; below 6 tokens fuzzy matching is noise.
DEFAULT_PARAPHRASE_JACCARD = 0.7
DEFAULT_PARAPHRASE_OVERLAP = 0.5
DEFAULT_PARAPHRASE_NGRAM = 8
MIN_FUZZY_TOKENS = 6


@dataclass
class Decontaminator:
    """Flags candidates overlapping the held-out eval set (exact + paraphrase)."""

    ngram: int = 13
    paraphrase_jaccard: float = DEFAULT_PARAPHRASE_JACCARD
    paraphrase_overlap: float = DEFAULT_PARAPHRASE_OVERLAP
    paraphrase_ngram: int = DEFAULT_PARAPHRASE_NGRAM
    min_fuzzy_tokens: int = MIN_FUZZY_TOKENS
    _index: set[str] = field(default_factory=set)
    # per held-out span: (normalized token set, contiguous n-gram set)
    _ref_spans: list[tuple[frozenset[str], frozenset[str]]] = field(default_factory=list)
    # which spans hold a word, and which an n-gram
    _with_word: OverlapIndex = field(default_factory=OverlapIndex, repr=False)
    _with_gram: OverlapIndex = field(default_factory=OverlapIndex, repr=False)

    @property
    def active(self) -> bool:
        return bool(self._index or self._ref_spans)

    @classmethod
    def from_paths(
        cls,
        paths: list[str],
        *,
        ngram: int = 13,
        base_dir: Path | None = None,
        paraphrase_jaccard: float = DEFAULT_PARAPHRASE_JACCARD,
        paraphrase_overlap: float = DEFAULT_PARAPHRASE_OVERLAP,
        paraphrase_ngram: int = DEFAULT_PARAPHRASE_NGRAM,
    ) -> Decontaminator:
        d = cls(
            ngram=ngram,
            paraphrase_jaccard=paraphrase_jaccard,
            paraphrase_overlap=paraphrase_overlap,
            paraphrase_ngram=paraphrase_ngram,
        )
        for ref in paths:
            p = Path(base_dir or "", ref)
            if not p.exists():
                logger.warning("decontaminate_against path missing: %s", ref)
                continue
            for text in _iter_texts(p):
                d.add(text)
        return d

    def add(self, text: str) -> None:
        """Ingest one held-out span into both the exact index and the fuzzy refs."""
        tokens = _WORD_RE.findall((text or "").lower())
        if not tokens:
            return
        self._index |= word_ngrams(text, self.ngram)
        span = frozenset(tokens), word_ngrams(text, self.paraphrase_ngram)
        self._ref_spans.append(span)
        self._with_word.add(span[0])
        self._with_gram.add(span[1])

    def contamination_reason(self, text: str) -> str | None:
        """Why the text is contaminated, or ``None`` — exact hit first, then gates."""
        if not self.active:
            return None
        if word_ngrams(text, self.ngram) & self._index:
            return f"exact {self.ngram}-gram overlap with held-out set"
        tokens = _WORD_RE.findall((text or "").lower())
        if len(tokens) < self.min_fuzzy_tokens:
            return None
        token_set = frozenset(tokens)
        cand_grams = word_ngrams(text, self.paraphrase_ngram)
        similar = self._with_word.near(token_set, self.paraphrase_jaccard)
        copied = self._with_gram.near(cand_grams, self.paraphrase_overlap)
        for pos in sorted({*similar, *copied}):
            ref_tokens, ref_grams = self._ref_spans[pos]
            similarity = jaccard(token_set, ref_tokens)
            if similarity >= self.paraphrase_jaccard:
                return (
                    f"paraphrase of held-out span {pos}: token-set Jaccard "
                    f"{similarity:.2f} >= threshold {self.paraphrase_jaccard:.2f}"
                )
            if cand_grams and ref_grams:
                containment = len(cand_grams & ref_grams) / len(cand_grams)
                if containment >= self.paraphrase_overlap:
                    return (
                        f"paraphrase of held-out span {pos}: {self.paraphrase_ngram}-gram "
                        f"containment {containment:.2f} >= threshold {self.paraphrase_overlap:.2f}"
                    )
        return None

    def is_contaminated(self, text: str) -> bool:
        return self.contamination_reason(text) is not None


def _iter_texts(path: Path):
    """Yield text spans from a held-out set (JSONL of records, or plain text)."""
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                yield line
                continue
            if isinstance(obj, dict):
                parts = [str(obj[k]) for k in _TEXT_KEYS if obj.get(k)]
                yield " ".join(parts) if parts else json.dumps(obj)
            else:
                yield str(obj)
    else:
        yield path.read_text(encoding="utf-8")
