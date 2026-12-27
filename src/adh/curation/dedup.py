"""Near-duplicate detection (OUTLINE §2.4) — a first-class subsystem, not a footnote.

Assigns every candidate a ``dedup_cluster_id`` and an ``is_duplicate`` flag (the first
member of a cluster is the representative; the rest are duplicates). ``minhash`` uses
MinHash + LSH banding (``datasketch`` when installed, a pure-Python MinHash fallback
otherwise) at the job's ``jaccard`` threshold; ``exact`` clusters by normalized-text
hash. Scope defaults to per-shard — global MinHash can delete higher-quality recurring
content (RESEARCH §QC), so the job spec warns when asked for that.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, replace

from adh.overlap import OverlapIndex
from adh.provenance import sha256_hex

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[^\W_]+")  # letters and digits of any script


@dataclass(frozen=True)
class DedupAssignment:
    cluster_id: str
    is_duplicate: bool


@dataclass
class Deduper:
    """Clusters near-duplicate texts; order-stable (first seen is the representative)."""

    method: str = "minhash"
    ngram: int = 5
    jaccard: float = 0.8
    num_perm: int = 128

    def cluster(self, texts: list[str]) -> list[DedupAssignment]:
        index = self.index()
        return [index.add(t) for t in texts]

    def index(self) -> DedupIndex:
        """An empty incremental index applying this deduper's policy."""
        return DedupIndex(self)

    def cluster_per_split(self, items: list[tuple[str, str]]) -> list[DedupAssignment]:
        """Cluster ``(split, text)`` pairs independently within each split.

        A duplicate never spans shards: identical text landing in two splits yields
        two representatives (one per shard), so eval splits keep their own copies of
        recurring content (RESEARCH §QC). Cluster ids carry a ``"<split>:"`` prefix;
        input order is preserved in the output.
        """
        indexes: defaultdict[str, DedupIndex] = defaultdict(self.index)
        return [
            replace(found, cluster_id=f"{split}:{found.cluster_id}")
            for split, found in ((split, indexes[split].add(text)) for split, text in items)
        ]


class DedupIndex:
    """Incremental near-dedup: ``add`` texts one at a time, first seen is the representative.

    Batch :meth:`Deduper.cluster` is this index fed in order, so a running count of
    distinct texts always agrees with what a later batch clustering would keep.
    """

    def __init__(self, deduper: Deduper) -> None:
        self._d = deduper
        self._n = 0
        self._exact_seen: set[str] = set()
        self._lsh = None
        self._cluster_of: dict[int, str] = {}
        self._reps: list[tuple[frozenset[str], str]] = []  # pure-Python fallback
        self._reps_with = OverlapIndex()
        if deduper.method != "exact":
            try:
                from datasketch import MinHash, MinHashLSH

                # Copied for each text, so that its random permutations are drawn once.
                self._empty = MinHash(num_perm=deduper.num_perm)
                self._lsh = MinHashLSH(threshold=deduper.jaccard, num_perm=deduper.num_perm)
            except ImportError:
                logger.info("datasketch not installed; using pure-Python near-dedup fallback")

    def add(self, text: str) -> DedupAssignment:
        if self._d.method == "exact":
            assignment = self._add_exact(text)
        elif self._lsh is not None:
            assignment = self._add_datasketch(text)
        else:
            assignment = self._add_pure(text)
        self._n += 1
        return assignment

    def _add_exact(self, text: str) -> DedupAssignment:
        digest = sha256_hex(" ".join((text or "").lower().split()))
        known = digest in self._exact_seen
        self._exact_seen.add(digest)
        return DedupAssignment(f"clu-{digest[:12]}", known)

    def _add_datasketch(self, text: str) -> DedupAssignment:
        shingles = word_ngrams(text, self._d.ngram)
        if not shingles:
            return DedupAssignment(f"clu-{sha256_hex(text)[:12]}", False)
        m = self._empty.copy()
        m.update_batch([s.encode("utf-8") for s in shingles])
        matches = self._lsh.query(m)
        if matches:
            assignment = DedupAssignment(self._cluster_of[matches[0]], True)
        else:
            assignment = DedupAssignment(f"clu-{sha256_hex(text)[:12]}", False)
        self._lsh.insert(self._n, m)
        self._cluster_of[self._n] = assignment.cluster_id
        return assignment

    def _add_pure(self, text: str) -> DedupAssignment:
        shingles = word_ngrams(text, self._d.ngram)
        for n in self._reps_with.near(shingles, self._d.jaccard) if shingles else ():
            rep_sh, cid = self._reps[n]
            if jaccard(shingles, rep_sh) >= self._d.jaccard:
                return DedupAssignment(cid, True)
        cid = f"clu-{sha256_hex(text)[:12]}"
        self._reps.append((shingles, cid))
        self._reps_with.add(shingles)
        return DedupAssignment(cid, False)


def word_ngrams(text: str, n: int) -> frozenset[str]:
    """Every run of ``n`` words; a shorter text is one run."""
    words = _WORD_RE.findall((text or "").lower())
    return frozenset(" ".join(words[i : i + n]) for i in range(max(len(words) - n + 1, 1))) - {""}


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    shared = len(a & b)
    return shared / (len(a) + len(b) - shared) if a or b else 0.0
