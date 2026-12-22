"""Open Images provider — labelled CC BY photos with no key, no quota and no rate limit.

Open Images V7 publishes, as plain files, which of ~20,000 classes people confirmed to be
visible in each photo. That makes it the most dependable source of images this harness
has: search is a lookup in a local index, so it gives the same answer on every run, and
"has a red panda" was checked by a human instead of inferred from an upload title.

The index covers the validation split (41,620 photos). It is downloaded once (about
45 MB), stored as SQLite under the user cache directory and reused by every later run.
"""

from __future__ import annotations

import csv
import logging
import os
import re
import sqlite3
import tempfile
import threading
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._http import new_client, user_cache_dir
from .provider import MediaHit

logger = logging.getLogger(__name__)

_SPLIT = "validation"
_INDEX_ROOT = "https://storage.googleapis.com/openimages"
_CLASSES_URL = f"{_INDEX_ROOT}/v7/oidv7-class-descriptions.csv"
_LABELS_URL = f"{_INDEX_ROOT}/v7/oidv7-val-annotations-human-imagelabels.csv"
_IMAGES_URL = f"{_INDEX_ROOT}/2018_04/{_SPLIT}/{_SPLIT}-images-with-rotation.csv"
_IMAGE_URL = "https://s3.amazonaws.com/open-images-dataset/" + _SPLIT + "/{image_id}.jpg"

_WORD_RE = re.compile(r"[a-z0-9]+")
_FILLER = frozenset("a an and at by for from in of on the to with".split())
_CHUNK = 64 * 1024
_MAX_TAGS = 12


@dataclass
class OpenImagesProvider:
    """Image search by human-verified label over a local copy of the Open Images index.

    By default every content word of the query must be covered, so "Eiffel tower" finds
    nothing rather than any tower. ``loose=True`` accepts partial matches; a composite
    lists such an instance last, for queries no other source could serve.
    """

    cache_dir: Path = field(default_factory=lambda: user_cache_dir() / "open_images")
    loose: bool = False
    client: Any = None
    supported_media_types: frozenset[str] = frozenset({"image"})
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _classes: list[tuple[str, str, frozenset[str]]] | None = field(
        default=None, init=False, repr=False
    )

    def search(
        self, query: str, *, limit: int, media_types: Collection[str] | None = None
    ) -> list[MediaHit]:
        """Photos showing the query's subject, most completely matching first.

        Returns nothing when no class matches; the other sources cover such queries.
        """
        if media_types and "image" not in media_types:
            return []
        db = self._connect()
        try:
            groups, complete = _match_classes(query, self._load_classes(db))
            if not groups or not (complete or self.loose):
                logger.info("Open Images has no class for %r", query)
                return []
            matches: Counter[str] = Counter()
            for labels in groups:
                marks = ",".join("?" * len(labels))
                matches.update(
                    image_id
                    for (image_id,) in db.execute(
                        f"SELECT DISTINCT image_id FROM present WHERE label IN ({marks})", labels
                    )
                )
            needed = 1 if self.loose else len(groups)
            ranked = sorted(
                (i for i, n in matches.items() if n >= needed), key=lambda i: (-matches[i], i)
            )
            return [self._hit(db, image_id) for image_id in ranked[:limit]]
        finally:
            db.close()

    def download(self, hit: MediaHit) -> Iterable[bytes]:
        with self._http().stream("GET", hit.download_url) as response:
            response.raise_for_status()
            yield from response.iter_bytes(chunk_size=_CHUNK)

    # ------------------------------------------------------------------ mapping
    @staticmethod
    def _hit(db: sqlite3.Connection, image_id: str) -> MediaHit:
        landing, license_url, author, author_url, title = db.execute(
            "SELECT landing_url, license_url, author, author_url, title FROM image WHERE id = ?",
            (image_id,),
        ).fetchone()
        tags = db.execute(
            "SELECT c.name FROM present p JOIN class c ON c.label = p.label"
            " WHERE p.image_id = ? ORDER BY c.name LIMIT ?",
            (image_id, _MAX_TAGS),
        ).fetchall()
        license_ = _license_from_url(license_url)
        credit = f'"{title or "Untitled"}" by {author or "unknown author"}'
        return MediaHit(
            media_id=f"openimages:{image_id}",
            page_url=landing,
            download_url=_IMAGE_URL.format(image_id=image_id),
            title=title,
            tags=tuple(name for (name,) in tags),
            license=license_,
            attribution=f"{credit} ({author_url}), {license_}".replace(" ()", ""),
            media_type="image",
        )

    # -------------------------------------------------------------------- index
    def _connect(self) -> sqlite3.Connection:
        path = self.cache_dir / f"index-v7-{_SPLIT}.sqlite"
        with self._lock:
            if not path.exists():
                self._build(path)
        return sqlite3.connect(path)

    def _load_classes(self, db: sqlite3.Connection) -> list[tuple[str, str, frozenset[str]]]:
        """Only classes some photo actually shows, with their names split into words."""
        if self._classes is None:
            self._classes = [
                (label, name, _words(name))
                for label, name in db.execute("SELECT label, name FROM class")
            ]
        return self._classes

    def _build(self, path: Path) -> None:
        logger.info("downloading the Open Images index (about 45 MB, once) to %s", path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            draft = Path(tmp) / "index.sqlite"
            db = sqlite3.connect(draft)
            db.executescript(
                "CREATE TABLE class (label TEXT PRIMARY KEY, name TEXT);"
                "CREATE TABLE image (id TEXT PRIMARY KEY, landing_url TEXT, license_url TEXT,"
                " author TEXT, author_url TEXT, title TEXT);"
                "CREATE TABLE present (label TEXT, image_id TEXT);"
            )
            db.executemany(
                "INSERT INTO image VALUES (?,?,?,?,?,?)",
                (
                    (
                        r["ImageID"],
                        r["OriginalLandingURL"],
                        r["License"],
                        r["Author"],
                        r["AuthorProfileURL"],
                        r["Title"],
                    )
                    for r in self._rows(_IMAGES_URL)
                ),
            )
            # Confidence 0 means a person confirmed the thing is NOT there.
            db.executemany(
                "INSERT INTO present VALUES (?,?)",
                (
                    (r["LabelName"], r["ImageID"])
                    for r in self._rows(_LABELS_URL)
                    if float(r["Confidence"]) > 0
                ),
            )
            db.execute("DELETE FROM present WHERE image_id NOT IN (SELECT id FROM image)")
            db.executescript(
                "CREATE INDEX present_by_label ON present (label, image_id);"
                "CREATE INDEX present_by_image ON present (image_id, label);"
            )
            used = {label for (label,) in db.execute("SELECT DISTINCT label FROM present")}
            db.executemany(
                "INSERT INTO class VALUES (?,?)",
                (
                    (r["LabelName"], r["DisplayName"])
                    for r in self._rows(_CLASSES_URL)
                    if r["LabelName"] in used
                ),
            )
            db.commit()
            db.close()
            os.replace(draft, path)  # atomic: a killed build never leaves half an index

    def _rows(self, url: str) -> Iterable[dict[str, str]]:
        with self._http().stream("GET", url) as response:
            response.raise_for_status()
            yield from csv.DictReader(response.iter_lines())

    def _http(self):
        if self.client is None:
            self.client = new_client()
        return self.client


def _words(text: str) -> frozenset[str]:
    return frozenset(_singular(word) for word in _WORD_RE.findall(text.lower()))


def _singular(word: str) -> str:
    """Enough for matching class names; both sides go through it."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        return word[:-1]
    return word


def _match_classes(
    query: str, classes: list[tuple[str, str, frozenset[str]]]
) -> tuple[list[list[str]], bool]:
    """Classes whose whole name occurs in the query, and whether they cover all of it.

    Each inner list is one thing to look for (some things have several class ids). Only the
    most specific names count: "red panda in a tree" gives "Red panda" and "Tree" but not
    "Panda", which is a different animal.
    """
    wanted = _words(query) - _FILLER
    by_name: dict[frozenset[str], list[str]] = defaultdict(list)
    for label, _name, words in classes:
        if words and words <= wanted:
            by_name[words].append(label)
    specific = [words for words in by_name if not any(words < other for other in by_name)]
    covered = frozenset().union(*specific)
    return [by_name[words] for words in specific], covered == wanted


def _license_from_url(url: str) -> str:
    """``https://creativecommons.org/licenses/by/2.0/`` -> ``CC-BY-2.0``."""
    match = re.search(r"creativecommons\.org/licenses/([a-z-]+)/([\d.]+)", url or "")
    return f"CC-{match.group(1).upper()}-{match.group(2)}" if match else "unknown"
