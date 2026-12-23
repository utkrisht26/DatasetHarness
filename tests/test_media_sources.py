"""The keyless image sources and the shared handling of rate limits.

Response shapes were taken from the live services; no test here touches the network.
"""

from __future__ import annotations

import pytest

from adh.channels.media import CompositeMediaProvider, InMemoryMediaProvider, MediaHit
from adh.channels.media import _http
from adh.channels.media._http import SourceExhaustedError, get_json
from adh.channels.media.commons import CommonsMediaProvider
from adh.channels.media.openimages import OpenImagesProvider


class _Response:
    def __init__(self, payload=None, *, status=200, headers=None, text=""):
        self.payload, self.status_code = payload, status
        self.headers = headers or {}
        self.text = text

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_lines(self):
        yield from self.text.splitlines()

    def iter_bytes(self, chunk_size=None):
        yield b"bytes"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Client:
    """Serves queued JSON replies to ``get`` and files by name to ``stream``."""

    def __init__(self, *replies, files=None):
        self.replies, self.files = list(replies), files or {}
        self.gets: list[dict] = []
        self.streamed: list[str] = []

    def get(self, url, params=None, headers=None):
        self.gets.append(params or {})
        return self.replies.pop(0)

    def stream(self, method, url):
        self.streamed.append(url)
        return _Response(text=self.files.get(url.rsplit("/", 1)[-1], ""))


@pytest.fixture
def waits(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(_http, "_sleep", slept.append)
    return slept


# ------------------------------------------------------------------ rate limits
def test_a_short_rate_limit_is_waited_out(waits):
    client = _Client(_Response(status=429, headers={"retry-after": "7"}), _Response({"ok": 1}))

    assert get_json(client, "https://x.example") == {"ok": 1}
    assert waits == [7.0]


def test_a_limit_shared_with_others_is_given_time_to_clear(waits):
    full = _Response(status=429, headers={"retry-after": "1"})
    client = _Client(full, full, full, full, _Response({"ok": 1}))

    assert get_json(client, "https://x.example") == {"ok": 1}
    assert waits == [1.0, 2.0, 4.0, 8.0]


def test_a_source_that_stays_full_is_left_within_a_minute(waits):
    client = _Client(*[_Response(status=429, headers={"retry-after": "1"})] * 20)

    with pytest.raises(SourceExhaustedError):
        get_json(client, "https://x.example")
    assert 0 < sum(waits) <= 60


def test_a_long_rate_limit_ends_the_source_instead_of_sleeping(waits):
    client = _Client(_Response(status=429, headers={"retry-after": "46000"}))

    with pytest.raises(SourceExhaustedError, match="46000"):
        get_json(client, "https://x.example")
    assert waits == []


def test_an_exhausted_source_is_not_asked_again(caplog):
    class Spent:
        supported_media_types = frozenset({"image"})
        calls = 0

        def search(self, query, *, limit, media_types=None):
            self.calls += 1
            raise SourceExhaustedError("daily quota used")

    spent = Spent()
    backup = InMemoryMediaProvider(
        hits=[MediaHit("a", "p", "d", title="lake", media_type="image", content=b"x")],
        supported_media_types=frozenset({"image"}),
    )
    composite = CompositeMediaProvider([spent, backup])

    for _ in range(3):
        assert [h.media_id for h in composite.search("lake", limit=5, media_types=("image",))]
    assert spent.calls == 1
    assert caplog.text.count("daily quota used") == 1


class Busy:
    """A source that turns the first ``refusals`` requests away for ``wait`` seconds."""

    def __init__(self, refusals, wait=46.0, media_type="video"):
        self.refusals, self.wait = refusals, wait
        self.supported_media_types = frozenset({media_type})

    def search(self, query, *, limit, media_types=None):
        if self.refusals:
            self.refusals -= 1
            raise SourceExhaustedError("busy", retry_after=self.wait)
        return [MediaHit("v", "p", "d", title="waves", media_type="video", content=b"x")]


@pytest.fixture
def patience(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr("adh.channels.media.composite._sleep", slept.append)
    return slept


def test_the_only_source_is_waited_for(patience):
    """Commons is the one keyless source of video; a run gave up when told to wait 46 s."""
    composite = CompositeMediaProvider([Busy(2)])

    assert composite.search("waves", limit=5, media_types=("video",))
    assert patience == [46.0, 46.0]


@pytest.mark.parametrize("busy", [Busy(99), Busy(1, wait=7200.0), Busy(1, wait=None)])
def test_a_source_that_stays_busy_is_not_an_empty_result(patience, busy):
    composite = CompositeMediaProvider([busy])

    for _ in range(2):  # the second time without asking again
        with pytest.raises(SourceExhaustedError, match="Busy: busy"):
            composite.search("waves", limit=5, media_types=("video",))
    assert sum(patience) <= 300


class Offline(Busy):
    def search(self, query, *, limit, media_types=None):
        if self.refusals:
            self.refusals -= 1
            raise ConnectionError("network is unreachable")
        return super().search(query, limit=limit, media_types=media_types)


def test_a_lost_network_is_not_an_empty_result():
    """A top-up search without a network ended the run as "no further assets"."""
    composite = CompositeMediaProvider([Offline(1)])

    with pytest.raises(SourceExhaustedError, match="Offline: network is unreachable"):
        composite.search("waves", limit=5)
    assert composite.search("waves", limit=5)  # the network is back: it is asked again


def test_with_another_source_left_nobody_waits(patience):
    backup = InMemoryMediaProvider(
        hits=[MediaHit("b", "p", "e", title="waves", media_type="video", content=b"x")],
        supported_media_types=frozenset({"video"}),
    )
    composite = CompositeMediaProvider([Busy(1), backup])

    assert [h.media_id for h in composite.search("waves", limit=5)] == ["b"]
    assert patience == []


# ------------------------------------------------------------------ Open Images
_FILES = {
    "oidv7-class-descriptions.csv": (
        "LabelName,DisplayName\n"
        "/m/rp,Red panda\n/m/p,Panda\n/m/t,Tree\n/m/tw,Tower\n/m/unused,Unicorn\n"
    ),
    "validation-images-with-rotation.csv": (
        "ImageID,Subset,OriginalURL,OriginalLandingURL,License,AuthorProfileURL,Author,Title\n"
        "i1,validation,o,https://f.example/1,https://creativecommons.org/licenses/by/2.0/,"
        "https://f.example/u,Ann,Napping\n"
        "i2,validation,o,https://f.example/2,https://creativecommons.org/licenses/by/2.0/,,Bo,\n"
        "i3,validation,o,https://f.example/3,https://creativecommons.org/licenses/by/2.0/,,Cy,T\n"
    ),
    "oidv7-val-annotations-human-imagelabels.csv": (
        "ImageID,Source,LabelName,Confidence\n"
        "i1,verification,/m/rp,1\ni1,verification,/m/t,1\n"
        "i2,verification,/m/rp,1\ni2,verification,/m/t,0\n"
        "i3,verification,/m/p,1\ni3,verification,/m/tw,1\n"
        "gone,verification,/m/rp,1\n"
    ),
}


def _open_images(tmp_path, **over):
    client = _Client(files=_FILES)
    return OpenImagesProvider(cache_dir=tmp_path, client=client, **over), client


def test_a_library_that_never_finishes_a_file_is_given_up(monkeypatch):
    """Its bytes kept the client's own timeout from ever striking, and the run stood still."""
    passed = iter(range(0, 100_000, 10))
    monkeypatch.setattr("adh.net.httpfetch._clock", lambda: next(passed))

    class Dripping(_Response):
        def iter_bytes(self, chunk_size=None):
            assert chunk_size is None, "waits for a full piece, however long that takes"
            while True:
                yield b"x"

    class Client:
        def stream(self, method, url):
            return Dripping()

    hit = MediaHit("1", "https://x.example/1", "https://x.example/1.webm", title="A clip")

    with pytest.raises(TimeoutError):
        list(CommonsMediaProvider(client=Client()).download(hit))


def test_open_images_finds_photos_by_confirmed_label(tmp_path):
    provider, _ = _open_images(tmp_path)

    hits = provider.search("Red pandas", limit=10)

    # i3 shows a (giant) panda, which is another animal; "gone" has no licence row
    assert [h.media_id for h in hits] == ["openimages:i1", "openimages:i2"]
    assert hits[0].license == "CC-BY-2.0"
    assert "Ann" in hits[0].attribution
    assert hits[0].tags == ("Red panda", "Tree")
    assert hits[0].download_url.endswith("/validation/i1.jpg")


def test_open_images_wants_every_thing_in_the_query(tmp_path):
    provider, _ = _open_images(tmp_path)

    # i2 was checked and has no tree
    assert [h.media_id for h in provider.search("red panda in a tree", limit=5)] == [
        "openimages:i1"
    ]
    assert provider.search("Eiffel tower", limit=5) == []


def test_loose_matching_puts_the_best_match_first(tmp_path):
    provider, _ = _open_images(tmp_path, loose=True)

    assert [h.media_id for h in provider.search("red panda in a tree", limit=5)] == [
        "openimages:i1",
        "openimages:i2",
    ]
    assert [h.media_id for h in provider.search("Eiffel tower", limit=5)] == ["openimages:i3"]


def test_the_index_is_downloaded_once(tmp_path):
    first, client = _open_images(tmp_path)
    first.search("tree", limit=1)
    assert len(client.streamed) == 3

    second, client = _open_images(tmp_path)
    assert second.search("tree", limit=1)
    assert client.streamed == []


def test_a_broken_index_download_leaves_nothing_behind(tmp_path):
    client = _Client(files={"validation-images-with-rotation.csv": "ImageID\nx\n"})

    with pytest.raises(KeyError):
        OpenImagesProvider(cache_dir=tmp_path, client=client).search("tree", limit=1)
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------- Wikimedia Commons
def _page(index, title, license_, *, mime="image/jpeg", **info):
    return {
        "pageid": 100 + index,
        "ns": 6,
        "title": title,
        "index": index,
        "imageinfo": [
            {
                "width": 4000,
                "height": 3000,
                "thumburl": f"https://upload.example/1280px-{index}.jpg",
                "thumbwidth": 1280,
                "thumbheight": 960,
                "url": f"https://upload.example/{index}.jpg",
                "descriptionurl": f"https://commons.example/wiki/{index}",
                "mime": mime,
                "extmetadata": {
                    "LicenseShortName": {"value": license_},
                    "Artist": {"value": '<a href="//x.example">A.&nbsp;Person</a>'},
                },
                **info,
            }
        ],
    }


def test_commons_hits_carry_licence_credit_and_a_modest_size():
    reply = {
        "query": {
            "pages": [
                _page(2, "File:Second.jpg", "CC0"),
                _page(1, "File:Eiffel Tower.JPG", "CC BY-SA 3.0"),
                _page(3, "File:Scan.tif", "CC BY 4.0", mime="image/tiff"),
                _page(4, "File:Logo.png", "Fair use", mime="image/png"),
            ]
        }
    }
    provider = CommonsMediaProvider(client=_Client(_Response(reply)))

    hits = provider.search("Eiffel tower", limit=10, media_types=("image",))

    assert [(h.title, h.license) for h in hits] == [
        ("Eiffel Tower", "CC-BY-SA-3.0"),
        ("Second", "CC0-1.0"),
        ("Logo", "unknown"),  # what the licence is not known to allow, it does not allow
    ]
    assert hits[0].attribution == (
        '"Eiffel Tower" by A. Person, CC BY-SA 3.0, via Wikimedia Commons'
    )
    assert hits[0].download_url == "https://upload.example/1280px-1.jpg"
    assert (hits[0].width, hits[0].height) == (1280, 960)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("CC BY 4.0", "CC-BY-4.0"),
        ("CC BY-SA 2.0 de", "CC-BY-SA-2.0"),
        ("CC BY-NC-SA 4.0", "CC-BY-NC-SA-4.0"),
        ("Public domain", "public-domain"),
        ("GFDL", "unknown"),
        ("", "unknown"),
    ],
)
def test_commons_licence_names(name, expected):
    reply = {"query": {"pages": [_page(1, "File:A.jpg", name)]}}

    [hit] = CommonsMediaProvider(client=_Client(_Response(reply))).search(
        "a", limit=1, media_types=("image",)
    )

    assert hit.license == expected


def _file(type_, width, height, name):
    return {"type": type_, "width": width, "height": height, "src": f"https://up.example/{name}"}


def test_commons_clips_are_webm_of_at_most_1080p():
    """No transcode is H.264, and originals run to hundreds of megabytes."""
    big = _page(1, "File:Waves.webm", "CC BY-SA 4.0", mime="video/webm")
    big["videoinfo"] = [
        {
            **big.pop("imageinfo")[0],
            "duration": 39.1,
            "width": 3840,
            "height": 2160,
            "derivatives": [
                _file('video/webm; codecs="vp9, opus"', 854, 480, "480p.webm"),
                _file('video/quicktime; codecs="mp4v"', 640, 360, "360p.mov"),
                _file('video/webm; codecs="vp9, opus"', 1920, 1080, "1080p.webm"),
            ],
        }
    ]
    client = _Client(_Response({"query": {"pages": [big]}}))

    [hit] = CommonsMediaProvider(client=client).search("waves", limit=5, media_types=("video",))

    assert client.gets[0]["gsrsearch"] == "filetype:video waves"
    assert (hit.media_type, hit.duration_s, hit.width, hit.height) == ("video", 39.1, 1920, 1080)
    assert hit.download_url == "https://up.example/1080p.webm"
    assert hit.license == "CC-BY-SA-4.0"


def test_commons_busy_reply_is_retried_not_read_as_no_results(waits):
    busy = {"error": {"code": "cirrussearch-too-busy-error", "info": "Search is too busy."}}
    found = {"query": {"pages": [_page(1, "File:A.jpg", "CC0")]}}
    provider = CommonsMediaProvider(client=_Client(_Response(busy), _Response(found)))

    assert len(provider.search("a", limit=1, media_types=("image",))) == 1
    assert len(waits) == 1


def test_commons_error_reply_raises():
    refused = {"error": {"code": "badvalue", "info": "Unrecognized value."}}
    provider = CommonsMediaProvider(client=_Client(_Response(refused)))

    with pytest.raises(RuntimeError, match="Unrecognized value"):
        provider.search("a", limit=1, media_types=("image",))


def test_commons_without_matches_is_empty():
    assert (
        CommonsMediaProvider(client=_Client(_Response({}), _Response({}))).search("zzz", limit=3)
        == []
    )
