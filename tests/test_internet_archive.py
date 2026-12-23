"""Flickr clips from the Internet Archive, the keyless video source that is not Commons.

Item shapes and oddities were taken from live answers of 2026-12-23; no test touches the network.
"""

from __future__ import annotations

import pytest

from adh.channels.media import CompositeMediaProvider
from adh.channels.media.commons import CommonsMediaProvider
from adh.channels.media.composite import provider_for
from adh.channels.media.internet_archive import InternetArchiveProvider
from adh.contract import JobSpec
from adh.net import PoliteFetcher, SourceExhaustedError
from adh.search import JsonCache
from tests.test_media_sources import _Response, patience, waits  # noqa: F401

BY = "https://creativecommons.org/licenses/by/2.0/"
BY_SA = "https://creativecommons.org/licenses/by-sa/2.0/"


def _clip(number, title="Waves", tags=(), licence=BY, creator="Ann"):
    return {
        "identifier": f"Flickr-{number}",
        "title": title,
        "subject": ["Flickr", "video", *tags],
        "creator": creator,
        "licenseurl": licence,
    }


def _file(name="IMG 1.mov", length="12.5", width="1920", height="1080", size="20000000"):
    return {"name": name, "length": length, "width": width, "height": height, "size": size}


# What the Archive makes of every original, next to files that are no video at all.
_COPIES = [
    _file("IMG 1.mp4", width="640", height="360", size="900000"),
    _file("IMG 1.ogv", width="533", height="300", size="700000"),
    {"name": "IMG 1.info.json", "format": "JSON", "size": "7421"},
]


class _Archive:
    """Answers searches with ``clips`` and items with their files (one good file by default)."""

    def __init__(self, *clips, files=None, search=None):
        self.clips, self.files, self.search = list(clips), files or {}, search
        self.queries: list[str] = []
        self.items: list[str] = []

    def get(self, url, params=None, headers=None):
        if "advancedsearch" in url:
            self.queries.append(params["q"])
            return self.search or _Response({"response": {"docs": self.clips}})
        name = url.rsplit("/", 1)[-1]
        self.items.append(name)
        answer = self.files.get(name, [_file(), *_COPIES])
        return answer if isinstance(answer, _Response) else _Response({"files": answer})


@pytest.fixture
def provider(tmp_path):
    def build(archive, **over):
        pace = PoliteFetcher(min_interval_s=0)
        return InternetArchiveProvider(
            client=archive, cache=JsonCache(tmp_path / "items"), pace=pace, **over
        )

    return build


def _spec(minimal_spec_dict, licences, **limits):
    return JobSpec(
        **{
            **minimal_spec_dict,
            "modality": "video",
            "allowed_licenses": licences,
            "output_license": "CC-BY-SA-4.0",
            "discovery": {"channels": ["media"], "constraints": limits},
        }
    )


def test_a_clip_has_everything_known_before_the_download(provider):
    archive = _Archive(_clip(7, "Sea & sand", ("ocean", "beach"), BY_SA))

    [hit] = provider(archive).search("ocean", limit=5, media_types=("video",))

    assert (hit.duration_s, hit.width, hit.height) == (12.5, 1920, 1080)
    assert (hit.media_type, hit.license, hit.tags) == ("video", "CC-BY-SA-2.0", ("ocean", "beach"))
    assert hit.page_url == "https://archive.org/details/Flickr-7"
    assert hit.download_url == "https://archive.org/download/Flickr-7/IMG%201.mov"
    assert hit.attribution == (
        '"Sea & sand" by Ann, CC-BY-SA-2.0, from Flickr via the Internet Archive'
    )


@pytest.mark.parametrize(
    "files",
    [
        [_file("a.avi"), *_COPIES],  # listed as "Cinepack"; the probe reads neither AVI
        [_file("a.wmv", width="0", height="0")],  # nor WMV, whose size is not even known
        [_file("a.mp4", width="176", height="144")],  # from the phones of 2008
        [_file("a.mov", width="3840", height="2160")],
        [_file("a.mov", size="180000000"), *_COPIES],
        [{"name": "a.mov", "size": "9000"}],  # no length: it cannot be known to fit the job
    ],
)
def test_items_without_a_usable_file_are_left_out(provider, files):
    archive = _Archive(_clip(1), _clip(2), files={"Flickr-1": files})

    assert [h.media_id for h in provider(archive).search("waves", limit=5)] == ["archive:Flickr-2"]


def test_a_withdrawn_item_is_passed_over(provider):
    """Its answer is an empty object with status 200; a broken one must not end the search."""
    files = {"Flickr-1": _Response({}), "Flickr-2": _Response(status=500)}
    archive = _Archive(_clip(1), _clip(2), _clip(3), files=files)

    assert [h.media_id for h in provider(archive).search("waves", limit=5)] == ["archive:Flickr-3"]


def test_an_uploader_known_by_address_only_is_still_credited(provider):
    page = "https://www.flickr.com/photos/osseous/"
    archive = _Archive(_clip(1, creator=page), _clip(2, creator=None))

    first, second = provider(archive).search("waves", limit=5)

    assert '"Waves" by osseous, ' in first.attribution
    assert '"Waves" by unknown author, ' in second.attribution


def test_the_order_does_not_depend_on_the_answer(provider):
    """The same search asked twice came back in another order, so a rerun took other clips."""
    clips = [
        _clip(1, "Brooklyn Bridge"),  # speaks of the subject in its description only
        _clip(2, "Pacific", ("oceanwaves",), creator="Bo"),  # Flickr's way to write a tag
        _clip(3, "Waves of the ocean", creator="Bo"),
        _clip(4, "Ocean, a wave", ("ocean",), creator="Cy"),
        _clip(5, "Ocean"),
    ]
    found = [
        [h.media_id[-1] for h in provider(_Archive(*order)).search("ocean waves", limit=9)]
        for order in (clips, clips[::-1])
    ]

    # Bo's second clip comes after everybody's first of the same worth
    assert found == [["4", "3", "2", "5", "1"]] * 2


def test_a_clip_with_the_tags_of_a_whole_journey_comes_last(provider):
    """ "river rapids" brought a tree first: its owner put 66 tags on every clip of a trip."""
    trip = ("river", "rapids", "jungle", "boat", "trek", "food")
    archive = _Archive(_clip(1, "Taman Negara", trip), _clip(2, "Klamath", trip[:2], creator="Bo"))

    hits = provider(archive).search("river rapids", limit=5)

    assert [h.title for h in hits] == ["Klamath", "Taman Negara"]


def test_words_are_searched_in_singular_and_plural(provider):
    """ "waterfalls" finds 16 clips and "waterfall" 74."""
    archive = _Archive()

    assert provider(archive).search('Waterfalls: in "the" jungle/', limit=5) == []
    [query] = archive.queries
    assert query.startswith(
        "(((waterfalls OR waterfall) AND (jungle OR jungles)) OR waterfallsjungle) AND "
    )
    assert "collection:flickrvideo" in query


def test_a_clip_is_looked_up_once(provider):
    unusable = {"Flickr-2": [_file("a.wmv", width="0", height="0")]}
    archive = _Archive(_clip(1), _clip(2), files=unusable)
    provider(archive).search("waves", limit=5)

    # another provider on the same machine, as in acquisition after discovery
    assert len(provider(archive).search("waves", limit=5)) == 1
    assert sorted(archive.items) == ["Flickr-1", "Flickr-2"]


def test_looking_up_ends_when_there_are_enough(provider):
    archive = _Archive(*[_clip(n) for n in range(100, 160)])

    assert len(provider(archive).search("waves", limit=4)) == 4
    assert len(archive.items) <= 6


def test_a_job_gets_only_what_it_accepts(provider, minimal_spec_dict):
    """Two of three clips are NC or ND and many are too long; they would use up a search."""
    archive = _Archive(_clip(1), _clip(2), files={"Flickr-1": [_file(length="67.07")]})
    spec = _spec(minimal_spec_dict, ["CC-BY-2.0", "CC-BY-SA-4.0"], media_max_duration_s=30)

    hits = provider(archive).for_job(spec).search("waves", limit=1)

    assert [h.media_id for h in hits] == ["archive:Flickr-2"]
    assert f'licenseurl:("{BY}")' in archive.queries[0]


def test_only_video_is_offered(provider):
    archive = _Archive(_clip(1))

    assert provider(archive).search("waves", limit=5, media_types=("image", "gif")) == []
    assert archive.queries == []


# ------------------------------------------------------------- when somebody is busy
def test_a_search_backend_that_is_down_is_not_an_empty_result(provider, waits):  # noqa: F811
    down = _Response({"error": "[BACKEND_ERROR] Invalid or no response from Elasticsearch"})

    with pytest.raises(SourceExhaustedError) as caught:
        provider(_Archive(search=down)).search("waves", limit=5)
    assert caught.value.retry_after
    assert 0 < sum(waits) <= 60


def test_an_error_reply_raises(provider):
    refused = _Response({"error": "query is too long"})

    with pytest.raises(RuntimeError, match="too long"):
        provider(_Archive(search=refused)).search("waves", limit=5)


def test_clips_found_before_a_rate_limit_are_kept(provider, waits):  # noqa: F811
    limited = _Response(status=429, headers={"retry-after": "600"})
    clips = [_clip(n) for n in range(1, 7)]
    archive = _Archive(*clips, files={"Flickr-5": limited})

    assert len(provider(archive).search("waves", limit=6)) == 3

    with pytest.raises(SourceExhaustedError, match="600"):
        provider(_Archive(_clip(9), files={"Flickr-9": limited})).search("waves", limit=6)


class _Refusing:
    """Commons, as it answers a shared cloud address."""

    asked = 0

    def get(self, url, params=None, headers=None):
        self.asked += 1
        return _Response(status=429, headers={"retry-after": "120"})


def test_a_busy_commons_does_not_hold_up_a_video_job(
    provider,
    patience,  # noqa: F811
    minimal_spec_dict,
):
    refusing = _Refusing()
    both = CompositeMediaProvider(
        [provider(_Archive(_clip(1))), CommonsMediaProvider(client=refusing)]
    )
    spec = _spec(minimal_spec_dict, ["CC-BY-2.0", "CC-BY-SA-4.0"])

    for _ in range(3):  # each source of a run narrows the providers to the job again
        assert len(provider_for(both, spec).search("waves", limit=5)) == 1
    assert (refusing.asked, patience) == (1, [])


def test_a_busy_archive_is_asked_once_in_a_run(provider, minimal_spec_dict):
    """Narrowed to the job it is a new object each time, but the same busy source."""
    archive = _Archive(search=_Response(status=429, headers={"retry-after": "600"}))
    composite = CompositeMediaProvider([provider(archive)])

    for _ in range(2):
        with pytest.raises(SourceExhaustedError, match="600"):
            provider_for(composite, _spec(minimal_spec_dict, ["CC-BY-2.0"])).search("sea", limit=5)
    assert len(archive.queries) == 1


def test_commons_is_waited_for_by_a_job_that_has_nobody_else(
    provider,
    patience,  # noqa: F811
    minimal_spec_dict,
):
    """The Flickr clips are all version 2.0; a source without a usable clip is no alternative."""
    archive = _Archive(_clip(1))
    both = CompositeMediaProvider([provider(archive), CommonsMediaProvider(client=_Refusing())])

    with pytest.raises(SourceExhaustedError):
        provider_for(both, _spec(minimal_spec_dict, ["CC-BY-SA-4.0"])).search("waves", limit=5)
    assert patience == [120.0, 120.0]
    assert archive.queries == []
