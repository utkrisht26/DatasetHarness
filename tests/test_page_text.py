"""What a page's text may lose on its way to the model: menus, never words of a sentence."""

from __future__ import annotations

import pytest

pytest.importorskip("crawl4ai")

LONG = "/wiki/" + "A_very_long_address_of_an_article_" * 4
SENTENCE = (
    "Roman engineers used various surveying tools to plot the course of aqueducts across the "
    "landscape, so that the water would flow at a consistent rate for the entire distance."
)


def _text(body: str) -> str:
    from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

    from adh.channels.web.internal.pruning import SentencePruningFilter

    generator = DefaultMarkdownGenerator(
        content_filter=SentencePruningFilter(threshold=0.48),
        options={"ignore_links": True, "ignore_images": True},
    )
    html = f"<html><body><main>{body}</main></body></html>"
    return generator.generate_markdown(html, base_url="https://x.example/").fit_markdown


@pytest.mark.parametrize(
    "marked_up",
    [
        # Wikipedia's foreign terms, a documented function, a variable in a formula
        f'<span title="Latin-language text"><i lang="la"><a href="{LONG}" title="{LONG}">groma</a></i></span>',
        f'<code class="xref"><a class="reference internal" href="{LONG}">groma</a></code>',
        f'<b><a href="{LONG}"><span class="{LONG}">groma</span></a></b>',
    ],
)
def test_a_linked_term_stays_in_its_sentence(marked_up):
    """A record called the *chorobates* "a level called a plumbline": the name had been cut."""
    text = _text(f"<p>{SENTENCE} They plotted angles with a {marked_up}, a simple tool.</p>")

    assert "groma" in text and "with a ," not in text


def test_a_list_of_linked_terms_stays_whole():
    names = ["Aqua Appia", "Anio Vetus", "Aqua Marcia"]
    links = ", ".join(f'<span><i lang="la"><a href="{LONG}">{n}</a></i></span>' for n in names)

    text = _text(f"<p>{SENTENCE} He gives the sizes of the aqueducts of his time: {links}.</p>")

    assert all(name in text for name in names)


def test_footnote_marks_and_menus_are_still_dropped():
    mark = '<sup class="reference"><a href="#cite_note-7"><span>[</span>7<span>]</span></a></sup>'
    menu = "".join(f'<li><a href="{LONG}{n}">Menu {n}</a></li>' for n in range(9))

    text = _text(f"<div><ul>{menu}</ul></div><p>{SENTENCE}{mark} <b>It worked{mark}</b> well.</p>")

    assert "consistent rate" in text and "It worked" in text
    assert "7" not in text and "Menu" not in text


def test_the_crawler_uses_this_filter():
    from adh.channels.web.internal.contracts import CrawlRequest
    from adh.channels.web.internal.pruning import SentencePruningFilter
    from adh.channels.web.internal.service import _default_run_config

    config = _default_run_config(CrawlRequest(url="https://x.example/"))

    assert isinstance(config.markdown_generator.content_filter, SentencePruningFilter)
