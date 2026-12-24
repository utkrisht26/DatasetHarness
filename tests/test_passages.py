"""Pages cut into the passages worth grounding on."""

from __future__ import annotations

import pytest

from adh.channels.web.passages import PASSAGE_CHARS, relevant_passages, split_passages


def _section(title: str, about: str, paragraphs: int = 8) -> str:
    text = f"This paragraph explains {about} in some detail and gives a reason for it. " * 4
    return f"## {title}\n\n" + "\n\n".join([text.strip()] * paragraphs)


PAGE = "\n\n".join(
    [
        "# Rust macros",
        "An overview of the chapter.",
        _section("History", "how the language began"),
        _section("Hygiene", "macro hygiene and syntax contexts"),
        _section("Sponsors", "who pays for the servers"),
        _section("Expansion", "macro expansion order"),
    ]
)


def test_a_short_page_is_one_passage():
    assert relevant_passages("# Short\n\nBody.", ["anything"]) == ["# Short\n\nBody."]


def test_only_passages_about_the_topic_are_kept_in_page_order():
    passages = relevant_passages(PAGE, ("macro hygiene", "expansion"))

    assert passages and all("macro" in p.split("\n\n", 2)[-1] for p in passages)
    text = "\n".join(passages)
    assert "sponsors" not in text.lower() and "how the language began" not in text
    assert text.index("Hygiene") < text.index("Expansion")


def test_every_passage_fits_and_says_where_it_belongs():
    passages = [p.text for p in split_passages(PAGE)]

    assert all(len(p) <= PASSAGE_CHARS + 200 for p in passages)
    assert all(p.startswith("# Rust macros") for p in passages)
    assert any(p.startswith("# Rust macros\n\n## Hygiene") for p in passages)
    # Nothing is lost: every paragraph of the page is in some passage.
    assert sum(p.count("macro hygiene and syntax") for p in passages) == 32


def test_code_is_not_cut_at_blank_lines_or_comments():
    code = "```rust\n# not a heading\nfn a() {}\n\nfn b() {}\n```"
    page = "\n\n".join(["# T", "word " * 600, code, "word " * 600])
    assert sum(code in p.body for p in split_passages(page)) == 1


def test_a_page_in_other_words_gives_its_opening():
    passages = relevant_passages(PAGE, ("zebra",))
    assert len(passages) == 1 and "An overview of the chapter." in passages[0]


def test_one_page_gives_a_limited_number_of_passages():
    assert len(relevant_passages(PAGE * 5, ("macro",), most=4)) == 4


def test_a_wall_of_text_is_still_cut():
    assert all(len(p.text) <= PASSAGE_CHARS + 10 for p in split_passages("x" * 20_000))


def test_lists_of_links_are_not_passages():
    """A live run grounded a record on Wikipedia's "External links", so its facts were made up."""
    links = "\n".join(f"  * Macro hygiene in language {n}" for n in range(60))
    page = PAGE + f"\n\n## See also\n\n{links}"

    passages = relevant_passages(page, ("macro hygiene",))

    assert passages and not any("See also" in p for p in passages)
    assert relevant_passages(f"## See also\n\n{links * 4}", ("macro hygiene",)) == []


def test_lists_of_books_are_not_passages():
    book = (
        "  * Hodge, A. T. (2002). Roman Aqueducts & Water Supply. London: Duckworth. pp. 47, 93-4."
    )
    page = PAGE + "\n\n## Bibliography\n\n" + "\n".join([book] * 40)

    passages = relevant_passages(page, ("Roman aqueducts", "macro"))

    assert passages and not any("Hodge" in p for p in passages)


@pytest.mark.parametrize(
    "sentence",
    [
        "Римские акведуки снабжали город водой, и вода текла по каналу под небольшим уклоном. ",
        "ローマの水道は都市に水を供給し、水は緩やかな勾配の水路を流れていました。",
        "Die Wasserleitungen der Römer brachten das Wasser mit einem leichten Gefälle in die Stadt. ",
    ],
)
def test_pages_in_other_languages_have_passages_too(sentence):
    assert relevant_passages("\n\n".join([sentence * 6] * 30), ("water",))


def test_a_passage_of_code_counts_as_something_to_read():
    code = "```rust\n" + "macro_rules! m {\n    () => {};\n}\n" * 120 + "```"

    assert relevant_passages(f"# Macros\n\n{code}", ("macro_rules",))
