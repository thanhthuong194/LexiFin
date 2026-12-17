from __future__ import annotations

import sys
from collections.abc import Sequence
from datetime import date
from typing import Any

from src.data_pipeline.transforms.graph_rag.gazetteer import Gazetteer, GazetteerEntry
from src.data_pipeline.transforms.graph_rag.inputs import TextUnit, text_sha256
from src.data_pipeline.transforms.graph_rag.mentions import (
    GlinerNer,
    NerConfig,
    NerSpan,
    find_mentions,
)

FILER = "0000000001"


def unit(text: str, company: str = "Acme Corp", topic: str = "business") -> TextUnit:
    return TextUnit(
        cik=FILER,
        text_sha256=text_sha256(text),
        text=text,
        company_name=company,
        form="10-K",
        filing_date=date(2025, 1, 31),
        fiscal_year=2024,
        fiscal_period="FY",
        section_topic=topic,
        section_title="Item 1. Business",
    )


class FakeNer:
    """Returns spans for given substrings (first occurrence)."""

    def __init__(self, found: dict[str, tuple[str, float]]) -> None:
        self.found = found
        self.config = NerConfig(("fake",))

    def predict(self, texts: Sequence[str]) -> list[list[NerSpan]]:
        spans = []
        for text in texts:
            row = []
            for surface, (node_type, score) in self.found.items():
                start = text.find(surface)
                if start >= 0:
                    row.append(NerSpan(start, start + len(surface), node_type, score))
            spans.append(row)
        return spans


GAZETTEER = Gazetteer(
    [
        GazetteerEntry("Walmart Inc.", "cik:0000104169", "Company"),
        GazetteerEntry("Taiwan", "geo:country:TW", "Geography"),
        GazetteerEntry("ACME CORP", f"cik:{FILER}", "Company"),
    ]
)


def _rows(text: str, ner: FakeNer | None = None) -> list[tuple[Any, ...]]:
    mentions = find_mentions(unit(text), GAZETTEER, ner)
    return [(m.text, m.source, m.node_type, m.entity_id, m.sentence) for m in mentions]


def test_gazetteer_filer_and_pronouns() -> None:
    text = "Sales to Walmart grew. Our plants in Taiwan serve us and the Company."
    filer = f"cik:{FILER}"
    assert _rows(text) == [
        ("Walmart", "gazetteer", "Company", "cik:0000104169", 0),
        ("Our", "filer", "Company", filer, 1),
        ("Taiwan", "gazetteer", "Geography", "geo:country:TW", 1),
        ("us", "filer", "Company", filer, 1),
        ("the Company", "filer", "Company", filer, 1),
    ]


def test_own_name_is_the_filer_and_us_in_capitals_is_not() -> None:
    text = "Acme Corporation sells in the US."
    assert _rows(text) == [("Acme Corporation", "filer", "Company", f"cik:{FILER}", 0)]


def test_header_name_finds_the_filer_outside_the_gazetteer() -> None:
    mentions = find_mentions(
        unit("Zeta Labs, Inc. was founded in 1990.", company="ZETA LABS INC"),
        Gazetteer([]),
    )
    assert [(m.text, m.source) for m in mentions] == [("Zeta Labs, Inc", "filer")]


def test_gazetteer_wins_over_ner() -> None:
    ner = FakeNer(
        {
            "Walmart Inc": ("Company", 0.9),  # overlaps the gazetteer hit
            "John Smith": ("Person", 0.8),
            "Smith": ("Company", 0.6),  # overlaps a better NER span
            "We": ("Company", 0.7),  # overlaps a filer pronoun
        }
    )
    rows = _rows("We hired John Smith from Walmart Inc. in 2024.", ner)
    assert [(r[0], r[1]) for r in rows] == [
        ("We", "filer"),
        ("John Smith", "ner"),
        ("Walmart Inc", "gazetteer"),
    ]
    [person] = [m for m in find_mentions(unit("We hired John Smith."), GAZETTEER, ner)
                if m.source == "ner"]  # fmt: skip
    assert person.score == 0.8
    assert person.entity_id is None


def test_gliner_is_not_imported_until_used() -> None:
    GlinerNer(["Company", "RiskCategory"], threshold=0.4)
    assert "gliner" not in sys.modules


def test_lowercase_ner_spans_are_common_nouns() -> None:
    ner = FakeNer({"tablets": ("Product", 0.99), "iPad Pro": ("Product", 0.9)})
    rows = _rows("They sell tablets such as the iPad Pro.", ner)
    assert [r[0] for r in rows] == ["iPad Pro"]
