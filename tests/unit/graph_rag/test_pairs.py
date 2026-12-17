from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import date

from src.data_pipeline.contracts.graph_rag.layer2 import Pair
from src.data_pipeline.transforms.graph_rag.gazetteer import Gazetteer, GazetteerEntry
from src.data_pipeline.transforms.graph_rag.inputs import TextUnit, text_sha256
from src.data_pipeline.transforms.graph_rag.mentions import (
    NerConfig,
    NerSpan,
    find_mentions,
)
from src.data_pipeline.transforms.graph_rag.pairs import (
    candidate_pairs,
    signature_claims,
)
from src.data_pipeline.transforms.graph_rag.schema import load_schema

FILER = "0000000001"
BASE = TextUnit(
    FILER,
    "",
    "",
    "Acme Corp",
    "10-K",
    date(2025, 1, 31),
    2024,
    "FY",
    "business",
    "Item 1",
)


def unit(text: str, topic: str = "business") -> TextUnit:
    return replace(BASE, text=text, text_sha256=text_sha256(text), section_topic=topic)


class FakeNer:
    def __init__(self, people: Sequence[str]) -> None:
        self.people = people
        self.config = NerConfig(("fake",))

    def predict(self, texts: Sequence[str]) -> list[list[NerSpan]]:
        return [
            [
                NerSpan(t.find(p), t.find(p) + len(p), "Person", 0.9)
                for p in self.people
                if p in t
            ]
            for t in texts
        ]


SCHEMA = load_schema()
GAZETTEER = Gazetteer(
    [
        GazetteerEntry("Walmart Inc.", "cik:0000104169", "Company"),
        GazetteerEntry("Costco Wholesale Corp", "cik:0000909832", "Company"),
        GazetteerEntry("Taiwan", "geo:country:TW", "Geography"),
        GazetteerEntry("Japan", "geo:country:JP", "Geography"),
    ]
)


def _pairs(
    text: str, ner: FakeNer | None = None, topic: str = "business"
) -> list[Pair]:
    item = unit(text, topic=topic)
    return candidate_pairs(item, find_mentions(item, GAZETTEER, ner), SCHEMA)


def _names(pairs: list[Pair]) -> list[tuple[str, str]]:
    return [(p.subject.text, p.object.text if p.object else "") for p in pairs]


def test_filer_and_mention_pairs_within_the_window() -> None:
    text = (
        "We sell to Walmart and Costco Wholesale. "
        "Both are large. "
        "Our plants are in Taiwan and Japan. "
        "Nothing else."
    )
    pairs = _pairs(text)
    # Taiwan/Japan pair with no other mention (Geography-Geography has no
    # relation); Walmart/Costco pair; nothing pairs across 2 sentences.
    assert _names(pairs) == [
        ("We", "Walmart"),
        ("We", "Costco Wholesale"),
        ("Walmart", "Costco Wholesale"),
        ("Our", "Taiwan"),
        ("Our", "Japan"),
    ]
    walmart_costco = pairs[2].allowed
    assert {"CUSTOMER_OF", "SUPPLIER_OF", "COMPETES_WITH"} <= set(walmart_costco)
    assert pairs[3].allowed == ("OPERATES_IN",)
    # The window shows one sentence each side, cut at sentence ends.
    start, end = pairs[3].window
    assert (
        text[start:end]
        == "Both are large. Our plants are in Taiwan and Japan. Nothing else."
    )


def test_one_pair_per_entity_pair_at_the_closest_occurrence() -> None:
    text = (
        "Walmart is a customer. "
        "Revenue grew. "
        "We sell to Walmart, and Walmart Inc. buys more from us."
    )
    pairs = _pairs(text)
    assert len(pairs) == 1
    [pair] = pairs
    assert (pair.subject.text, pair.object and pair.object.text) == ("We", "Walmart")
    assert pair.subject.sentence == pair.object.sentence == 2  # type: ignore[union-attr]


def test_implicit_filer_when_none_is_named_nearby() -> None:
    [pair] = _pairs("Sales to Walmart were 20% of revenue.")
    assert pair.subject.text == ""
    assert (pair.subject.start, pair.subject.end) == (0, 0)
    assert pair.subject.entity_id == f"cik:{FILER}"
    assert pair.pair_id.endswith(f">{pair.object.mention_id}")  # type: ignore[union-attr]


def test_orientation_follows_the_schema_and_symmetric_pairs_come_once() -> None:
    ner = FakeNer(["Jane Doe", "John Doe"])
    pairs = _pairs("Jane Doe, sister of John Doe, joined us.", ner)
    by_names = {_names([p])[0]: p.allowed for p in pairs}
    # Person -> Company relations put the person first, even after "us".
    assert "OFFICER_OF" in by_names[("Jane Doe", "us")]
    assert by_names[("Jane Doe", "John Doe")] == ("FAMILY_OF",)
    assert ("John Doe", "Jane Doe") not in by_names


def test_risk_factor_units_get_one_text_item() -> None:
    pairs = _pairs("Our suppliers in Taiwan may fail.", topic="risk_factors")
    item = pairs[-1]
    assert item.item == "text"
    assert item.object is None
    assert item.allowed == ("EXPOSED_TO",)
    assert item.pair_id.endswith(":text")
    assert not [p for p in _pairs("Plain text.") if p.item == "text"]


SIGNATURES = """Signature
Title
/s/ SATYA NADELLA
Chairman and Chief Executive Officer (Principal Executive Officer)
Satya Nadella
/s/ REID HOFFMAN
Director
Reid Hoffman
/s/ Brian T. Olsavsky
Brian T. Olsavsky
Senior Vice President and Chief Financial Officer
/s/ Chris Kondo
Senior Director of Corporate Accounting (Principal Accounting Officer)
Chris Kondo
*By: /s/ Jane Roe, Attorney-in-fact
/s/ Ernst & Young LLP
"""


def test_signature_claims_officers_and_directors() -> None:
    claims = signature_claims(unit(SIGNATURES, topic="signatures"))
    rows = [
        (pair.subject.text, draft.relation, draft.qualifiers.get("title"))
        for pair, draft in claims
    ]
    assert rows == [
        ("SATYA NADELLA", "DIRECTOR_OF", None),
        ("Satya Nadella", "OFFICER_OF", "Chairman and Chief Executive Officer"),
        ("REID HOFFMAN", "DIRECTOR_OF", None),
        (
            "Brian T. Olsavsky",
            "OFFICER_OF",
            "Senior Vice President and Chief Financial Officer",
        ),
        ("Chris Kondo", "OFFICER_OF", "Senior Director of Corporate Accounting"),
    ]
    pair, draft = claims[0]
    assert draft.verdict == "relation"
    assert not draft.llm_called
    assert draft.pair_id == pair.pair_id
    assert draft.quote is not None and draft.quote in SIGNATURES
    assert draft.quote.startswith("/s/ SATYA NADELLA")
    assert draft.quote.endswith("Satya Nadella")
    assert pair.object is not None and pair.object.entity_id == f"cik:{FILER}"
    assert len({p.pair_id for p, _ in claims}) == len(claims)


def test_listed_mentions_pair_only_with_the_filer() -> None:
    names = ["Walmart", "Costco Wholesale", "Kroger", "Target"]
    gazetteer = Gazetteer(
        [GazetteerEntry(n, f"cik:{i}", "Company") for i, n in enumerate(names)]
    )
    item = unit("Our competitors include Walmart, Costco Wholesale, Kroger and Target.")
    pairs = candidate_pairs(item, find_mentions(item, gazetteer), SCHEMA)
    assert [p.subject.text for p in pairs] == ["Our"] * 4


def test_segment_pairs_need_an_acquisition_keyword() -> None:
    gazetteer = Gazetteer(
        [GazetteerEntry("Cloud", "1:Segment:cloud", "Segment", scope=FILER)]
    )

    def pairs(text: str) -> list[Pair]:
        item = unit(text)
        return candidate_pairs(item, find_mentions(item, gazetteer), SCHEMA)

    assert pairs("Our Cloud segment grew.") == []
    assert len(pairs("We completed the sale of our Cloud business.")) == 1


def test_window_holds_a_name_the_sentence_splitter_cut() -> None:
    text = "Our ads run widely. They feature J.K. Simmons today. Nothing else."
    pairs = _pairs(text, FakeNer(["J.K. Simmons"]))
    for pair in pairs:
        start, end = pair.window
        for mention in (pair.subject, pair.object):
            if mention is not None and mention.text:
                assert start <= mention.start < mention.end <= end
                assert text[mention.start : mention.end] in text[start:end]
    assert any(p.object and p.object.text == "J.K. Simmons" for p in pairs) or any(
        p.subject.text == "J.K. Simmons" for p in pairs
    )
