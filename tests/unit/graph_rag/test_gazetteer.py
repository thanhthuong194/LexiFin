from __future__ import annotations

from typing import Any

from src.data_pipeline.transforms.graph_rag.gazetteer import (
    Gazetteer,
    GazetteerEntry,
    common_words,
    geo_entries,
    member_entries,
    member_names,
    short_key,
    ticker_entries,
)

NVIDIA = "cik:0001045810"
TARGET = "cik:0000027419"


def _hits(
    gazetteer: Gazetteer, text: str, cik: str | None = None
) -> list[tuple[str, str | None, str]]:
    return [(h.text, h.entity_id, h.kind) for h in gazetteer.find(text, cik)]


def _company(name: str, entity: str, **kwargs: object) -> GazetteerEntry:
    return GazetteerEntry(name, entity, "Company", **kwargs)  # type: ignore[arg-type]


def test_names_fold_case_legal_suffix_and_possessive() -> None:
    gazetteer = Gazetteer([_company("NVIDIA CORP", NVIDIA)])
    text = "We buy from Nvidia Corporation; NVIDIA's GPUs and nvidia-branded parts."
    # The match extends over a capitalised legal suffix; lowercase is prose.
    assert _hits(gazetteer, text) == [
        ("Nvidia Corporation", NVIDIA, "name"),
        ("NVIDIA", NVIDIA, "name"),
    ]
    assert short_key("The Coca-Cola Company") == "coca cola"


def test_whole_words_only_and_longest_match_wins() -> None:
    gazetteer = Gazetteer(
        [
            _company("Bank of America Corp", "cik:1"),
            GazetteerEntry("America", "geo:srt:AmericasMember", "Geography"),
        ]
    )
    assert _hits(gazetteer, "Loans from Bank of America and Americans.") == [
        ("Bank of America", "cik:1", "name")
    ]


def test_common_short_names_need_their_suffix() -> None:
    entries = [_company("Target Corp", TARGET), _company("Apple Inc.", "cik:2")]
    common = common_words(["Our target is a target market for pie."] * 2)
    gazetteer = Gazetteer(entries, common)
    text = "Our target customers shop at Target and Target Corporation, not Apple."
    assert _hits(gazetteer, text) == [
        ("Target Corporation", TARGET, "name"),
        ("Apple", "cik:2", "name"),
    ]


def test_sec_registrants_need_more_than_one_word() -> None:
    entries = [
        _company("Eastern Co", "cik:31107", one_word=False),
        _company("Goldman Sachs Group Inc", "cik:886982", one_word=False),
    ]
    text = "The Eastern District court; Goldman Sachs and The Eastern Co."
    assert _hits(Gazetteer(entries), text) == [
        ("Goldman Sachs", "cik:886982", "name"),
        ("Eastern Co", "cik:31107", "name"),
    ]


def test_short_names_match_as_written_and_only_when_scoped() -> None:
    entries = [
        _company("RTX Corp", "cik:101829"),
        GazetteerEntry("Mac", "1:Product:mac", "Product", scope="0000000001"),
    ]
    gazetteer = Gazetteer(entries)
    text = "RTX GPUs; a Mac, a MAC address and RTX Corp."
    assert _hits(gazetteer, text, "0000000001") == [
        ("Mac", "1:Product:mac", "name"),
        ("RTX Corp", "cik:101829", "name"),
    ]
    # Another filer's text does not see the member.
    assert _hits(gazetteer, "a Mac", "0000000002") == []


def test_tickers_need_parentheses_or_an_exchange() -> None:
    gazetteer = Gazetteer(
        ticker_entries(
            [
                {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"},
                {"cik_str": 1, "ticker": "FTC", "title": "Fake Ticker Co"},
                {"cik_str": 2, "ticker": "NCI", "title": "Nci Inc"},
                {"cik_str": 3, "ticker": "UK", "title": "Uk Wide Inc"},
                {"cik_str": 4, "ticker": "A", "title": "Agilent"},
                {"cik_str": 5, "ticker": "BRK-B", "title": "Berkshire"},
                {"cik_str": 6, "ticker": "NDAQ", "title": "Nasdaq, Inc."},
            ]
        )
    )
    text = (
        "NVDA rose. Nvidia (NVDA) and NASDAQ: NVDA; the Federal Trade Commission "
        "(FTC); noncontrolling interests (NCI); SVF Holdco (UK) Limited; "
        "clause (A); (BRK.B); (Nasdaq: NVDA)."
    )
    found = [(t, e) for t, e, kind in _hits(gazetteer, text) if kind == "ticker"]
    assert found == [
        ("NVDA", NVIDIA),
        ("NVDA", NVIDIA),
        ("BRK.B", "cik:0000000005"),
        ("NVDA", NVIDIA),
    ]
    # The exchange name before a ticker is not a company mention.
    assert not any(t == "Nasdaq" for t, _, _ in _hits(gazetteer, text))


def test_ambiguous_surface_has_no_id_and_registrants_beat_members() -> None:
    entries = [
        GazetteerEntry("Georgia", "geo:country:GE", "Geography"),
        GazetteerEntry("Georgia", "geo:stpr:GA", "Geography"),
        _company("Anthropic Inc", "cik:9"),
        GazetteerEntry("Anthropic", "1:Investee:anthropic", "Company", scope="1"),
    ]
    [georgia, anthropic] = Gazetteer(entries).find("Georgia and Anthropic", "1")
    assert georgia.entity_id is None
    assert georgia.candidates == ("geo:country:GE", "geo:stpr:GA")
    assert anthropic.entity_id == "cik:9"


def test_member_and_geo_entries() -> None:
    rows: list[dict[str, Any]] = [
        {
            "member_id": "0000000001:Customer:walmart",
            "cik": "0000000001",
            "label": "Customer",
            "display_name": "Walmart",
            "role": "entity",
            "local_names": ["WalmartIncMember"],
        },
        {
            "member_id": "0000000001:Customer:customera",
            "cik": "0000000001",
            "label": "Customer",
            "display_name": "Customer A",
            "role": "anonymous",
            "local_names": ["CustomerAMember"],
        },
        {
            "member_id": "geo:stpr:DC",
            "cik": None,
            "label": "Geography",
            "display_name": "District of Columbia",
            "role": "entity",
            "local_names": ["DC"],
        },
    ]
    entries = member_entries(rows)
    assert [(e.surface, e.node_type, e.scope) for e in entries] == [
        ("Walmart", "Company", "0000000001"),
        ("Walmart Inc", "Company", "0000000001"),
        ("District of Columbia", "Geography", None),
    ]
    assert member_names("GoogleCloudSegmentMember") == "Google Cloud"
    [geo] = geo_entries([{"vocabulary": "country", "code": "CA", "name": "Canada"}])
    assert geo.entity_id == "geo:country:CA"


def test_one_word_company_inside_a_longer_name_does_not_match() -> None:
    gazetteer = Gazetteer([_company("Southern Co", "cik:92122")])
    text = (
        "She studied at Southern Methodist University; Southern and Southern Company."
    )
    assert _hits(gazetteer, text) == [
        ("Southern", "cik:92122", "name"),
        ("Southern Company", "cik:92122", "name"),
    ]
