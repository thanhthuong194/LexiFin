from __future__ import annotations

import tomllib
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from src.rag_engine.layer1_terms import ALIASES_PATH, load_aliases
from src.rag_engine.retrieval.graph_facts import (
    EVENTS_HEADER,
    KINDS,
    LAYER1_CORPUS,
    MAX_PARTIAL,
    MAX_ROWS,
    MEMBER_HEADER,
    MIN_COHORT_SHARE,
    MIN_SHARE,
    NAMES_TAIL,
    PROFILE_HEADER,
    Q4_NOTE,
    SECTOR_FROM_SIC,
    SECTORS,
    CohortFilter,
    FactAsk,
    Layer1Graph,
    Layer1Request,
    MemberMatch,
    name_keys,
    sector_name,
)
from src.rag_engine.retrieval.metrics import MetricTable
from src.rag_engine.universe import CompanyProfile, display_name
from tests.layer1_support import write_layer1_gold

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
d = date
APPLE, NV, BANK, SUB, CHIP = (f"000000000{i}" for i in range(1, 6))
EY, PWC = "auditor:pcaob:42", "auditor:pcaob:238"
CN, US = "geo:country:CN", "geo:country:US"
NV_CHINA, GREATER_CHINA = (
    f"{NV}:Geography:chinaincludinghongkong",
    f"{APPLE}:Segment:greaterchina",
)
IPHONE, MAC = f"{APPLE}:Product:iphone", f"{APPLE}:Product:mac"


def company(
    cik: str, name: str, sic: str, end_month: int = 12, *, universe: bool = True
) -> dict[str, Any]:
    return {
        "cik": cik,
        "company_name": name,
        "sic": sic,
        "sic_description": f"SIC {sic}",
        "state_of_incorporation": "DE",
        "is_universe": universe,
        "fiscal_year_end_month": end_month,
        "fiscal_year_offset": 0,
    }


def member(
    member_id: str,
    label: str,
    name: str,
    *local: str,
    role: str = "entity",
) -> dict[str, Any]:
    shared = member_id.startswith(("geo:", "auditor:", "exchange:"))
    vocabulary = (
        "dei"
        if member_id.startswith(("auditor:", "exchange:"))
        else member_id.split(":")[1]
        if shared
        else "extension"
    )
    return {
        "member_id": member_id,
        "cik": None if shared else member_id.split(":", 1)[0],
        "label": label,
        "axis": "Axis",
        "vocabulary": vocabulary,
        "display_name": name,
        "role": role,
        "local_names": list(local),
    }


def edge(
    cik: str, member_id: str, kind: str, first: date, last: date, *, filings: int = 3
) -> dict[str, Any]:
    return {
        "cik": cik,
        "member_id": member_id,
        "edge": kind,
        "first_period_end": first,
        "last_period_end": last,
        "filings": filings,
    }


def value(
    cik: str,
    member_id: str | None,
    fy: int,
    end: date,
    amount: float,
    *,
    fp: str = "FY",
    metric: str = "revenue",
    filing: str = "sec:0000000001-25-000001",
) -> dict[str, Any]:
    start = (
        d(end.year - 1, end.month, 1)
        if fp == "FY"
        else d(end.year, max(1, end.month - 2), 1)
    )
    return {
        "cik": cik,
        "member_id": member_id,
        "metric": metric,
        "fiscal_year": fy,
        "fiscal_period": fp,
        "period_start": start,
        "period_end": end,
        "value": amount,
        "unit": "USD",
        "concept": "Revenues",
        "value_first_reported": amount,
        "filings": 1,
        "source_fact_id": "f",
        "source_filing_id": filing,
    }


def event(cik: str, n: int, day: date, item: str) -> dict[str, Any]:
    return {
        "filing_id": f"sec:{cik}-25-{n:06d}",
        "cik": cik,
        "filing_date": day,
        "item": item,
    }


def world() -> dict[str, list[dict[str, Any]]]:
    return {
        "companies": [
            company(APPLE, "Apple Inc.", "3571", 9),
            company(NV, "NVIDIA CORP", "3674", 1),
            company(BANK, "FIRST BANK CORP", "6021"),
            company(SUB, "APPLE SUB LLC", "3571", universe=False),
            company(CHIP, "CHIP MAKER INC", "3674"),
        ],
        "members": [
            member(CN, "Geography", "China", "CN"),
            member(US, "Geography", "United States", "US"),
            member("geo:country:CA", "Geography", "Canada", "CA"),
            member("geo:stpr:CA", "Geography", "California", "CA"),
            member(
                "geo:us-gaap:NonUsMember",
                "Geography",
                "Non-US",
                "NonUsMember",
                role="aggregate",
            ),
            member(
                NV_CHINA,
                "Geography",
                "China Including Hong Kong",
                "ChinaIncludingHongKongMember",
            ),
            member(
                GREATER_CHINA,
                "Segment",
                "Greater China Segment",
                "GreaterChinaSegmentMember",
            ),
            member(
                f"{CHIP}:Geography:americasexcludingus",
                "Geography",
                "Americas Excluding United States",
            ),
            member(
                f"{CHIP}:Geography:otherasiapacific", "Geography", "Other Asia Pacific"
            ),
            member(EY, "Auditor", "Ernst & Young LLP", "ERNST & YOUNG LLP"),
            member(PWC, "Auditor", "PricewaterhouseCoopers LLP"),
            member("exchange:NYSEArca", "Exchange", "NYSE Arca", "NYSE Arca"),
            member(
                "exchange:NASDAQ",
                "Exchange",
                "Nasdaq",
                "The Nasdaq Global Select Market",
            ),
            member(IPHONE, "Product", "iPhone", "IPhoneMember"),
            member(MAC, "Product", "Mac", "MacMember"),
            member(
                f"{APPLE}:Product:services",
                "Product",
                "Services",
                "ServicesMember",
                role="class",
            ),
            member(f"{APPLE}:Customer:a", "Customer", "Customer A", role="anonymous"),
        ],
        "company_members": [
            edge(APPLE, CN, "OPERATES_IN", d(2019, 9, 28), d(2025, 9, 27), filings=5),
            edge(APPLE, US, "OPERATES_IN", d(2019, 9, 28), d(2025, 9, 27), filings=5),
            edge(
                APPLE,
                GREATER_CHINA,
                "HAS_SEGMENT",
                d(2019, 9, 28),
                d(2025, 9, 27),
                filings=5,
            ),
            edge(APPLE, IPHONE, "SELLS", d(2019, 9, 28), d(2025, 9, 27), filings=9),
            edge(APPLE, MAC, "SELLS", d(2019, 9, 28), d(2023, 9, 30), filings=4),
            edge(
                APPLE,
                f"{APPLE}:Product:services",
                "SELLS",
                d(2019, 9, 28),
                d(2025, 9, 27),
                filings=9,
            ),
            edge(APPLE, EY, "AUDITED_BY", d(2022, 9, 24), d(2025, 9, 27), filings=4),
            edge(
                APPLE,
                "exchange:NASDAQ",
                "LISTED_ON",
                d(2022, 9, 24),
                d(2025, 9, 27),
                filings=12,
            ),
            edge(SUB, EY, "AUDITED_BY", d(2022, 9, 24), d(2025, 9, 27), filings=4),
            edge(SUB, CN, "OPERATES_IN", d(2022, 9, 24), d(2025, 9, 27), filings=4),
            edge(
                NV, NV_CHINA, "OPERATES_IN", d(2020, 1, 26), d(2025, 1, 26), filings=5
            ),
            edge(NV, PWC, "AUDITED_BY", d(2022, 1, 30), d(2025, 1, 26), filings=4),
            edge(BANK, EY, "AUDITED_BY", d(2021, 12, 31), d(2024, 12, 31), filings=3),
            edge(BANK, PWC, "AUDITED_BY", d(2025, 12, 31), d(2025, 12, 31), filings=1),
            edge(CHIP, EY, "AUDITED_BY", d(2021, 12, 31), d(2025, 12, 31), filings=4),
            edge(CHIP, CN, "OPERATES_IN", d(2021, 12, 31), d(2025, 12, 31), filings=4),
            edge(
                CHIP,
                f"{CHIP}:Geography:americasexcludingus",
                "OPERATES_IN",
                d(2021, 12, 31),
                d(2025, 12, 31),
            ),
        ],
        "metric_values": [
            value(APPLE, CN, 2024, d(2024, 9, 28), 66e9),
            value(
                APPLE, CN, 2025, d(2025, 9, 27), 64e9, filing="sec:0000320193-25-000079"
            ),
            value(APPLE, US, 2025, d(2025, 9, 27), 151e9),
            value(APPLE, GREATER_CHINA, 2025, d(2025, 9, 27), 70e9),
            value(APPLE, IPHONE, 2024, d(2024, 9, 28), 201e9),
            value(APPLE, IPHONE, 2025, d(2025, 9, 27), 209e9),
            value(APPLE, IPHONE, 2025, d(2025, 3, 29), 46e9, fp="Q2"),
            value(APPLE, MAC, 2023, d(2023, 9, 30), 29e9),
            value(APPLE, None, 2025, d(2025, 9, 27), 416e9),
            value(APPLE, None, 2024, d(2024, 9, 28), 391e9),
            value(NV, NV_CHINA, 2025, d(2025, 1, 26), 17e9),
            value(NV, None, 2025, d(2025, 1, 26), 130e9),
            value(BANK, None, 2025, d(2025, 12, 31), 40e9),
            value(BANK, None, 2024, d(2024, 12, 31), 38e9),
            value(CHIP, CN, 2025, d(2025, 12, 31), 5e9),
            value(CHIP, None, 2025, d(2025, 12, 31), 60e9),
            value(CHIP, None, 2024, d(2024, 12, 31), 50e9),
        ],
        "filing_events": [
            event(NV, 1, d(2024, 3, 4), "5.02"),
            event(NV, 2, d(2024, 3, 4), "9.01"),
            event(NV, 3, d(2024, 5, 22), "2.02"),
            event(NV, 4, d(2024, 6, 10), "5.02(c)"),
            event(NV, 5, d(2025, 2, 26), "2.02"),
            event(CHIP, 1, d(2024, 4, 1), "5.02"),
        ],
        "co_registrants": [
            {
                "filer_cik": APPLE,
                "cik": SUB,
                "filings": 4,
                "first_filing_date": d(2022, 10, 28),
                "last_filing_date": d(2025, 10, 31),
            }
        ],
    }


def graph(**changes: Any) -> Layer1Graph:
    return Layer1Graph.from_rows(world(), aliases=load_aliases(), **changes)


def metrics() -> MetricTable:
    return MetricTable.from_rows(world()["metric_values"])


def run(
    request: Layer1Request, table: MetricTable | None = None, **changes: Any
) -> tuple[list[Any], list[str]]:
    return graph(**changes).passages(request, table if table is not None else metrics())


def body(passage: Any) -> list[list[str]]:
    """Cells of the lines after the header."""

    lines = passage.text.splitlines()
    start = next(
        i
        for i, line in enumerate(lines)
        if line.split(" | ")[0] in ("member", "company", "rank", "filing date")
    )
    return [line.split(" | ") for line in lines[start + 1 :]]


def test_kinds_match_layer1_config() -> None:
    config = tomllib.loads((ROOT / "config/graph_rag_layer1.toml").read_text())
    axes = {a["label"]: a["edge"] for a in config["axes"]}
    allowed = {**axes, "Auditor": "AUDITED_BY", "Exchange": "LISTED_ON"}
    for kind in KINDS.values():
        assert all(label in allowed for label in kind.labels)
        assert set(kind.edges) <= set(allowed.values())
    assert set(KINDS) == {
        "profile",
        "auditors",
        "exchanges",
        "segments",
        "products",
        "geographies",
        "events_8k",
        "sector",
        "industry",
    }


def test_name_keys() -> None:
    assert name_keys("GreaterChinaSegmentMember", camel=True)[0] == ("greater", "china")
    assert name_keys("iPhone", camel=False) == (("iphone",), "iphone")
    assert name_keys("IPhoneMember", camel=True)[1] == "iphone"
    assert name_keys("Open AI Group PBC", camel=False)[1] == "openaigroup"
    assert name_keys("DELOITTE & TOUCHE LLP", camel=False)[0] == (
        "deloitte",
        "and",
        "touche",
    )
    assert name_keys("Reprogrammed Interchange L L C", camel=False)[0] == (
        "reprogrammed",
        "interchange",
    )
    assert name_keys("The Segment", camel=False) == ((), "")


def test_sector_name() -> None:
    assert sector_name("technology") == sector_name("IT") == "Information Technology"
    assert sector_name("Communication Services") == "Communication"
    assert sector_name(" health  care ") == "Health Care"
    assert sector_name("Tech stuff") is None
    assert len(SECTORS) == 11


def test_resolve_geography() -> None:
    g = graph()
    for name in ("China", "PRC", "CN"):
        found, note = g.resolve("geographies", name)
        assert found[0] == MemberMatch(CN, True) and note is None
    found, _ = g.resolve("geographies", "China")
    assert [m.member_id for m in found] == [CN, NV_CHINA, GREATER_CHINA]
    assert not any(m.exact for m in found[1:])
    found, _ = g.resolve("geographies", "United States")
    assert [m.member_id for m in found] == [
        US
    ]  # not "Americas Excluding United States"
    assert g.resolve("geographies", "Asia Pacific") == (
        [],
        "geographies 'Asia Pacific': no member matched",
    )
    assert [m.member_id for m in g.resolve("geographies", "US")[0]] == [US]
    assert [m.member_id for m in g.resolve("geographies", "Canada")[0]] == [
        "geo:country:CA"
    ]
    assert [m.member_id for m in g.resolve("geographies", "California")[0]] == [
        "geo:stpr:CA"
    ]
    assert g.resolve("geographies", "International")[0] == [
        MemberMatch("geo:us-gaap:NonUsMember", True)
    ]
    # Company facts: only the company's members, partial only without exact.
    assert [m.member_id for m in g.resolve("geographies", "China", [APPLE])[0]] == [CN]
    assert [m.member_id for m in g.resolve("geographies", "China", [NV])[0]] == [
        NV_CHINA
    ]
    assert g.resolve("geographies", "--") == ([], "geographies '--': unreadable name")


def test_resolve_auditor_exchange_product_aliases() -> None:
    g = graph()
    assert g.resolve("auditors", "PwC")[0] == [MemberMatch(PWC, True)]
    assert g.resolve("auditors", "Ernst & Young")[0] == [MemberMatch(EY, True)]
    assert g.resolve("exchanges", "NYSE Arca")[0] == [
        MemberMatch("exchange:NYSEArca", True)
    ]
    assert g.resolve("exchanges", "Nasdaq Global Select Market")[0] == [
        MemberMatch("exchange:NASDAQ", True)
    ]
    assert g.resolve("products", "iphone")[0] == [MemberMatch(IPHONE, True)]
    assert g.resolve("products", "Customer A")[0] == []  # anonymous, other label


def test_generic_partial_dropped() -> None:
    rows = world()
    rows["members"] += [
        member(f"{APPLE}:Product:s{i}", "Product", f"Thing {i} Services")
        for i in range(MAX_PARTIAL + 1)
    ]
    found, note = Layer1Graph.from_rows(rows).resolve("products", "Services")
    assert found == [MemberMatch(f"{APPLE}:Product:services", True)]
    assert (
        note
        == f"products 'Services': too generic ({MAX_PARTIAL + 1} partial matches dropped)"
    )


def test_headers_pinned() -> None:
    assert MEMBER_HEADER == (
        "member | node | role | first fact period end | last fact period end"
        " | first FY | last FY | filings | value | asked"
    )
    assert EVENTS_HEADER == "filing date | item | item title | filing"
    assert PROFILE_HEADER == (
        "company | CIK | SIC | SIC description | sector | state of incorporation"
        " | fiscal year end month | co-registrants"
    )
    facts, _ = run(
        Layer1Request(companies=((APPLE, "Apple"),), facts=(FactAsk("products"),))
    )
    assert facts[0].text.splitlines()[0] == MEMBER_HEADER
    cohort, _ = run(
        Layer1Request(
            cohort=(
                CohortFilter("geographies", ("China",)),
                CohortFilter("auditors", (), "Apple"),
            ),
        )
    )
    assert cohort[-1].text.splitlines()[2] == (
        "company | SIC | sector | geographies: China | auditors: same as Apple"
        " | fiscal period | value"
    )
    ranked, _ = run(
        Layer1Request(
            cohort=(CohortFilter("industry", ("3674",)),),
            metrics=("revenue",),
            rank_order="highest",
        )
    )
    assert ranked[0].text.splitlines()[2] == (
        "rank | company | SIC | industry: 3674 | metric | fiscal period | period"
        " | value | unit | concept"
    )


def test_company_facts_products_order_values_and_period() -> None:
    req = Layer1Request(companies=((APPLE, "Apple"),), facts=(FactAsk("products"),))
    passages, _ = run(req)
    assert body(passages[0]) == [
        [
            "iPhone",
            "Product",
            "entity",
            "2019-09-28",
            "2025-09-27",
            "FY2024",
            "FY2025",
            "9",
            "revenue FY2025 209,000,000,000 USD",
            "–",
        ],
        [
            "Mac",
            "Product",
            "entity",
            "2019-09-28",
            "2023-09-30",
            "FY2023",
            "FY2023",
            "4",
            "revenue FY2023 29,000,000,000 USD",
            "–",
        ],
        [
            "Services",
            "Product",
            "class",
            "2019-09-28",
            "2025-09-27",
            "–",
            "–",
            "9",
            "–",
            "–",
        ],
    ]
    # Asked FY2023: the qualifying member first, with the asked label.
    lines = body(
        run(
            Layer1Request(
                companies=((APPLE, "Apple"),),
                facts=(FactAsk("products"),),
                fiscal_years=(2023,),
            )
        )[0][0]
    )
    assert [(c[0], c[8], c[9]) for c in lines] == [
        ("Mac", "revenue FY2023 29,000,000,000 USD", "FY2023"),
        ("iPhone", "–", "–"),
        ("Services", "–", "–"),
    ]
    # A quarter value; Q4 is not tagged.
    q2 = body(
        run(
            Layer1Request(
                companies=((APPLE, "Apple"),),
                facts=(FactAsk("products", ("iPhone",)),),
                fiscal_years=(2025,),
                fiscal_periods=("Q2",),
            )
        )[0][0]
    )
    assert q2[0][8:] == ["revenue FY2025 Q2 46,000,000,000 USD", "FY2025 Q2"]
    passages, notes = run(
        Layer1Request(
            companies=((APPLE, "Apple"),),
            facts=(FactAsk("products", ("iPhone",)),),
            fiscal_years=(2025,),
            fiscal_periods=("Q4",),
        )
    )
    assert body(passages[0])[0][8:] == ["–", "–"] and Q4_NOTE in notes


def test_geographies_with_names_any_edge_and_shared_node() -> None:
    req = Layer1Request(
        companies=((APPLE, "Apple"),),
        facts=(FactAsk("geographies", ("Greater China",)),),
    )
    lines = body(run(req)[0][0])
    assert [c[:2] for c in lines] == [["Greater China Segment", "Segment"]]
    lines = body(
        run(
            Layer1Request(
                companies=((APPLE, "Apple"),), facts=(FactAsk("geographies"),)
            )
        )[0][0]
    )
    assert [c[1] for c in lines] == [
        f"Geography {CN}",
        f"Geography {US}",
    ]  # OPERATES_IN only


def test_auditors_period_rule_and_fiscal_cells() -> None:
    req = Layer1Request(
        companies=((BANK, "Bank"),),
        facts=(FactAsk("auditors"),),
        fiscal_years=(2025, 2023),
    )
    lines = body(run(req)[0][0])
    assert [(c[0], c[5], c[6], c[9]) for c in lines] == [
        ("PricewaterhouseCoopers LLP", "FY2025", "FY2025", "FY2025"),
        ("Ernst & Young LLP", "FY2021", "FY2024", "FY2023"),
    ]
    # NVIDIA-like: FY2025 ends 2025-01-26 (from the FY revenue row).
    lines = body(
        run(
            Layer1Request(
                companies=((NV, "NV"),),
                facts=(FactAsk("auditors"),),
                fiscal_years=(2025,),
            )
        )[0][0]
    )
    assert lines[0][5:7] == ["FY2022", "FY2025"] and lines[0][9] == "FY2025"
    # Without a metric table the fiscal window end is used.
    lines = body(
        run(
            Layer1Request(
                companies=((NV, "NV"),),
                facts=(FactAsk("auditors"),),
                fiscal_years=(2026,),
            ),
            MetricTable.from_rows([]),
        )[0][0]
    )
    assert lines[0][9] == "–"


def test_events_8k() -> None:
    req = Layer1Request(
        companies=((NV, "NV"),),
        facts=(FactAsk("events_8k", ("Item 5.2",)),),
        filed_months=("2024-06", "2024-03"),
    )
    passages, _ = run(req)
    lines = passages[0].text.splitlines()
    assert lines[:2] == ["2 8-K items in the window", EVENTS_HEADER]
    assert [c[:3] for c in body(passages[0])] == [
        [
            "2024-06-10",
            "5.02",
            "Departure or Election of Directors or Officers; Compensatory Arrangements of Officers",
        ],
        [
            "2024-03-04",
            "5.02",
            "Departure or Election of Directors or Officers; Compensatory Arrangements of Officers",
        ],
    ]
    assert (
        body(passages[0])[0][3]
        == f"https://www.sec.gov/Archives/edgar/data/2/{NV}25000004/"
    )
    # Fiscal FY2025 of a January year end: 2024-02-01 .. 2025-01-31.
    fiscal = run(
        Layer1Request(
            companies=((NV, "NV"),), facts=(FactAsk("events_8k"),), fiscal_years=(2025,)
        )
    )[0][0]
    assert [c[0] for c in body(fiscal)] == [
        "2024-06-10",
        "2024-05-22",
        "2024-03-04",
        "2024-03-04",
    ]
    calendar = run(
        Layer1Request(
            companies=((NV, "NV"),),
            facts=(FactAsk("events_8k"),),
            fiscal_years=(2025,),
            calendar=True,
        )
    )[0][0]
    assert [c[0] for c in body(calendar)] == ["2025-02-26"]


def test_events_cut_keeps_total() -> None:
    rows = world()
    rows["filing_events"] = [
        event(NV, i, date.fromordinal(d(2024, 1, 1).toordinal() + i), "8.01")
        for i in range(MAX_ROWS + 5)
    ]
    passages, notes = Layer1Graph.from_rows(rows).passages(
        Layer1Request(companies=((NV, "NV"),), facts=(FactAsk("events_8k"),)), None
    )
    assert passages[0].text.splitlines()[0] == f"{MAX_ROWS + 5} 8-K items in the window"
    assert len(body(passages[0])) == MAX_ROWS
    assert notes == [f"Nvidia: 8-K items cut to {MAX_ROWS} of {MAX_ROWS + 5}"]


def test_profile_passage_and_sector_source() -> None:
    req = Layer1Request(companies=((APPLE, "Apple"),), facts=(FactAsk("profile"),))
    passages, notes = run(req)
    assert body(passages[0]) == [
        [
            "Apple",
            APPLE,
            "3571",
            "SIC 3571",
            "Information Technology",
            "DE",
            "9",
            display_name("APPLE SUB LLC"),
        ]
    ]
    assert notes == [f"Apple: {SECTOR_FROM_SIC}"]
    profile = CompanyProfile(APPLE, "Apple Inc.", ("AAPL",), "Tech Sector", 7.0, 1)
    passages, notes = run(req, profiles={APPLE: profile})
    assert body(passages[0])[0][:5] == [
        "Apple (AAPL)",
        APPLE,
        "3571",
        "SIC 3571",
        "Tech Sector",
    ]
    assert notes == [] and passages[0].context == "Apple (AAPL) | XBRL graph: profile"


def test_cohort_like_company_intersection() -> None:
    req = Layer1Request(
        companies=((APPLE, "Apple Inc."),),
        cohort=(
            CohortFilter("auditors", (), "Apple Inc."),
            CohortFilter("geographies", ("China",)),
            CohortFilter("industry", ("36",)),
        ),
    )
    passages, notes = run(req)
    hop, cohort = passages
    assert (hop.cik, hop.context) == (APPLE, "Apple | XBRL graph: auditors")
    assert cohort.cik == "" and cohort.company_name == "companies"
    lines = cohort.text.splitlines()
    assert lines[0].startswith(
        "conditions: auditors = same as Apple (Ernst & Young LLP) AND geographies = China"
    )
    assert lines[1] == "1 companies match; 1 shown"
    # Apple excluded (X), the co-registrant (not universe), NVIDIA (PwC), the bank (SIC).
    assert body(cohort) == [
        [
            "Chip Maker",
            "3674",
            "Information Technology",
            "same as Apple: Ernst & Young LLP [Auditor] 2021-12-31..2025-12-31",
            "China [Geography] 2021-12-31..2025-12-31",
            "3674 SIC 3674",
            "FY2025",
            "revenue 5,000,000,000 USD (China)",
        ]
    ]
    assert SECTOR_FROM_SIC in notes


def test_cohort_latest_without_period_and_period_rule() -> None:
    # The bank's latest auditor is PwC: it is not "audited by EY" now, but was in FY2023.
    latest = run(Layer1Request(cohort=(CohortFilter("auditors", ("EY",)),)))[0][0]
    assert [c[0] for c in body(latest)] == ["Apple", "Chip Maker"]
    fy2023 = run(
        Layer1Request(cohort=(CohortFilter("auditors", ("EY",)),), fiscal_years=(2023,))
    )[0][0]
    assert [c[0] for c in body(fy2023)] == ["Apple", "Chip Maker", "First Bank"]


def test_cohort_unresolved_and_empty() -> None:
    passages, notes = run(
        Layer1Request(cohort=(CohortFilter("geographies", ("Atlantis",)),))
    )
    assert passages == []
    assert "geographies 'Atlantis': no member matched" in notes
    passages, notes = run(
        Layer1Request(cohort=(CohortFilter("auditors", (), "Nobody Corp"),))
    )
    assert passages == [] and "like_company 'Nobody Corp': no company resolved" in notes
    passages, _ = run(
        Layer1Request(
            cohort=(
                CohortFilter("auditors", ("PwC",)),
                CohortFilter("industry", ("73",)),
            )
        )
    )
    lines = passages[0].text.splitlines()
    assert lines[1] == "0 companies match" and len(lines) == 3


def test_cohort_truncation_tail() -> None:
    rows = world()
    rows["companies"] += [
        company(f"9{i:09d}", f"Bank {i:03d}", "6022") for i in range(300)
    ]
    req = Layer1Request(cohort=(CohortFilter("sector", ("Financials",)),))
    passages, notes = Layer1Graph.from_rows(rows).passages(req, None)
    lines = passages[0].text.splitlines()
    assert lines[1] == f"301 companies match; {MAX_ROWS} shown"
    assert len(body(passages[0])) == MAX_ROWS + 1  # detail lines + the names tail
    assert lines[-1].startswith("also: Bank 060; ") and lines[-1].endswith(
        f" and {301 - MAX_ROWS - NAMES_TAIL} more"
    )
    assert (
        f"cohort: 301 companies match; {MAX_ROWS} detailed, {NAMES_TAIL} names only"
        in notes
    )


def test_rank_company_total() -> None:
    req = Layer1Request(
        cohort=(CohortFilter("sector", ("Technology",)),),
        metrics=("revenue",),
        fiscal_years=(2025,),
        rank_order="highest",
        rank_limit=1,
    )
    passages, _ = run(req)
    lines = passages[0].text.splitlines()
    assert lines[0].endswith("ranked by revenue FY2025 (company total), highest first")
    assert (
        lines[1]
        == "3 companies match; 3 with a value; 0 companies have no revenue for FY2025"
    )
    assert body(passages[0]) == [
        [
            "1",
            "Apple",
            "3571",
            "Information Technology",
            "revenue",
            "FY2025",
            "2024-09-01 to 2025-09-27",
            "416,000,000,000",
            "USD",
            "Revenues",
        ],
        [
            "2",
            "Nvidia",
            "3674",
            "Information Technology",
            "revenue",
            "FY2025",
            "2024-01-01 to 2025-01-26",
            "130,000,000,000",
            "USD",
            "Revenues",
        ],
        [
            "3",
            "Chip Maker",
            "3674",
            "Information Technology",
            "revenue",
            "FY2025",
            "2024-12-01 to 2025-12-31",
            "60,000,000,000",
            "USD",
            "Revenues",
        ],
    ]
    lowest = run(
        Layer1Request(
            cohort=(CohortFilter("industry", ("3674",)),),
            metrics=("revenue",),
            fiscal_years=(2024,),
            rank_order="lowest",
        )
    )[0][0]
    assert (
        lowest.text.splitlines()[1]
        == "2 companies match; 1 with a value; 1 companies have no revenue for FY2024"
    )
    assert [c[1] for c in body(lowest)[:1]] == ["Chip Maker"]
    assert lowest.text.splitlines()[-1] == "also: Nvidia"
    # Without years: newest FY per company, mixed years noted.
    older = MetricTable.from_rows(
        r
        for r in world()["metric_values"]
        if (r["cik"], r["fiscal_year"]) != (BANK, 2025)
    )
    ranked, notes = run(
        Layer1Request(metrics=("revenue",), rank_order="highest"), older
    )
    assert "latest fiscal years differ: FY2024-FY2025" in notes
    assert [c[1] for c in body(ranked[0])][:2] == ["Apple", "Nvidia"]
    _, notes = run(
        Layer1Request(
            cohort=(CohortFilter("industry", ("3674",)),), rank_order="highest"
        )
    )
    assert "rank needs a metric: dropped" in notes


def test_rank_named_companies_only() -> None:
    req = Layer1Request(
        companies=((APPLE, "Apple Inc."), (CHIP, "Chip Maker")),
        metrics=("revenue",),
        fiscal_years=(2025,),
        rank_order="highest",
    )
    ranked = run(req)[0][-1]
    lines = ranked.text.splitlines()
    assert lines[0].startswith("conditions: named companies only;")
    assert [c[1] for c in body(ranked)] == ["Apple", "Chip Maker"]
    # One named company: the whole universe is ranked.
    one = run(
        Layer1Request(
            ((APPLE, "Apple Inc."),),
            metrics=("revenue",),
            fiscal_years=(2025,),
            rank_order="highest",
        )
    )[0][-1]
    assert one.text.splitlines()[0].startswith("conditions: none (all universe")


def test_hop_company_missing_from_gold() -> None:
    outside = (("0009999999", "Foo Inc"),)
    for kind in ("sector", "industry", "auditors"):
        passages, notes = run(
            Layer1Request(outside, cohort=(CohortFilter(kind, (), "Foo Inc"),))
        )
        assert passages == []
        assert "like_company 'Foo Inc': not in the layer-1 graph" in notes
    passages, notes = run(Layer1Request(outside, (FactAsk("profile"),)))
    assert passages == [] and "Foo Inc: not in the layer-1 graph" in notes


def test_rank_member_value_best_member() -> None:
    req = Layer1Request(
        cohort=(CohortFilter("geographies", ("China",)),),
        metrics=("revenue",),
        fiscal_years=(2025,),
        rank_order="highest",
        rank_basis="member_value",
    )
    passages, _ = run(req)
    # Apple: exact China (64e9) over its Greater China segment (70e9).
    assert [(c[1], c[4], c[7]) for c in body(passages[0])] == [
        ("Apple", "revenue (China)", "64,000,000,000"),
        ("Nvidia", "revenue (China Including Hong Kong)", "17,000,000,000"),
        ("Chip Maker", "revenue (China)", "5,000,000,000"),
    ]


def test_rank_member_value_tie_break_prefers_shared_geo() -> None:
    # A second exact "China" member (company-scoped, larger value) loses to
    # geo:country:CN, as in the eval's filter_then_rank (never larger value).
    rows = world()
    own = f"{APPLE}:Geography:china"
    rows["members"].append(member(own, "Geography", "China", "ChinaMember"))
    rows["company_members"].append(
        edge(APPLE, own, "OPERATES_IN", d(2024, 9, 28), d(2025, 9, 27))
    )
    rows["metric_values"].append(value(APPLE, own, 2025, d(2025, 9, 27), 90e9))
    req = Layer1Request(
        cohort=(CohortFilter("geographies", ("China",)),),
        metrics=("revenue",),
        fiscal_years=(2025,),
        rank_order="highest",
        rank_basis="member_value",
    )
    passages, _ = Layer1Graph.from_rows(rows, aliases=load_aliases()).passages(
        req, MetricTable.from_rows(rows["metric_values"])
    )
    assert body(passages[0])[0][7] == "64,000,000,000"


def test_passage_fields_and_shares() -> None:
    names = tuple((cik, cik) for cik in (APPLE, NV, BANK, CHIP))
    req = Layer1Request(
        companies=names,
        facts=(FactAsk("auditors"), FactAsk("geographies")),
        cohort=(CohortFilter("sector", ("Financials",)),),
    )
    passages, _ = run(req)
    assert {p.corpus for p in passages} == {LAYER1_CORPUS}
    assert all(
        p.form == "XBRL" and p.document_type == "XBRL graph" and p.chunk_ids == ()
        for p in passages
    )
    apple = next(p for p in passages if p.context == "Apple | XBRL graph: geographies")
    assert (
        apple.sec_url == "https://www.sec.gov/Archives/edgar/data/1/000032019325000079/"
    )
    assert apple.tokens == len(apple.text) // 4 and apple.fiscal_year is None
    # 8 company-facts calls: share max(5, 40 // 8) = 5 each; the cohort keeps 20.
    rows = world()
    rows["members"] += [
        member(f"{APPLE}:Product:p{i}", "Product", f"P{i}") for i in range(30)
    ]
    rows["company_members"] += [
        edge(APPLE, f"{APPLE}:Product:p{i}", "SELLS", d(2020, 1, 1), d(2021, 1, 1))
        for i in range(30)
    ]
    rows["companies"] += [
        company(f"9{i:09d}", f"Bank {i:03d}", "6022") for i in range(30)
    ]
    asks = tuple(
        FactAsk(k)
        for k in (
            "products",
            "auditors",
            "exchanges",
            "geographies",
            "segments",
            "events_8k",
            "profile",
            "products",
        )
    )
    found, notes = Layer1Graph.from_rows(rows).passages(
        Layer1Request(
            companies=((APPLE, "Apple"),),
            facts=asks,
            cohort=(CohortFilter("sector", ("Financials",)),),
        ),
        None,
    )
    assert len(body(found[0])) == MIN_SHARE
    assert f"Apple: XBRL graph products lines cut to {MIN_SHARE} of 33" in notes
    assert (
        found[-1].text.splitlines()[1]
        == f"31 companies match; {MIN_COHORT_SHARE + MAX_ROWS - 8 * MIN_SHARE - MIN_COHORT_SHARE} shown"
    )


def test_universe_only() -> None:
    cohort = run(Layer1Request(cohort=(CohortFilter("geographies", ("China",)),)))[0][0]
    assert "Apple Sub" not in cohort.text
    facts = run(Layer1Request(companies=((SUB, "Sub"),), facts=(FactAsk("auditors"),)))[
        0
    ][0]
    assert facts.cik == SUB and body(facts)[0][0] == "Ernst & Young LLP"


def test_company_cik() -> None:
    g = graph()
    assert g.company_cik("Apple", ((APPLE, "Apple Inc."),)) == APPLE
    assert g.company_cik("NVIDIA Corporation", ()) == NV
    assert g.company_cik("Apple", ()) == APPLE  # equal beats the "apple sub" prefix
    assert g.company_cik("Nobody", ()) is None


def test_from_gold(tmp_path: Path) -> None:
    write_layer1_gold(tmp_path, **world())
    req = Layer1Request(
        companies=((APPLE, "Apple"), (NV, "NV")),
        facts=(
            FactAsk("geographies", ("China",)),
            FactAsk("events_8k"),
            FactAsk("profile"),
        ),
        cohort=(CohortFilter("auditors", ("EY",)),),
        metrics=("revenue",),
        fiscal_years=(2025,),
    )
    expected = graph().passages(req, metrics())
    loaded = Layer1Graph.from_gold(tmp_path, aliases_path=ALIASES_PATH).passages(
        req, metrics()
    )
    assert loaded == expected and expected[0]


def test_from_gold_missing_catalog(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Layer1Graph.from_gold(tmp_path)
