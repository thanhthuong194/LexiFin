"""Synthetic layer-1 world for the graph eval tests (B §8).

14 universe companies: 6 utilities (SIC 4911), 5 semiconductor makers (SIC
3674) and 3 software companies (SIC 7372) in the IT sector, plus one
co-registrant. Traps: CN beside "China Including Hong Kong" and a "Greater
China" segment; two "Vector 365" product vintages from different source
filings; Person / Customer A members; an aggregate segment; a restated USD
row and a pre-split EPS row; one company with two non-overlapping auditor
edges and one with two overlapping edges; 8-K rows including 9.01.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from src.evals.graph_data import Directory, GraphTables, build_directory, graph_tables
from src.rag_engine.universe import CompanyProfile
from tests.layer1_support import write_layer1_gold

AS_OF = date(2026, 12, 15)
U1, U2, U3, U4, U5, U6 = (f"0000000{n}" for n in range(101, 107))
COREG = "0000000107"
S1, S2, S3, S4, S5 = (f"0000000{n}" for n in range(201, 206))
W1, W2, W3 = (f"0000000{n}" for n in range(206, 209))
EY, DT, PWC, KPMG, GT = (
    f"auditor:pcaob:{n}" for n in ("42", "34", "238", "185", "248")
)
NYSE, NASDAQ, CHX, BZX = (f"exchange:{c}" for c in ("NYSE", "NASDAQ", "CHX", "CboeBZX"))

# cik, SEC name, sic, fiscal year end month, sector (None: SIC), decile, ticker
COMPANIES: tuple[tuple[str, str, str, int, str | None, int | None, str], ...] = (
    (U1, "ALPHA POWER CO", "4911", 12, "Utilities", 3, "APW"),
    (U2, "BETA ELECTRIC INC", "4911", 12, "Utilities", 5, "BEL"),
    (U3, "GAMMA ENERGY CORP", "4911", 12, "Utilities", 7, "GEN"),
    (U4, "DELTA UTILITIES INC", "4911", 12, "Utilities", 8, "DUT"),
    (U5, "EPSILON GRID CO", "4911", 12, "Utilities", 9, "EPG"),
    (U6, "ZETA LIGHT CORP", "4911", 12, None, None, "ZLT"),  # no profile
    (S1, "ORBIT SEMICONDUCTOR INC", "3674", 1, "Information Technology", 1, "ORB"),
    (S2, "PULSAR CHIPS CORP", "3674", 12, "Information Technology", 2, "PLS"),
    (S3, "QUASAR DEVICES INC", "3674", 9, "Information Technology", 4, "QSR"),
    (S4, "NEBULA MICRO INC", "3674", 12, "Information Technology", 6, "NBM"),
    (S5, "COMET SILICON CORP", "3674", 12, "Information Technology", 8, "CMT"),
    (W1, "VECTOR SOFTWARE CORP", "7372", 6, "Information Technology", 1, "VSW"),
    (W2, "MATRIX CLOUD INC", "7372", 12, "Information Technology", 3, "MXC"),
    (W3, "LINKED SYSTEMS INC", "7372", 12, None, 5, "LNK"),  # sector from SIC
)
SIC_TEXT = {
    "4911": "ELECTRIC SERVICES",
    "3674": "SEMICONDUCTORS & RELATED DEVICES",
    "7372": "SERVICES-PREPACKAGED SOFTWARE",
}
MONTH_END = {12: (12, 31), 1: (1, 28), 9: (9, 27), 6: (6, 30)}
METRIC_SCALE = {
    "revenue": 1e9,
    "net_income": 1.5e8,
    "total_assets": 3e9,
    "eps_diluted": 0.05,
    "capex": 5e7,
    "long_term_debt": 8e8,
    "operating_cash_flow": 2e8,
}
UNITS = {"eps_diluted": "USD/shares"}
CONCEPTS = {
    "revenue": "Revenues",
    "net_income": "NetIncomeLoss",
    "total_assets": "Assets",
    "eps_diluted": "EarningsPerShareDiluted",
    "capex": "PaymentsToAcquirePropertyPlantAndEquipment",
    "long_term_debt": "LongTermDebt",
    "operating_cash_flow": "NetCashProvidedByUsedInOperatingActivities",
}
COUNTRY_NAMES = {
    "US": "United States",
    "CA": "Canada",
    "MX": "Mexico",
    "CN": "China",
    "TW": "Taiwan",
    "JP": "Japan",
    "IN": "India",
}


def _month(cik: str) -> int:
    return next(c[3] for c in COMPANIES if c[0] == cik)


def years(cik: str) -> range:
    return range(2022, 2027) if cik == S1 else range(2021, 2026)


def fy_end(cik: str, year: int) -> date:
    return date(year, *MONTH_END[_month(cik)])


def source(cik: str, year: int) -> str:
    """The vintage layer 1 keeps: the 10-K two years later, else the last."""

    return f"sec:{cik}-{min(year + 2, years(cik)[-1])}"


class World:
    def __init__(self) -> None:
        self.rows: dict[str, list[dict[str, Any]]] = {
            "companies": [],
            "members": [],
            "company_members": [],
            "metric_values": [],
            "filing_events": [],
        }

    def value(
        self,
        cik: str,
        member_id: str | None,
        metric: str,
        year: int,
        value: float,
        *,
        period: str = "FY",
        first: float | None = None,
        filing: str | None = None,
    ) -> None:
        end = fy_end(cik, year)
        if period != "FY":
            end -= timedelta(days=91 * (4 - int(period[1])))
        self.rows["metric_values"].append(
            {
                "cik": cik,
                "member_id": member_id,
                "metric": metric,
                "fiscal_year": year,
                "fiscal_period": period,
                "period_start": None,
                "period_end": end,
                "value": value,
                "unit": UNITS.get(metric, "USD"),
                "concept": CONCEPTS.get(metric, "Revenues"),
                "value_first_reported": value if first is None else first,
                "filings": 1,
                "source_fact_id": f"fact:{cik}:{member_id}:{metric}:{year}:{period}",
                "source_filing_id": filing or source(cik, year),
            }
        )

    def member(
        self,
        member_id: str,
        label: str,
        name: str,
        *,
        cik: str | None = None,
        role: str = "entity",
        local: tuple[str, ...] = (),
        vocabulary: str = "extension",
    ) -> str:
        if not any(m["member_id"] == member_id for m in self.rows["members"]):
            self.rows["members"].append(
                {
                    "member_id": member_id,
                    "cik": cik,
                    "label": label,
                    "axis": f"{label}Axis",
                    "vocabulary": vocabulary,
                    "display_name": name,
                    "role": role,
                    "local_names": list(local or (name.replace(" ", "") + "Member",)),
                }
            )
        return member_id

    def own(self, cik: str, label: str, name: str, **kwargs: Any) -> str:
        key = "".join(c for c in name.lower() if c.isalnum())
        return self.member(f"{cik}:{label}:{key}", label, name, cik=cik, **kwargs)

    def country(self, iso: str) -> str:
        return self.member(
            f"geo:country:{iso}", "Geography", COUNTRY_NAMES[iso], vocabulary="country"
        )

    def edge(
        self, cik: str, member_id: str, edge: str, first: date, last: date
    ) -> None:
        self.rows["company_members"].append(
            {
                "cik": cik,
                "member_id": member_id,
                "edge": edge,
                "first_period_end": first,
                "last_period_end": last,
                "filings": 4,
            }
        )

    def audit(self, cik: str, firm: str, first: int, last: int) -> None:
        self.edge(cik, firm, "AUDITED_BY", fy_end(cik, first), fy_end(cik, last))

    def listed(self, cik: str, exchange: str, last: date = date(2026, 9, 30)) -> None:
        self.edge(cik, exchange, "LISTED_ON", date(2021, 3, 31), last)

    def event(self, cik: str, day: date, *items: str) -> None:
        for item in items:
            self.rows["filing_events"].append(
                {
                    "filing_id": f"sec:{cik}-{day.isoformat()}",
                    "cik": cik,
                    "filing_date": day,
                    "item": item,
                }
            )

    def shares(self, cik: str, member_id: str, share: float, span: range) -> None:
        """FY revenue rows of a member at `share` of the company revenue."""

        for year in span:
            self.value(
                cik, member_id, "revenue", year, round(revenue(cik, year) * share)
            )


def base(cik: str) -> float:
    return 100.0 + 23 * [c[0] for c in COMPANIES].index(cik)


def revenue(cik: str, year: int) -> float:
    return round(base(cik) * METRIC_SCALE["revenue"] * 1.1 ** (year - 2021))


def _totals(world: World) -> None:
    for cik, *_ in COMPANIES:
        for year in years(cik):
            for metric, scale in METRIC_SCALE.items():
                growth = 1.0 if (cik, metric) == (U2, "total_assets") else 1.1
                value = base(cik) * scale * growth ** (year - 2021)
                value = round(value, 2) if metric == "eps_diluted" else round(value)
                first = None
                if (cik, metric, year) == (U3, "revenue", 2023):
                    first = value * 1.02  # restated later
                if (cik, metric, year) == (S2, "eps_diluted", 2022):
                    first = value * 4  # before a 4:1 split
                if (cik, metric, year) == (U3, "net_income", 2022):
                    value = round(base(U2) * scale * 1.1 * 1.004)  # 0.4% from U2
                world.value(cik, None, metric, year, value, first=first)


def _geography(world: World) -> None:
    for cik, isos in (
        (U1, ("US", "CA")),
        (U2, ("US", "CA", "MX")),
        (U3, ("US",)),
        (U4, ("US",)),
        (U6, ("US",)),
        (S1, ("US", "CN", "TW")),
        (S2, ("US", "TW")),
        (S4, ("US", "CN", "JP")),
        (W1, ("US",)),
        (W2, ("US", "JP")),
        (W3, ("US", "IN")),
    ):
        for index, iso in enumerate(isos):
            world.shares(cik, world.country(iso), 0.5 / (index + 1), years(cik))
    other = ("Other Countries",)
    for cik in (U4, W1):
        world.shares(
            cik, world.own(cik, "Geography", *other, role="aggregate"), 0.1, years(cik)
        )
    world.shares(U6, world.own(U6, "Segment", "Canada Segment"), 0.2, years(U6))
    china_hk = world.own(S2, "Geography", "China Including Hong Kong")
    world.shares(S2, china_hk, 0.2, years(S2))
    for name, share in (("Greater China", 0.3), ("Americas", 0.2), ("Japan", 0.2)):
        segment = world.own(S3, "Segment", f"{name} Segment")
        world.shares(S3, segment, share, years(S3))


def _segments_and_products(world: World) -> None:
    for name, share, role in (
        ("Productivity", 0.4, "entity"),
        ("Cloud", 0.35, "entity"),
        ("Personal Computing", 0.2, "entity"),
        ("Corporate and Other", 0.05, "aggregate"),
    ):
        world.shares(W1, world.own(W1, "Segment", name, role=role), share, years(W1))
    old = world.own(W1, "Product", "Vector 365 Commercial")
    for year in (2021, 2022, 2023):
        world.value(
            W1, old, "revenue", year, revenue(W1, year) * 0.3, filing=f"sec:{W1}-{year}"
        )
    world.shares(
        W1,
        world.own(W1, "Product", "Vector 365 Commercial Cloud"),
        0.31,
        range(2023, 2026),
    )
    world.shares(W1, world.own(W1, "Product", "Xbox Content"), 0.1, years(W1))
    world.shares(W1, world.own(W1, "Product", "Office Three Six Five"), 0.05, years(W1))
    world.shares(W1, world.own(W1, "Product", "Linked In Corporation"), 0.07, years(W1))
    for name, share, span in (
        ("Data Center", 0.6, years(S1)),
        ("Gaming", 0.2, years(S1)),
        ("Automotive", 0.05, range(2024, 2027)),
        ("Crypto Mining", 0.03, range(2022, 2024)),
    ):
        world.shares(S1, world.own(S1, "Product", name), share, span)
    products = world.own(
        S1, "Product", "Products", role="class", local=("ProductsMember",)
    )
    world.shares(S1, products, 0.9, years(S1))
    center = f"{S1}:Product:datacenter"
    for quarter, value in (("Q1", 30e9), ("Q2", 33e9), ("Q3", 36e9)):
        world.value(S1, center, "revenue", 2026, value, period=quarter)
    world.shares(W2, world.own(W2, "Product", "Matrix Cloud"), 0.5, years(W2))
    world.shares(W2, world.own(W2, "Product", "Analytics"), 0.3, years(W2))
    world.own(W2, "Person", "John Smith")
    world.own(W2, "Customer", "Customer A", role="anonymous")


def _auditors_and_exchanges(world: World) -> None:
    for firm, name, local in (
        (EY, "Ernst & Young LLP", ("Ernst & Young LLP",)),
        (
            DT,
            "DELOITTE & TOUCHE LLP",
            ("DELOITTE & TOUCHE LLP", "Deloitte & Touche LLP"),
        ),
        (PWC, "PricewaterhouseCoopers LLP", ("PricewaterhouseCoopers LLP",)),
        (KPMG, "KPMG LLP", ("KPMG LLP",)),
        (GT, "Grant Thornton LLP", ("Grant Thornton LLP",)),
    ):
        world.member(firm, "Auditor", name, local=local, vocabulary="dei")
    for exchange, name, local in (
        (NYSE, "New York Stock Exchange", ("NYSE",)),
        (NASDAQ, "Nasdaq Stock Market", ("The Nasdaq Stock Market LLC",)),
        (CHX, "NYSE Chicago (Chicago Stock Exchange)", ("CHX",)),
        (BZX, "Cboe BZX Exchange", ("CboeBZX",)),
    ):
        world.member(exchange, "Exchange", name, local=local, vocabulary="dei")
    for cik, firm in (
        (U1, EY), (U2, EY), (U3, DT), (U4, EY), (S1, PWC), (S2, EY), (S3, EY),
        (S4, DT), (S5, KPMG), (W1, DT), (W2, EY), (W3, GT),
    ):  # fmt: skip
        world.audit(cik, firm, years(cik)[0], years(cik)[-1])
    world.audit(U5, PWC, 2021, 2022)
    world.audit(U5, GT, 2023, 2025)
    world.audit(U6, DT, 2021, 2025)
    world.audit(U6, EY, 2024, 2025)
    world.edge(COREG, EY, "AUDITED_BY", date(2021, 12, 31), date(2025, 12, 31))
    for cik in (U1, U2, U3, U4, U6, S4, W3):
        world.listed(cik, NYSE)
    for cik in (U5, S1, S2, S3, S5, W1, W2):
        world.listed(cik, NASDAQ)
    world.listed(U1, CHX)
    world.listed(U2, CHX, date(2022, 12, 31))
    world.listed(S3, BZX)


def _events(world: World) -> None:
    world.event(S1, date(2024, 2, 20), "2.02", "9.01")
    world.event(S1, date(2024, 3, 1), "5.02", "8.01")
    world.event(S2, date(2024, 2, 1), "2.02", "7.01")
    world.event(U1, date(2024, 5, 2), "5.02")
    world.event(U3, date(2024, 6, 10), "5.02")
    for cik in (U2, U4, U5, U6):
        world.event(cik, date(2024, 4, 25), "2.02")
    world.event(U1, date(2026, 8, 1), "5.02")
    world.event(U3, date(2026, 9, 15), "5.02")
    world.event(U4, date(2026, 9, 30), "8.01")


def world_rows() -> dict[str, list[dict[str, Any]]]:
    world = World()
    for cik, name, sic, month, *_ in COMPANIES:
        world.rows["companies"].append(_company(cik, name, sic, month, universe=True))
    world.rows["companies"].append(
        _company(COREG, "ALPHA POWER OPERATING LLC", "4911", 12, universe=False)
    )
    _totals(world)
    _geography(world)
    _segments_and_products(world)
    _auditors_and_exchanges(world)
    _events(world)
    _member_edges(world)
    return world.rows


MEMBER_EDGES = {
    "Segment": "HAS_SEGMENT",
    "Product": "SELLS",
    "Geography": "OPERATES_IN",
}


def _member_edges(world: World) -> None:
    """One edge per (company, member) with values, spanning their period ends."""

    labels = {m["member_id"]: m["label"] for m in world.rows["members"]}
    spans: dict[tuple[str, str], tuple[date, date]] = {}
    for row in world.rows["metric_values"]:
        if row["member_id"]:
            key, end = (row["cik"], row["member_id"]), row["period_end"]
            first, last = spans.get(key, (end, end))
            spans[key] = (min(first, end), max(last, end))
    for (cik, member_id), (first, last) in spans.items():
        world.edge(cik, member_id, MEMBER_EDGES[labels[member_id]], first, last)


def _company(
    cik: str, name: str, sic: str, month: int, *, universe: bool
) -> dict[str, Any]:
    return {
        "cik": cik,
        "company_name": name,
        "sic": sic,
        "sic_description": SIC_TEXT[sic],
        "state_of_incorporation": "DE",
        "is_universe": universe,
        "fiscal_year_end_month": month,
        "fiscal_year_offset": 0,
    }


def world_tables() -> GraphTables:
    return graph_tables(**world_rows())


def profiles() -> dict[str, CompanyProfile]:
    return {
        cik: CompanyProfile(cik, name, (ticker,), sector, 1.0, decile)
        for cik, name, _, _, sector, decile, ticker in COMPANIES
        if decile is not None
    }


def world_directory(tables: GraphTables | None = None) -> Directory:
    return build_directory(tables or world_tables(), profiles())


def world_gold(tmp_path: Path) -> Path:
    gold = tmp_path / "gold"
    write_layer1_gold(gold, **world_rows())
    return gold


HOLDINGS = """iShares Core S&P 500 ETF
Fund Holdings as of,"Sep 21, 2026"

Ticker,Name,Sector,Asset Class,Weight (%)
"""


def world_bronze(tmp_path: Path) -> Path:
    """A universe snapshot of the companies with a profile (ZETA has none)."""

    folder = tmp_path / "bronze" / "universe_snapshots" / "snapshot_date_20260923T0000Z"
    folder.mkdir(parents=True)
    lines = [
        f'"{ticker}","{name}","{sector}","Equity","1.0"'
        for _, name, _, _, sector, decile, ticker in COMPANIES
        if decile is not None and sector is not None
    ]
    (folder / "ivv_holdings.csv").write_text(
        HOLDINGS + "\n".join(lines), encoding="utf-8"
    )
    rows = [
        {
            "cik": cik,
            "company_name": name,
            "primary_ticker": ticker,
            "ticker_aliases": [ticker],
            "weight_pct": 20.0 - index,
        }
        for index, (cik, name, _, _, _, decile, ticker) in enumerate(COMPANIES)
        if decile is not None
    ]
    (folder / "universe.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return tmp_path / "bronze"
