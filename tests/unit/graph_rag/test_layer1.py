"""GraphRAG layer 1 SQL steps on tiny in-memory Silver tables."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from typing import Any

import duckdb
import pyarrow as pa
import pytest

from src.data_pipeline.pipelines.graph_rag.layer1 import (
    gold_tables,
    register_rules,
    run_steps,
)
from src.data_pipeline.pipelines.graph_rag.rules import UNIT_EXPRESSIONS, load_rules

pytestmark = pytest.mark.unit

US_GAAP = "http://fasb.org/us-gaap/2024"
DEI = "http://xbrl.sec.gov/dei/2024"
COUNTRY = "http://xbrl.sec.gov/country/2024"
STPR = "http://xbrl.sec.gov/stpr/2024"
SEGMENT = "StatementBusinessSegmentsAxis"
PRODUCT = "ProductOrServiceAxis"
GEOGRAPHY = "StatementGeographicalAxis"
CUSTOMER = "MajorCustomersAxis"

_S, _D, _I, _B = pa.string(), pa.date32(), pa.int32(), pa.bool_()
# Only the Silver columns the layer-1 SQL reads.
SCHEMAS: dict[str, dict[str, pa.DataType]] = {
    "filings": {
        "filing_id": _S,
        "cik": _S,
        "form": _S,
        "filing_date": _D,
        "accession_number": _S,
    },
    "filing_entities": {
        "filing_id": _S,
        "filing_date": _D,
        "cik": _S,
        "company_name": _S,
        "sic": _S,
        "sic_description": _S,
        "state_of_incorporation": _S,
        "fiscal_year_end": _S,
    },
    "sections": {"filing_id": _S, "section_kind": _S, "section_code": _S},
    "exhibits": {
        "filing_id": _S,
        "exhibit_ordinal": _I,
        "exhibit_number": _S,
        "description": _S,
        "href": _S,
        "resolved_document_id": _S,
    },
    "xbrl_instances": {"instance_id": _S, "filing_id": _S},
    "xbrl_contexts": {
        "context_key": _S,
        "instance_id": _S,
        "period_type": _S,
        "start_date": _D,
        "end_date": _D,
        "instant_date": _D,
        "segment_xml": _S,
        "scenario_xml": _S,
    },
    "xbrl_units": {"unit_key": _S, "normalized_expression": _S},
    "xbrl_concepts": {
        "concept_id": _S,
        "namespace_uri": _S,
        "local_name": _S,
        "is_extension": _B,
    },
    "xbrl_facts": {
        "fact_id": _S,
        "instance_id": _S,
        "concept_id": _S,
        "context_key": _S,
        "unit_key": _S,
        "normalized_value": _S,
        "raw_value": _S,
        "numeric_value": _S,
        "decimals": _S,
        "fact_order": _I,
    },
    "xbrl_dimensions": {
        "context_key": _S,
        "dimension_concept_id": _S,
        "member_concept_id": _S,
    },
    "xbrl_labels": {
        "concept_id": _S,
        "role_uri": _S,
        "language": _S,
        "label_text": _S,
    },
    "xbrl_networks": {
        "network_id": _S,
        "instance_id": _S,
        "linkbase_type": _S,
        "role_definition": _S,
    },
    "xbrl_relationships": {"network_id": _S, "target_concept_id": _S},
}

# (axis local name, member local name, member namespace)
Dim = tuple[str, str, str]
Period = date | tuple[date, date]


def ext(cik: str) -> str:
    return f"http://company{cik}.com/2024"


class World:
    """Minimal Silver rows; `run()` loads them into DuckDB and runs every step."""

    def __init__(self) -> None:
        self.rows: dict[str, list[dict[str, Any]]] = {name: [] for name in SCHEMAS}
        self.rows["xbrl_units"] = [
            {"unit_key": unit, "normalized_expression": expression}
            for unit, expression in UNIT_EXPRESSIONS.items()
        ] + [
            {
                "unit_key": "EUR",
                "normalized_expression": "{http://www.xbrl.org/2003/iso4217}EUR",
            }
        ]
        self.concepts: set[str] = set()
        self.count = 0
        self.con = duckdb.connect()

    def _next(self) -> int:
        self.count += 1
        return self.count

    def filing(
        self,
        cik: str,
        form: str,
        filed: date,
        *,
        fiscal_year_end: str = "1231",
        co_registrants: tuple[str, ...] = (),
    ) -> str:
        """A filing (ID = accession number), its entities and one XBRL instance."""

        filing_id = f"{int(cik):010d}-{filed:%y}-{self._next():06d}"
        self.rows["filings"].append(
            {
                "filing_id": filing_id,
                "cik": cik,
                "form": form,
                "filing_date": filed,
                "accession_number": filing_id,
            }
        )
        for entity in (cik, *co_registrants):
            self.rows["filing_entities"].append(
                {
                    "filing_id": filing_id,
                    "filing_date": filed,
                    "cik": entity,
                    "company_name": f"Company {entity}",
                    "fiscal_year_end": fiscal_year_end,
                }
            )
        self.rows["xbrl_instances"].append(
            {"instance_id": f"{filing_id}:i", "filing_id": filing_id}
        )
        return filing_id

    def concept(self, local: str, namespace: str = US_GAAP) -> str:
        concept_id = f"{namespace}#{local}"
        if concept_id not in self.concepts:
            self.concepts.add(concept_id)
            self.rows["xbrl_concepts"].append(
                {
                    "concept_id": concept_id,
                    "namespace_uri": namespace,
                    "local_name": local,
                    "is_extension": namespace.startswith("http://company"),
                }
            )
        return concept_id

    def context(self, filing_id: str, period: Period, *dims: Dim) -> str:
        key = f"{filing_id}:c{self._next()}"
        start, end, instant = (
            (*period, None) if isinstance(period, tuple) else (None, None, period)
        )
        self.rows["xbrl_contexts"].append(
            {
                "context_key": key,
                "instance_id": f"{filing_id}:i",
                "period_type": "instant" if instant else "duration",
                "start_date": start,
                "end_date": end,
                "instant_date": instant,
                "segment_xml": "<segment/>" if dims else None,
            }
        )
        for axis, member, namespace in dims:
            self.rows["xbrl_dimensions"].append(
                {
                    "context_key": key,
                    "dimension_concept_id": self.concept(axis),
                    "member_concept_id": self.concept(member, namespace),
                }
            )
        return key

    def fact(
        self,
        filing_id: str,
        concept: str,
        value: str,
        period: Period | None = None,
        *dims: Dim,
        context: str | None = None,
        unit: str = "USD",
        decimals: str = "-6",
        namespace: str = US_GAAP,
        raw: str | None = None,
    ) -> str:
        fact_id = f"{filing_id}:f{self._next()}"
        if context is None:
            assert period is not None
            context = self.context(filing_id, period, *dims)
        self.rows["xbrl_facts"].append(
            {
                "fact_id": fact_id,
                "instance_id": f"{filing_id}:i",
                "concept_id": self.concept(concept, namespace),
                "context_key": context,
                "unit_key": unit,
                "normalized_value": value,
                "raw_value": value if raw is None else raw,
                "numeric_value": None if namespace == DEI else value,
                "decimals": decimals,
                "fact_order": self.count,
            }
        )
        return fact_id

    def dei(self, filing_id: str, fy: int, fp: str, period_end: date) -> None:
        context = self.context(filing_id, period_end)
        for local, value in (
            ("DocumentFiscalYearFocus", str(fy)),
            ("DocumentFiscalPeriodFocus", fp),
            ("DocumentPeriodEndDate", period_end.isoformat()),
        ):
            self.fact(filing_id, local, value, context=context, namespace=DEI)

    def member(self, filing_id: str, dim: Dim, period: Period) -> None:
        """A key-axis member seen in one context (no fact needed)."""

        self.context(filing_id, period, dim)

    def on_statement(self, filing_id: str, concept: str) -> None:
        """Present `concept` on a face statement of the filing."""

        network = f"{filing_id}:n{self._next()}"
        self.rows["xbrl_networks"].append(
            {
                "network_id": network,
                "instance_id": f"{filing_id}:i",
                "linkbase_type": "presentation",
                "role_definition": "0000004 - Statement - Consolidated Statements of Income",
            }
        )
        self.rows["xbrl_relationships"].append(
            {"network_id": network, "target_concept_id": self.concept(concept)}
        )

    def label(self, concept_id: str, text: str) -> None:
        self.rows["xbrl_labels"].append(
            {
                "concept_id": concept_id,
                "role_uri": "http://www.xbrl.org/2003/role/label",
                "language": "en-US",
                "label_text": text,
            }
        )

    def run(self) -> None:
        for name, columns in SCHEMAS.items():
            schema = pa.schema(list(columns.items()))
            rows = [{c: row.get(c) for c in columns} for row in self.rows[name]]
            self.con.register(f"{name}_rows", pa.Table.from_pylist(rows, schema=schema))
            self.con.execute(f"CREATE TABLE {name} AS SELECT * FROM {name}_rows")
        register_rules(self.con, load_rules())
        run_steps(self.con)

    def query(self, sql: str) -> list[tuple[Any, ...]]:
        return self.con.execute(sql).fetchall()


@pytest.fixture
def world() -> Iterator[World]:
    w = World()
    yield w
    w.con.close()


FY24 = (date(2024, 1, 1), date(2024, 12, 31))
FY25 = (date(2025, 1, 1), date(2025, 12, 31))


def test_member_renames_merge_into_one_member(world: World) -> None:
    old = world.filing("1", "10-K", date(2023, 2, 1))
    new = world.filing("1", "10-K", date(2025, 2, 1))
    world.member(old, (SEGMENT, "GoogleCloudMember", ext("1")), FY24)
    world.member(new, (SEGMENT, "GoogleCloudSegmentMember", ext("1")), FY24)
    world.label(
        world.concept("GoogleCloudSegmentMember", ext("1")), "Google Cloud [Member]"
    )
    world.run()

    assert world.query(
        "SELECT member_id, cik, display_name, local_names FROM members"
    ) == [
        (
            "1:Segment:googlecloud",
            "1",
            "Google Cloud",
            ["GoogleCloudMember", "GoogleCloudSegmentMember"],
        )
    ]
    assert world.query("SELECT cik, member_id, filings FROM company_members") == [
        ("1", "1:Segment:googlecloud", 2)
    ]


def test_member_name_normalization(world: World) -> None:
    filing = world.filing("1", "10-K", date(2025, 2, 1))
    for member in (
        "MembershipMember",
        "ZyngaMember",
        "ZyngaIncMember",
        "ViperLPMember",
    ):
        world.member(filing, (PRODUCT, member, ext("1")), FY24)
    world.run()

    assert world.query("SELECT member_id FROM members ORDER BY 1") == [
        ("1:Product:membership",),
        ("1:Product:viperlp",),
        ("1:Product:zynga",),
    ]


def test_member_ids_are_company_scoped_except_standard_geography(world: World) -> None:
    for cik in ("1", "2"):
        filing = world.filing(cik, "10-K", date(2025, 2, 1))
        world.member(filing, (SEGMENT, "CloudMember", ext(cik)), FY24)
        world.member(filing, (GEOGRAPHY, "US", COUNTRY), FY24)
    world.run()

    assert world.query("SELECT member_id, cik FROM members ORDER BY member_id") == [
        ("1:Segment:cloud", "1"),
        ("2:Segment:cloud", "2"),
        ("geo:country:US", None),
    ]
    assert world.query(
        "SELECT cik FROM company_members WHERE member_id = 'geo:country:US' ORDER BY cik"
    ) == [("1",), ("2",)]


def test_geography_vocabulary_is_part_of_the_key(world: World) -> None:
    filing = world.filing("1", "10-K", date(2025, 2, 1))
    world.member(filing, (GEOGRAPHY, "CA", COUNTRY), FY24)
    world.member(filing, (GEOGRAPHY, "CA", STPR), FY24)
    world.run()

    assert world.query(
        "SELECT member_id, vocabulary, display_name FROM members ORDER BY member_id"
    ) == [
        ("geo:country:CA", "country", "Canada"),
        ("geo:stpr:CA", "stpr", "California"),
    ]


def test_member_roles(world: World) -> None:
    filing = world.filing("1", "10-K", date(2025, 2, 1))
    for dim in (
        (SEGMENT, "AllOtherSegmentsMember", US_GAAP),
        (CUSTOMER, "CustomerOneMember", ext("1")),
        (CUSTOMER, "CommercialMember", ext("1")),
        (CUSTOMER, "WalmartIncMember", ext("1")),
        (CUSTOMER, "WalmartRetailMember", ext("1")),
        (CUSTOMER, "ThirdLargestTenantMember", ext("1")),
        (PRODUCT, "ProductMember", US_GAAP),
        (SEGMENT, "ConsolidatedEdisonDevelopmentMember", ext("1")),
        (SEGMENT, "ConsolidatedTotalMember", ext("1")),
        (GEOGRAPHY, "NonUsMember", US_GAAP),
    ):
        world.member(filing, dim, FY24)
    world.run()

    assert dict(world.query("SELECT local_names[1], role FROM members")) == {
        "AllOtherSegmentsMember": "aggregate",
        "CustomerOneMember": "anonymous",
        "CommercialMember": "class",
        "WalmartIncMember": "entity",
        "WalmartRetailMember": "entity",
        "ThirdLargestTenantMember": "anonymous",
        "ProductMember": "class",
        "ConsolidatedEdisonDevelopmentMember": "entity",
        "ConsolidatedTotalMember": "aggregate",
        "NonUsMember": "aggregate",
    }


def test_value_contexts_one_key_axis_or_operating_segments(world: World) -> None:
    filing = world.filing("1", "10-K", date(2025, 2, 1))
    segment = (SEGMENT, "CloudMember", ext("1"))
    alone = world.fact(filing, "Revenues", "10", FY24, segment)
    operating = world.fact(
        filing,
        "Revenues",
        "11",
        FY24,
        segment,
        ("ConsolidationItemsAxis", "OperatingSegmentsMember", US_GAAP),
    )
    world.fact(
        filing, "Revenues", "12", FY24, segment, (PRODUCT, "ProductMember", US_GAAP)
    )
    world.fact(
        filing,
        "Revenues",
        "13",
        FY24,
        segment,
        ("StatementEquityComponentsAxis", "RetainedEarningsMember", US_GAAP),
    )
    world.run()

    assert sorted(
        world.query(
            "SELECT fact_id, context_rank FROM metric_facts WHERE member_id = '1:Segment:cloud'"
        )
    ) == [(alone, 0), (operating, 1)]
    assert world.query("SELECT count(*) FROM metric_facts WHERE member_id IS NULL") == [
        (0,)
    ]


def test_fiscal_calendar_from_dei(world: World) -> None:
    for cik, period_end, fy in (
        ("1", date(2025, 12, 31), 2025),  # December year
        ("2", date(2025, 9, 27), 2025),  # Apple: late September
        ("3", date(2025, 1, 26), 2025),  # NVIDIA: FY2025 ends in January 2025
        ("4", date(2023, 1, 1), 2022),  # 52/53 weeks: FY2022 ends 2023-01-01
        ("5", date(2025, 2, 1), 2024),  # retail: FY2024 ends in February 2025
    ):
        filing = world.filing(cik, "10-K", date(period_end.year + 1, 3, 1))
        world.dei(filing, fy, "FY", period_end)
    # A mislabelled 10-K loses to the 10-Qs (CrowdStrike: FY2023 ends 2023-01).
    world.dei(
        world.filing("6", "10-K", date(2023, 3, 1)), 2022, "FY", date(2023, 1, 31)
    )
    for month, fp in ((4, "Q1"), (7, "Q2"), (10, "Q3")):
        filing = world.filing("6", "10-Q", date(2023, month + 1, 28))
        world.dei(filing, 2024, fp, date(2023, month, 30))
    world.run()

    assert world.query(
        "SELECT cik, fye_month, fy_offset FROM calendar ORDER BY cik"
    ) == [
        ("1", 12, 0),
        ("2", 9, 0),
        ("3", 1, 0),
        ("4", 12, 0),
        ("5", 1, -1),
        ("6", 1, 0),
    ]


def test_fiscal_period_labels(world: World) -> None:
    d = date
    # cik -> (DEI fiscal year, DEI period end, [(period, expected label)])
    cases: dict[str, tuple[int, date, list[tuple[Period, tuple[int, str | None]]]]] = {
        "1": (
            2025,
            d(2025, 12, 31),
            [
                (FY25, (2025, "FY")),
                ((d(2025, 1, 1), d(2025, 3, 31)), (2025, "Q1")),
                ((d(2025, 4, 1), d(2025, 6, 30)), (2025, "Q2")),
                ((d(2025, 7, 1), d(2025, 9, 30)), (2025, "Q3")),
                ((d(2025, 10, 1), d(2025, 12, 31)), (2025, "Q4")),
                # Trailing twelve months in a 10-Q: not a fiscal year.
                ((d(2024, 7, 1), d(2025, 6, 30)), (2025, None)),
                (d(2025, 12, 31), (2025, "FY")),
                (d(2025, 6, 30), (2025, "Q2")),
                # No duration ends that day (an acquisition date): no label.
                (d(2025, 12, 20), (2025, None)),
            ],
        ),
        "2": (
            2025,
            d(2025, 9, 27),
            [
                ((d(2024, 9, 29), d(2025, 9, 27)), (2025, "FY")),
                ((d(2024, 9, 29), d(2024, 12, 28)), (2025, "Q1")),
            ],
        ),
        "3": (
            2025,
            d(2025, 1, 26),
            [
                ((d(2024, 1, 29), d(2025, 1, 26)), (2025, "FY")),
                ((d(2025, 1, 27), d(2025, 4, 27)), (2026, "Q1")),
            ],
        ),
        "4": (2022, d(2023, 1, 1), [((d(2022, 1, 3), d(2023, 1, 1)), (2022, "FY"))]),
    }
    expected = {}
    for cik, (fy, period_end, periods) in cases.items():
        filing = world.filing(cik, "10-K", d(period_end.year + 1, 3, 1))
        world.dei(filing, fy, "FY", period_end)
        for period, label in periods:
            if isinstance(period, tuple):
                fact = world.fact(filing, "Revenues", "1", period)
            else:
                fact = world.fact(filing, "Assets", "1", period)
            expected[fact] = label
    world.run()

    actual = world.query(
        "SELECT fact_id, fiscal_year, fiscal_period FROM labeled_facts"
    )
    assert {fact: (fy, fp) for fact, fy, fp in actual} == expected


def test_value_choice(world: World) -> None:
    old = world.filing("1", "10-K", date(2025, 2, 1))
    new = world.filing("1", "10-K", date(2026, 2, 1))
    world.dei(old, 2024, "FY", date(2024, 12, 31))
    world.dei(new, 2025, "FY", date(2025, 12, 31))
    world.fact(old, "Revenues", "100", FY24)
    world.fact(new, "Revenues", "110", FY24)  # restated
    world.fact(new, "RevenueFromContractWithCustomerExcludingAssessedTax", "400", FY25)
    world.fact(new, "Revenues", "500", FY25)
    world.fact(new, "Revenues", "999", FY25, unit="EUR", decimals="INF")
    world.fact(new, "NetIncomeLoss", "1000000", FY25, decimals="-6")
    world.fact(new, "NetIncomeLoss", "1234567", FY25, decimals="INF")
    world.fact(new, "NetIncomeLoss", "1235000", FY25, decimals="-3")
    world.fact(old, "NetIncomeLoss", "700", FY24)
    world.fact(new, "ProfitLoss", "777", FY24)  # later fallback concept loses
    world.run()

    rows = world.query(
        """SELECT metric, fiscal_year, value, value_first_reported, concept, filings,
                  source_filing_id
           FROM metric_values WHERE member_id IS NULL ORDER BY metric, fiscal_year"""
    )
    assert rows == [
        ("net_income", 2024, 700.0, 700.0, "NetIncomeLoss", 2, old),
        ("net_income", 2025, 1234567.0, 1234567.0, "NetIncomeLoss", 1, new),
        ("revenue", 2024, 110.0, 100.0, "Revenues", 2, new),
        ("revenue", 2025, 500.0, 500.0, "Revenues", 1, new),
    ]
    gold = gold_tables(world.con)  # every column fits its Gold schema
    assert gold["metric_values"].num_rows == 4


def test_statement_concept_beats_notes_only_concept(world: World) -> None:
    filing = world.filing("1", "10-K", date(2025, 2, 1))
    world.dei(filing, 2024, "FY", date(2024, 12, 31))
    world.fact(filing, "Revenues", "2", FY24)  # a part tagged without its axis
    world.fact(
        filing, "RevenueFromContractWithCustomerExcludingAssessedTax", "20", FY24
    )
    world.on_statement(filing, "RevenueFromContractWithCustomerExcludingAssessedTax")
    world.run()

    assert world.query("SELECT value, concept FROM metric_values") == [
        (20.0, "RevenueFromContractWithCustomerExcludingAssessedTax")
    ]


def test_filing_events_are_8k_items_without_9_01(world: World) -> None:
    eight_k = world.filing("1", "8-K", date(2025, 3, 1))
    ten_k = world.filing("1", "10-K", date(2025, 2, 1))
    world.rows["sections"] += [
        {"filing_id": eight_k, "section_kind": "root", "section_code": None},
        {"filing_id": eight_k, "section_kind": "item", "section_code": "ITEM 5.02"},
        {"filing_id": eight_k, "section_kind": "item", "section_code": "ITEM 9.01"},
        {"filing_id": ten_k, "section_kind": "item", "section_code": "ITEM 1A"},
    ]
    world.run()

    assert world.query("SELECT filing_id, cik, item FROM filing_events") == [
        (eight_k, "1", "5.02")
    ]


def test_filing_references_link_corpus_filings(world: World) -> None:
    target = world.filing("1", "10-K", date(2024, 2, 1))
    source = world.filing("1", "10-K", date(2025, 2, 1))

    def href(accession: str) -> str:
        folder = accession.replace("-", "")
        return f"https://www.sec.gov/Archives/edgar/data/1/{folder}/ex10.htm"

    for ordinal, (number, accession) in enumerate(
        (
            ("10.1", target),
            ("10.2", source),  # self-reference
            ("10.3", "0000000009-20-000001"),  # not in the corpus
        ),
        start=1,
    ):
        world.rows["exhibits"].append(
            {
                "filing_id": source,
                "exhibit_ordinal": ordinal,
                "exhibit_number": number,
                "description": f"Agreement {number}",
                "href": href(accession),
            }
        )
    world.run()

    assert world.query(
        "SELECT filing_id, target_filing_id, exhibit_number, description FROM filing_references"
    ) == [(source, target, "10.1", "Agreement 10.1")]


def test_co_registrant_becomes_company_outside_universe(world: World) -> None:
    filed = date(2025, 2, 1)
    world.filing("1", "10-K", filed, co_registrants=("2",))
    world.run()

    assert world.query("SELECT * FROM co_registrants") == [("1", "2", 1, filed, filed)]
    assert world.query("SELECT cik, is_universe FROM companies ORDER BY cik") == [
        ("1", True),
        ("2", False),
    ]


def test_auditor_and_exchanges_from_dei(world: World) -> None:
    old = world.filing("1", "10-K", date(2024, 2, 1))
    new = world.filing("1", "10-K", date(2025, 2, 1))
    other = world.filing("2", "10-K", date(2025, 2, 1))
    no_id = world.filing("3", "10-K", date(2025, 2, 1))
    eight_k = world.filing("1", "8-K", date(2025, 6, 1))
    for filing, firm_id, name, year in (
        (old, "42", "ERNST & YOUNG LLP", FY24),
        (new, "042", "Ernst &  Young LLP", FY25),
        (other, "42", "Ernst & Young LLP", FY25),
        (no_id, None, "Small Firm, P.C.", FY25),
    ):
        context = world.context(filing, year)
        for local, value in (("AuditorFirmId", firm_id), ("AuditorName", name)):
            if value is not None:
                world.fact(filing, local, value, context=context, namespace=DEI)
        world.fact(filing, "AuditorLocation", "Seattle", context=context, namespace=DEI)
    # A code Arelle normalized, raw names it left alone (ixt-sec), junk.
    for filing, normalized, raw in (
        (new, "NYSE", "New York Stock Exchange"),
        (eight_k, None, "The Nasdaq Stock Market LLC"),
        (eight_k, None, "Nasdaq Global Select Market"),
        (eight_k, None, "N/A"),
    ):
        world.fact(
            filing,
            "SecurityExchangeName",
            normalized,  # type: ignore[arg-type]
            date(2025, 5, 30),
            namespace=DEI,
            raw=raw,
        )
    world.run()

    assert world.query(
        "SELECT member_id, cik, label, axis, vocabulary, display_name, role, local_names"
        " FROM members ORDER BY member_id"
    ) == [
        (
            "auditor:name:smallfirmpc",
            None,
            "Auditor",
            "AuditorName",
            "dei",
            "Small Firm, P.C.",
            "entity",
            ["Small Firm, P.C."],
        ),
        (
            "auditor:pcaob:42",
            None,
            "Auditor",
            "AuditorFirmId",
            "dei",
            "Ernst & Young LLP",
            "entity",
            ["ERNST & YOUNG LLP", "Ernst & Young LLP"],
        ),
        (
            "exchange:NASDAQ",
            None,
            "Exchange",
            "SecurityExchangeName",
            "dei",
            "Nasdaq Stock Market",
            "entity",
            ["Nasdaq Global Select Market", "The Nasdaq Stock Market LLC"],
        ),
        (
            "exchange:NYSE",
            None,
            "Exchange",
            "SecurityExchangeName",
            "dei",
            "New York Stock Exchange",
            "entity",
            ["New York Stock Exchange"],
        ),
    ]
    assert world.query(
        "SELECT cik, member_id, edge, first_period_end, last_period_end, filings"
        " FROM company_members ORDER BY cik, member_id"
    ) == [
        ("1", "auditor:pcaob:42", "AUDITED_BY", FY24[1], FY25[1], 2),
        ("1", "exchange:NASDAQ", "LISTED_ON", date(2025, 5, 30), date(2025, 5, 30), 1),
        ("1", "exchange:NYSE", "LISTED_ON", date(2025, 5, 30), date(2025, 5, 30), 1),
        ("2", "auditor:pcaob:42", "AUDITED_BY", FY25[1], FY25[1], 1),
        ("3", "auditor:name:smallfirmpc", "AUDITED_BY", FY25[1], FY25[1], 1),
    ]
    gold = gold_tables(world.con)  # every column fits its Gold schema
    assert gold["members"].num_rows == 4


def test_several_auditors_pair_by_context_then_order(world: World) -> None:
    by_context = world.filing("1", "10-K", date(2025, 2, 1))
    by_order = world.filing("2", "10-K", date(2025, 2, 1))
    unpaired = world.filing("3", "10-K", date(2025, 2, 1))
    # One context per firm (co-registrants), IDs listed before names.
    first, second = world.context(by_context, FY24), world.context(by_context, FY24)
    for context, local, value in (
        (first, "AuditorFirmId", "238"),
        (second, "AuditorFirmId", "42"),
        (first, "AuditorName", "PricewaterhouseCoopers LLP"),
        (second, "AuditorName", "Ernst & Young LLP"),
    ):
        world.fact(by_context, local, value, context=context, namespace=DEI)
    context = world.context(by_order, FY24)
    for local, value in (
        ("AuditorName", "Deloitte & Touche LLP"),
        ("AuditorFirmId", "34"),
        ("AuditorName", "DELOITTE & TOUCHE LLP"),  # same firm, other case
        ("AuditorName", "KPMG LLP"),
        ("AuditorFirmId", "185"),
    ):
        world.fact(by_order, local, value, context=context, namespace=DEI)
    context = world.context(unpaired, FY24)
    for local, value in (
        ("AuditorFirmId", "34"),
        ("AuditorFirmId", "185"),
        ("AuditorName", "KPMG LLP"),
    ):
        world.fact(unpaired, local, value, context=context, namespace=DEI)
    world.run()

    assert world.query(
        "SELECT cik, member_id, display_name FROM dei_parties ORDER BY cik, member_id"
    ) == [
        ("1", "auditor:pcaob:238", "PricewaterhouseCoopers LLP"),
        ("1", "auditor:pcaob:42", "Ernst & Young LLP"),
        ("2", "auditor:pcaob:185", "KPMG LLP"),
        ("2", "auditor:pcaob:34", "Deloitte & Touche LLP"),
        ("3", "auditor:pcaob:185", None),
        ("3", "auditor:pcaob:34", None),
    ]


def test_auditor_without_id_takes_the_id_paired_with_its_name(world: World) -> None:
    for cik, firm_id, name in (
        ("1", "34", "Deloitte & Touche LLP"),
        ("2", None, "DELOITTE & TOUCHE LLP"),
        ("3", None, "Small Firm LLP"),
    ):
        filing = world.filing(cik, "10-K", date(2025, 2, 1))
        context = world.context(filing, FY24)
        if firm_id is not None:
            world.fact(filing, "AuditorFirmId", firm_id, context=context, namespace=DEI)
        world.fact(filing, "AuditorName", name, context=context, namespace=DEI)
    world.run()

    assert world.query("SELECT cik, member_id FROM company_members ORDER BY cik") == [
        ("1", "auditor:pcaob:34"),
        ("2", "auditor:pcaob:34"),
        ("3", "auditor:name:smallfirmllp"),
    ]
