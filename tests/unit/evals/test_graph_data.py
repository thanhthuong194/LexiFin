from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

from src.evals import graph_data
from src.evals.graph_data import (
    AUDITOR_SHORT,
    EIGHT_K_ITEMS,
    GEO_ALIASES,
    GEO_VI,
    MemberRow,
    clean_name,
    company_directory,
    fy_source_filing,
    member_names,
    name_key,
    newest_fy,
    read_graph_tables,
    usable_member,
)
from src.rag_engine.layer1_terms import EVENT_ITEMS
from tests.unit.evals.graph_world import (
    S1,
    U1,
    U6,
    W1,
    W2,
    W3,
    world_bronze,
    world_gold,
    world_tables,
)

pytestmark = pytest.mark.unit


def test_read_graph_tables_from_tmp_gold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gold = world_gold(tmp_path)
    seen: list[tuple[str, ...]] = []
    scan = graph_data.scan_batches

    def recording(table: Any, columns: Sequence[str]) -> Iterator[pa.RecordBatch]:
        seen.append(tuple(columns))
        return scan(table, columns)

    monkeypatch.setattr(graph_data, "scan_batches", recording)
    tables = read_graph_tables(gold)
    expected = world_tables()
    assert tables.companies == expected.companies
    assert tables.members == expected.members
    assert sorted(tables.edges) == sorted(expected.edges)
    assert tables.metrics == expected.metrics
    assert sorted(tables.events) == sorted(expected.events)
    assert sorted(seen) == sorted(graph_data.GRAPH_COLUMNS.values())
    read = {column for columns in seen for column in columns}
    assert not read & {"state_of_incorporation", "source_fact_id", "filings_count"}


def test_directory_sector_from_ivv_then_sic_and_universe_only(tmp_path: Path) -> None:
    tables = world_tables()
    directory = company_directory(tables, world_bronze(tmp_path))
    assert "0000000107" not in directory.refs  # co-registrant
    assert len(directory.refs) == 14
    assert directory.refs[U1].sector == "Utilities"
    assert directory.refs[U1].tickers == ("APW",)
    assert directory.refs[W3].sector == "Information Technology"  # SIC 7372
    assert directory.refs[U6].sector == "Utilities"  # no profile: SIC 4911
    assert U6 not in directory.deciles
    assert directory.display[U1] == "Alpha Power"


def _member(name: str, label: str = "Product", role: str = "entity") -> MemberRow:
    return MemberRow("m", "c", label, "axis", "extension", name, role, ())


def test_usable_member_filters() -> None:
    company = world_tables().companies[W2]
    assert usable_member(_member("Analytics"), company)
    assert not usable_member(_member("John Smith", "Person"), company)
    assert not usable_member(_member("Customer A", "Customer", "anonymous"), company)
    assert not usable_member(_member("Office Three Six Five"), company)
    assert not usable_member(_member("All Other"), company)
    assert not usable_member(_member("Products"), company)
    assert not usable_member(_member("Matrix Cloud"), company)  # the company
    assert not usable_member(_member("Analytics", role="class"), company)
    assert not usable_member(_member("One Two Three Four Five Six Seven"), company)
    assert not usable_member(_member("AB"), company)


def test_clean_name_and_name_key() -> None:
    assert name_key("Linked In Corporation") == name_key("LinkedIn") == "linkedin"
    assert clean_name("Google Cloud Segment") == "Google Cloud"
    assert clean_name("Segment") == "Segment"
    assert (
        clean_name("Boardwalk Pipeline Partners, LP") == "Boardwalk Pipeline Partners"
    )
    member = MemberRow(
        "m",
        "c",
        "Segment",
        "axis",
        "extension",
        "Greater China Segment",
        "entity",
        ("GreaterChinaSegmentMember", "GreaterChinaMember"),
    )
    assert member_names(member) == ("Greater China Segment",)  # one key


def test_fy_source_filing_and_newest_fy() -> None:
    tables = world_tables()
    assert fy_source_filing(tables, W1, 2023) == f"sec:{W1}-2025"
    assert fy_source_filing(tables, W1, 2025) == f"sec:{W1}-2025"
    assert fy_source_filing(tables, W1, 2030) is None
    assert newest_fy(tables, U1) == 2025
    assert newest_fy(tables, S1) == 2026
    assert newest_fy(tables, "0000000999") is None


def test_aliases_derived_from_the_csv() -> None:
    assert GEO_ALIASES["GB"][0] == "UK"
    assert "Mainland China" in GEO_ALIASES["CN"]
    assert AUDITOR_SHORT["auditor:pcaob:42"] == ("EY", "Ernst & Young")
    assert "Nhật Bản" in GEO_VI["JP"]
    assert "Anh" not in GEO_VI["GB"]  # short names only in safe phrases (R22)
    assert set(EIGHT_K_ITEMS) == set(EVENT_ITEMS) - {"9.01"}
