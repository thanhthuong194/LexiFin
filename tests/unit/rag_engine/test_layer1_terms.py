from __future__ import annotations

import csv
import re
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pytest

from src.data_pipeline.pipelines.graph_rag.layer1 import _MACROS
from src.data_pipeline.storage.iceberg import open_gold_catalog_read_only
from src.rag_engine.layer1_terms import (
    ALIASES_PATH,
    EVENT_ITEMS,
    FISCAL_LABEL,
    LABEL_SHIFT_DAYS,
    covers,
    fiscal_label,
    fiscal_text,
    fiscal_window,
    fy_period_end,
    item_code,
    load_aliases,
)
from tests.layer1_support import write_layer1_gold

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
d = date


def test_fiscal_label_cases_of_layer1() -> None:
    # The period ends of test_layer1.py::test_fiscal_period_labels.
    assert fiscal_label(d(2025, 12, 31), 12, 0) == (2025, "FY")
    assert fiscal_label(d(2025, 3, 31), 12, 0) == (2025, "Q1")
    assert fiscal_label(d(2025, 6, 30), 12, 0) == (2025, "Q2")
    assert fiscal_label(d(2025, 9, 30), 12, 0) == (2025, "Q3")
    assert fiscal_label(d(2025, 9, 27), 9, 0) == (2025, "FY")  # Apple
    assert fiscal_label(d(2024, 12, 28), 9, 0) == (2025, "Q1")
    assert fiscal_label(d(2025, 1, 26), 1, 0) == (2025, "FY")  # NVIDIA
    assert fiscal_label(d(2025, 4, 27), 1, 0) == (2026, "Q1")
    assert fiscal_label(d(2023, 1, 1), 12, 0) == (2022, "FY")  # 53-week year
    assert fiscal_label(d(2025, 2, 2), 1, -1) == (2024, "FY")  # Home Depot-like


def test_fiscal_label_equals_the_layer1_macros() -> None:
    con = duckdb.connect()
    con.execute(_MACROS)
    days = [d(2023, 12, 20) + timedelta(days=n) for n in range(0, 800, 3)]
    rows = con.execute(
        """
        SELECT d, m, o, fiscal_year(d, m, o), fiscal_quarter(d, m)
        FROM unnest(?::DATE[]) AS t(d), range(1, 13) AS r(m), range(-1, 2) AS s(o)
        """,
        [days],
    ).fetchall()
    assert len(rows) == len(days) * 36
    for day, month, offset, year, quarter in rows:
        assert fiscal_label(day, month, offset) == (
            year,
            "FY" if quarter == 0 else f"Q{quarter}",
        )


def test_fiscal_text_and_pattern() -> None:
    assert fiscal_text(2025, "FY") == "FY2025"
    assert fiscal_text(2025, "Q2") == "FY2025 Q2"
    assert FISCAL_LABEL.match("FY2025 Q3")
    assert not FISCAL_LABEL.match("FY2025 Q4")


def test_fiscal_window_holds_the_labelled_period_ends() -> None:
    nvidia = fiscal_window(1, 0, 2025, "FY", LABEL_SHIFT_DAYS)
    assert (nvidia.start, nvidia.end) == (d(2024, 2, 16), d(2025, 2, 15))
    q1 = fiscal_window(1, 0, 2025, "Q1", LABEL_SHIFT_DAYS)
    assert q1.start <= d(2024, 4, 28) <= q1.end
    home_depot = fiscal_window(1, -1, 2024, "FY", 0)
    assert home_depot.end == d(2025, 1, 31)
    apple_q1 = fiscal_window(9, 0, 2025, "Q1", 0)
    assert (apple_q1.start, apple_q1.end) == (d(2024, 10, 1), d(2024, 12, 31))
    for month in range(1, 13):
        for offset in (-1, 0, 1):
            year = fiscal_window(month, offset, 2025, "FY", LABEL_SHIFT_DAYS)
            for day, inside in (
                (year.start, True),
                (year.end, True),
                (year.start - timedelta(days=1), False),
                (year.end + timedelta(days=1), False),
            ):
                assert (fiscal_label(day, month, offset)[0] == 2025) is inside
            for period in ("FY", "Q1", "Q2", "Q3"):
                span = fiscal_window(month, offset, 2025, period, LABEL_SHIFT_DAYS)
                # Period ends of 52/53-week calendars fall a few days off.
                for shift in (-6, 0, 6):
                    end = span.end - timedelta(days=LABEL_SHIFT_DAYS + shift)
                    assert span.start <= end <= span.end
                    assert fiscal_label(end, month, offset) == (2025, period)


def test_fy_period_end_and_covers() -> None:
    ends = {"total_assets": d(2025, 9, 27), "net_income": d(2025, 9, 28)}
    assert fy_period_end(ends, 9, 0, 2025) == d(2025, 9, 28)
    assert fy_period_end({}, 9, 0, 2025) == d(2025, 9, 30)
    assert covers(d(2022, 9, 24), d(2025, 9, 27), d(2025, 10, 12))
    assert not covers(d(2022, 9, 24), d(2025, 9, 27), d(2025, 10, 13))
    assert covers(d(2022, 9, 24), d(2025, 9, 27), d(2022, 9, 9))
    assert not covers(d(2022, 9, 24), d(2025, 9, 27), d(2022, 9, 8))


def test_item_code() -> None:
    assert item_code("Item 5.2") == "5.02"
    assert item_code("5.02(c)") == "5.02"
    assert item_code("ITEM 2.02.") == "2.02"
    assert item_code("15.021") is None
    assert item_code("Results") is None
    assert all(re.fullmatch(r"\d\.\d{2}", code) for code in EVENT_ITEMS)
    assert all(item_code(code) == code for code in EVENT_ITEMS)


def test_alias_csv_targets_valid() -> None:
    aliases = load_aliases()
    assert aliases and ALIASES_PATH.is_file()
    with (ROOT / "config" / "graph_rag_geo_names.csv").open(encoding="utf-8") as handle:
        geo = {(row["vocabulary"], row["code"]) for row in csv.DictReader(handle)}
    member = re.compile(
        r"^(geo:(country|stpr|srt|us-gaap):|auditor:(pcaob|name):|exchange:)"
    )
    for alias in aliases:
        assert alias.kind in {
            "geographies",
            "auditors",
            "exchanges",
            "products",
            "segments",
        }
        assert alias.alias and alias.target
        if alias.kind in {"geographies", "auditors", "exchanges"}:
            assert member.match(alias.target), alias
        if alias.target.startswith(("geo:country:", "geo:stpr:")):
            _, vocabulary, code = alias.target.split(":")
            assert (vocabulary, code) in geo, alias
    keys = [(a.kind, a.alias.casefold()) for a in aliases]
    assert len(keys) == len(set(keys))


def test_write_layer1_gold(tmp_path: Path) -> None:
    company = {
        "cik": "0000000001",
        "company_name": "ACME CORP",
        "sic": "3571",
        "sic_description": None,
        "state_of_incorporation": "DE",
        "is_universe": True,
        "fiscal_year_end_month": 12,
        "fiscal_year_offset": 0,
    }
    write_layer1_gold(tmp_path, companies=[company])
    write_layer1_gold(tmp_path, companies=[company, company | {"cik": "0000000002"}])
    with open_gold_catalog_read_only(tmp_path) as catalog:
        counts = {
            name: catalog.load_table(f"graph_rag.{name}").scan().to_arrow().num_rows
            for name in ("companies", "members", "filing_events")
        }
    assert counts == {"companies": 2, "members": 0, "filing_events": 0}
    with pytest.raises(ValueError, match="not layer-1 tables"):
        write_layer1_gold(tmp_path, claims=[])
