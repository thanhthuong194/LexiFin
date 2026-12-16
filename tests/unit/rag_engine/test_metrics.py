from __future__ import annotations

import tomllib
from datetime import date
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

from src.data_pipeline.contracts.graph_rag.layer1 import METRIC_VALUES_SCHEMA
from src.data_pipeline.storage.graph_rag.tables import LAYER1_TABLES
from src.data_pipeline.storage.iceberg import open_gold_catalog
from src.rag_engine.retrieval.metrics import (
    MAX_ROWS,
    METRICS,
    METRICS_CORPUS,
    MetricRequest,
    MetricRow,
    MetricTable,
    label_order,
    matches,
    wanted_labels,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
ACME = ("0000000001", "Acme")
NV = ("0000000002", "Nvidia-like")
WK = ("0000000003", "Week-year")


def row(
    cik: str,
    fy: int,
    fp: str,
    start: date | None,
    end: date,
    *,
    value: float = 1000.0,
    metric: str = "revenue",
    first: float | None = None,
    member: str | None = None,
    filing: str = "sec:0000000001-25-000001",
) -> dict[str, Any]:
    return {
        "cik": cik,
        "member_id": member,
        "metric": metric,
        "fiscal_year": fy,
        "fiscal_period": fp,
        "period_start": start,
        "period_end": end,
        "value": value,
        "unit": "USD",
        "concept": "Revenues",
        "value_first_reported": value if first is None else first,
        "filings": 1,
        "source_fact_id": "f",
        "source_filing_id": filing,
    }


def request(
    *companies: tuple[str, str],
    metrics: tuple[str, ...] = ("revenue",),
    years: tuple[int, ...] = (),
    periods: tuple[str, ...] = (),
    calendar: bool = False,
) -> MetricRequest:
    return MetricRequest(companies, metrics, years, periods, calendar)


def body(table: MetricTable, req: MetricRequest) -> list[str]:
    passages, _ = table.passages(req)
    return [line for p in passages for line in p.text.splitlines()[1:]]


def acme_years() -> list[dict[str, Any]]:
    return [
        row(ACME[0], y, "FY", date(y, 1, 1), date(y, 12, 31), value=100.0 * y)
        for y in range(2020, 2025)
    ] + [row(ACME[0], 2024, "Q1", date(2024, 1, 1), date(2024, 3, 31))]


def test_metric_ids_match_layer1_config() -> None:
    config = tomllib.loads((ROOT / "config/graph_rag_layer1.toml").read_text())
    assert list(METRICS) == [m["metric"] for m in config["metrics"]]


def test_fiscal_year_exact_match_and_fy_default() -> None:
    table = MetricTable.from_rows(acme_years())
    assert body(table, request(ACME, years=(2023,))) == [
        "revenue | FY2022 | 2022-01-01 to 2022-12-31 | 202,200 | USD | Revenues",
        "revenue | FY2023 | 2023-01-01 to 2023-12-31 | 202,300 | USD | Revenues",
    ]
    lines = body(table, request(ACME, years=(2024,), periods=("Q1",)))
    assert len(lines) == 1 and lines[0].startswith("revenue | FY2024 Q1 |")


def test_latest_without_years() -> None:
    lines = body(MetricTable.from_rows(acme_years()), request(ACME))
    assert [line.split(" | ")[1] for line in lines] == ["FY2022", "FY2023", "FY2024"]


def test_calendar_year_matches_like_native_search() -> None:
    table = MetricTable.from_rows(
        [
            row(NV[0], 2025, "FY", date(2024, 1, 29), date(2025, 1, 26)),
            row(NV[0], 2024, "FY", date(2023, 1, 30), date(2024, 1, 28)),
            row(WK[0], 2024, "FY", date(2024, 1, 1), date(2025, 1, 4)),
            row(WK[0], 2025, "FY", date(2025, 1, 5), date(2026, 1, 3)),
        ]
    )
    nv = body(table, request(NV, years=(2024,), calendar=True))
    # Calendar 2024 is FY2025 (ends 2025-01-26); FY2024 is the year before.
    assert [line.split(" | ")[1] for line in nv] == ["FY2024", "FY2025"]
    wk = body(table, request(WK, years=(2024,), calendar=True))
    assert [line.split(" | ")[1] for line in wk] == ["FY2024"]


def test_calendar_quarter_takes_instants_with_any_label() -> None:
    rows = [
        row(ACME[0], 2024, "FY", None, date(2024, 12, 31), metric="total_assets"),
        row(ACME[0], 2024, "Q4", date(2024, 10, 1), date(2024, 12, 31)),
        row(ACME[0], 2024, "FY", date(2024, 1, 1), date(2024, 12, 31)),
    ]
    req = request(
        ACME,
        metrics=("revenue", "total_assets"),
        years=(2024,),
        periods=("Q4",),
        calendar=True,
    )
    lines = body(MetricTable.from_rows(rows), req)
    assert [line.split(" | ")[:3] for line in lines] == [
        ["revenue", "FY2024 Q4", "2024-10-01 to 2024-12-31"],
        ["total_assets", "FY2024", "at 2024-12-31"],
    ]


def test_member_rows_ignored_and_missing_lines() -> None:
    rows = [row(ACME[0], 2024, "FY", date(2024, 1, 1), date(2024, 12, 31), member="m")]
    table = MetricTable.from_rows(rows)
    assert body(table, request(ACME, years=(2024,))) == [
        "revenue | FY2024 | – | not in the XBRL metric table | |"
    ]
    assert body(table, request(ACME)) == [
        "revenue | latest | – | not in the XBRL metric table | |"
    ]


def test_truncation_note() -> None:
    req = request(ACME, metrics=tuple(METRICS), years=(2022, 2023))
    passages, notes = MetricTable.from_rows([]).passages(req)
    assert len(passages[0].text.splitlines()) == MAX_ROWS + 1
    assert notes == [f"Acme: XBRL metric lines cut to {MAX_ROWS} of {2 * len(METRICS)}"]
    two = MetricTable.from_rows([]).passages(request(ACME, NV, metrics=req.metrics))
    assert [len(p.text.splitlines()) - 1 for p in two[0]] == [MAX_ROWS // 2] * 2


def test_fiscal_q4_balance_is_the_year_end_instant() -> None:
    rows = [
        row(ACME[0], 2024, "FY", None, date(2024, 12, 31), metric="total_assets"),
        row(ACME[0], 2024, "FY", date(2024, 1, 1), date(2024, 12, 31)),
    ]
    req = request(
        ACME, metrics=("total_assets", "revenue"), years=(2024,), periods=("Q4",)
    )
    assert [
        line.split(" | ")[:3] for line in body(MetricTable.from_rows(rows), req)
    ] == [
        ["total_assets", "FY2024", "at 2024-12-31"],
        ["revenue", "FY2024 Q4", "–"],
    ]


def test_calendar_year_and_quarter_together() -> None:
    rows = [
        row(ACME[0], 2024, "FY", date(2024, 1, 1), date(2024, 12, 31)),
        row(ACME[0], 2024, "Q3", date(2024, 7, 1), date(2024, 9, 30)),
    ]
    req = request(ACME, years=(2024,), periods=("FY", "Q3"), calendar=True)
    labels = [line.split(" | ")[1] for line in body(MetricTable.from_rows(rows), req)]
    assert labels == ["FY2024 Q3", "FY2024"]


def test_first_reported_and_number_format() -> None:
    rows = [
        row(
            ACME[0],
            2024,
            "FY",
            date(2024, 1, 1),
            date(2024, 12, 31),
            value=-570e6,
            first=-5e8,
        ),
        row(
            ACME[0],
            2024,
            "FY",
            date(2024, 1, 1),
            date(2024, 12, 31),
            value=6.43,
            metric="eps_basic",
        ),
    ]
    req = request(ACME, metrics=("revenue", "eps_basic"), years=(2024,))
    values = [line.split(" | ")[3] for line in body(MetricTable.from_rows(rows), req)]
    assert values == ["-570,000,000 (first reported -500,000,000)", "6.43"]


def test_passage_fields() -> None:
    rows = [
        *acme_years(),
        row(
            NV[0],
            2024,
            "FY",
            date(2023, 1, 30),
            date(2024, 1, 28),
            filing="sec:0001045810-24-000029",
        ),
    ]
    passages, notes = MetricTable.from_rows(rows).passages(
        request(NV, ACME, years=(2024,))
    )
    assert notes == [] and [p.company_name for p in passages] == ["Nvidia-like", "Acme"]
    nv = passages[0]
    assert (nv.chunk_ids, nv.hit_chunk_ids, nv.corpus, nv.form) == (
        (),
        (),
        "xbrl_metrics",
        "XBRL",
    )
    assert nv.sec_url == "https://www.sec.gov/Archives/edgar/data/2/000104581024000029/"
    assert nv.text.splitlines()[0].startswith("metric | fiscal period")
    assert nv.tokens == len(nv.text) // 4 and nv.fiscal_year is None


def test_from_gold(tmp_path: Path) -> None:
    spec = next(t.spec for t in LAYER1_TABLES if t.name == "metric_values")
    rows = acme_years() + [
        row(ACME[0], 2019, "FY", None, date(2019, 12, 31), member="m")
    ]
    with open_gold_catalog(tmp_path) as catalog:
        table, _ = spec.open(catalog, tmp_path)
        table.append(pa.Table.from_pylist(rows, schema=METRIC_VALUES_SCHEMA))
    lines = body(MetricTable.from_gold(tmp_path), request(ACME, years=(2019, 2024)))
    assert [line.split(" | ")[1] for line in lines] == ["FY2023", "FY2024", "FY2019"]
    assert "FY2019 | –" in lines[2]


def test_from_gold_missing_catalog(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        MetricTable.from_gold(tmp_path)


def test_asked_periods_bring_the_year_before_without_missing_lines() -> None:
    rows = [
        row(ACME[0], 2025, "Q1", date(2025, 1, 1), date(2025, 3, 31), value=90.0),
        row(ACME[0], 2026, "Q1", date(2026, 1, 1), date(2026, 3, 31), value=99.0),
    ]
    table = MetricTable.from_rows(rows)
    lines = body(table, request(ACME, years=(2026,), periods=("Q1",)))
    assert [line.split(" | ")[1] for line in lines] == ["FY2025 Q1", "FY2026 Q1"]
    lines = body(table, request(ACME, years=(2025, 2024), periods=("Q1",)))
    assert [line.split(" | ")[1] for line in lines] == ["FY2025 Q1", "FY2024 Q1"]


def test_wanted_labels_and_matches() -> None:
    assert wanted_labels((2024,), (), calendar=False) == ["FY2024"]
    assert wanted_labels((2024, 2025), ("Q1", "FY"), calendar=True) == [
        "CY2024 Q1",
        "CY2024",
        "CY2025 Q1",
        "CY2025",
    ]
    assert max(["FY2025 Q3", "FY2025", "FY2024"], key=label_order) == "FY2025"
    nv = MetricRow(
        2025, "FY", date(2024, 1, 29), date(2025, 1, 26), 1.0, "USD", "c", 1.0, "f"
    )
    assert matches(nv, "FY2025") and matches(nv, "CY2024") and not matches(nv, "CY2025")
    assert METRICS_CORPUS == "xbrl_metrics"


def test_value_picks_latest_asked_label_and_newest_fy() -> None:
    table = MetricTable.from_rows(
        [
            *acme_years(),
            row(NV[0], 2025, "FY", date(2024, 1, 29), date(2025, 1, 26), value=7.0),
        ]
    )
    got = table.value(ACME[0], "revenue", (2022, 2023), (), calendar=False)
    assert got is not None and (got.fiscal_year, got.value) == (2023, 202_300)
    got = table.value(ACME[0], "revenue", (2024,), ("FY", "Q1"), calendar=False)
    assert got is not None and got.fiscal_period == "FY"  # FY ends after Q1
    got = table.value(ACME[0], "revenue", (), (), calendar=False)
    assert got is not None and got.fiscal_year == 2024
    got = table.value(ACME[0], "revenue", (), ("Q1",), calendar=False)
    assert got is not None and got.fiscal_period == "Q1"
    assert table.value(ACME[0], "revenue", (2030,), (), calendar=False) is None
    assert table.value(ACME[0], "net_income", (), (), calendar=False) is None
    got = table.value(NV[0], "revenue", (2024,), (), calendar=True)
    assert got is not None and got.fiscal_year == 2025  # calendar 2024 = FY2025
