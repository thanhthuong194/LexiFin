"""Exact company-total values from Gold `graph_rag.metric_values` as passages.

When a question asks for financial metrics of named companies, the rows the
request selects become one passage per company, placed before text passages.
Period rules: fiscal labels match `fiscal_year`/`fiscal_period`; calendar
ones match the period end as native search does (`search.calendar_period`:
NVIDIA's FY2025, ended 2025-01-26, is calendar 2024); without years, the
`LATEST` newest rows per company and metric. Asked periods also bring the
same periods a year earlier. A fiscal Q4 balance is the
year-end (`FY`) instant: layer 1 labels it so.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, NamedTuple

import pyarrow.compute as pc

from src.data_pipeline.storage.iceberg import open_gold_catalog_read_only, scan_batches
from src.rag_engine.retrieval.expand import Passage
from src.rag_engine.retrieval.search import PeriodAsk, calendar_period

METRICS: Mapping[str, str] = {
    "revenue": "Total revenue",
    "cost_of_revenue": "Cost of revenue / cost of goods and services sold",
    "gross_profit": "Gross profit",
    "operating_income": "Operating income (loss)",
    "pretax_income": "Income (loss) before income taxes",
    "income_tax": "Income tax expense (benefit)",
    "net_income": "Net income (loss)",
    "eps_basic": "Basic earnings per share",
    "eps_diluted": "Diluted earnings per share",
    "rd_expense": "Research and development expense",
    "sga_expense": "Selling, general and administrative expense",
    "operating_expenses": "Total operating expenses",
    "interest_expense": "Interest expense",
    "depreciation_amortization": "Depreciation and amortization",
    "share_based_compensation": "Share-based compensation",
    "operating_cash_flow": "Net cash from operating activities",
    "capex": "Capital expenditures (purchases of property, plant and equipment)",
    "buybacks": "Repurchases of common stock",
    "dividends_paid": "Dividends paid",
    "dividends_per_share": "Dividends declared or paid per common share",
    "diluted_shares": "Weighted average diluted shares outstanding",
    "net_interest_income": "Net interest income (banks)",
    "premiums_earned": "Net premiums earned (insurers)",
    "total_assets": "Total assets",
    "current_assets": "Total current assets",
    "accounts_receivable": "Accounts receivable, net (current)",
    "inventory": "Inventory, net",
    "total_liabilities": "Total liabilities",
    "current_liabilities": "Total current liabilities",
    "equity": "Stockholders' equity",
    "cash": "Cash and cash equivalents",
    "long_term_debt": "Long-term debt",
    "goodwill": "Goodwill",
    "deposits": "Deposits (banks)",
    "shares_outstanding": "Common shares outstanding",
}
MAX_ROWS = 60
LATEST = 3
TABLE = "graph_rag.metric_values"
HEADER = "metric | fiscal period | period | value | unit | concept"
QUARTERS = ("Q1", "Q2", "Q3", "Q4")


@dataclass(frozen=True)
class MetricRequest:
    companies: tuple[tuple[str, str], ...]  # (cik, company_name), in question order
    metrics: tuple[str, ...]  # ids from METRICS, in question order
    fiscal_years: tuple[int, ...]
    fiscal_periods: tuple[str, ...]  # FY, Q1..Q4
    calendar: bool  # years/quarters are calendar ones (match by period end)


class _Row(NamedTuple):
    fiscal_year: int
    fiscal_period: str
    period_start: date | None
    period_end: date
    value: float
    unit: str
    concept: str
    value_first_reported: float
    source_filing_id: str


def _number(value: float) -> str:
    return f"{int(value):,}" if value.is_integer() else f"{value:,}"


def _line(metric: str, row: _Row) -> str:
    label = f"FY{row.fiscal_year}" + (
        f" {row.fiscal_period}" if row.fiscal_period != "FY" else ""
    )
    period = (
        f"{row.period_start} to {row.period_end}"
        if row.period_start
        else f"at {row.period_end}"
    )
    value = _number(row.value)
    if row.value_first_reported != row.value:
        value += f" (first reported {_number(row.value_first_reported)})"
    return f"{metric} | {label} | {period} | {value} | {row.unit} | {row.concept}"


def _missing(metric: str, label: str) -> str:
    return f"{metric} | {label} | – | not in the XBRL metric table | |"


def _wanted(request: MetricRequest, years: Iterable[int]) -> list[str]:
    """Period labels of `years`; each label's rows are picked by `_matches`."""

    prefix = "CY" if request.calendar else "FY"
    return [
        f"{prefix}{year}" + ("" if period == "FY" else f" {period}")
        for year in years
        for period in request.fiscal_periods or ("FY",)
    ]


def _matches(row: _Row, label: str) -> bool:
    year, _, period = label[2:].partition(" ")
    if label.startswith("FY"):
        if row.fiscal_year != int(year):
            return False
        year_end = period == "Q4" and row.period_start is None
        return row.fiscal_period == ("FY" if year_end else period or "FY")
    window = calendar_period(PeriodAsk(int(year), period or "FY", calendar=True))
    if not window.start <= row.period_end <= window.end:
        return False
    if not period:
        return row.fiscal_period == "FY"
    return row.fiscal_period in QUARTERS or row.period_start is None


class MetricTable:
    """Company-total metric values held in memory, by (cik, metric)."""

    def __init__(self, rows: dict[tuple[str, str], list[_Row]]) -> None:
        self._rows = rows

    @classmethod
    def from_rows(cls, rows: Iterable[Mapping[str, Any]]) -> MetricTable:
        grouped: dict[tuple[str, str], list[_Row]] = defaultdict(list)
        for row in rows:
            if row.get("member_id") is None:
                grouped[row["cik"], row["metric"]].append(
                    _Row(*(row[name] for name in _Row._fields))
                )
        for values in grouped.values():
            values.sort(key=lambda r: r.period_end)
        return cls(dict(grouped))

    @classmethod
    def from_gold(cls, gold_dir: Path) -> MetricTable:
        columns = ["cik", "member_id", "metric", *_Row._fields]
        with open_gold_catalog_read_only(gold_dir) as catalog:
            table = catalog.load_table(TABLE)
            batches = (
                batch.filter(pc.is_null(batch["member_id"]))
                for batch in scan_batches(table, columns)
            )
            return cls.from_rows(r for b in batches for r in b.to_pylist())

    def _lines(
        self, request: MetricRequest, cik: str, metric: str
    ) -> list[tuple[str, _Row | None]]:
        rows = self._rows.get((cik, metric), [])
        years = request.fiscal_years
        wanted = _wanted(request, years)
        if wanted:
            # The same periods a year earlier, without missing lines: the base
            # of a change, or what refutes a false premise ("why did it fall").
            earlier = _wanted(request, {y - 1 for y in years} - set(years))
            found = [r for r in rows if any(_matches(r, w) for w in wanted + earlier)]
            missing = [w for w in wanted if not any(_matches(r, w) for r in found)]
        else:
            periods = request.fiscal_periods or ("FY",)
            found = [r for r in rows if r.fiscal_period in periods][-LATEST:]
            missing = [] if found else ["latest"]
        return [(_line(metric, r), r) for r in found] + [
            (_missing(metric, m), None) for m in missing
        ]

    def passages(self, request: MetricRequest) -> tuple[list[Passage], list[str]]:
        """One passage per company with lines, each company keeping at most
        its share of `MAX_ROWS`, and notes (truncation)."""

        share = max(1, MAX_ROWS // max(1, len(request.companies)))
        passages, notes = [], []
        for cik, name in request.companies:
            lines = [
                line
                for metric in request.metrics
                for line in self._lines(request, cik, metric)
            ]
            if len(lines) > share:
                notes.append(
                    f"{name}: XBRL metric lines cut to {share} of {len(lines)}"
                )
                lines = lines[:share]
            if lines:
                passages.append(_passage(cik, name, lines))
        return passages, notes


def _passage(cik: str, name: str, lines: list[tuple[str, _Row | None]]) -> Passage:
    rows = [row for _, row in lines if row is not None]
    sec_url = ""
    if rows:
        newest = max(rows, key=lambda r: (r.period_end, r.source_filing_id))
        accession = newest.source_filing_id.removeprefix("sec:").replace("-", "")
        sec_url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession}/"
    text = "\n".join([HEADER, *(line for line, _ in lines)])
    return Passage(
        rank=0,
        score=0.0,
        chunk_ids=(),
        hit_chunk_ids=(),
        context=f"{name} | XBRL metrics",
        text=text,
        tokens=len(text) // 4,
        corpus="xbrl_metrics",
        company_name=name,
        cik=cik,
        form="XBRL",
        document_type="XBRL metrics",
        fiscal_year=None,
        fiscal_period=None,
        filing_date="",
        section_title="Company totals from 10-K/10-Q XBRL facts",
        sec_url=sec_url,
    )
