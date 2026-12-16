"""Layer-1 terms shared by retrieval and the graph eval: fiscal labels and
windows, edge coverage of a fiscal year end, 8-K item codes and name aliases.

`fiscal_label` must stay equal to the `fiscal_year`/`fiscal_quarter` macros
of `src/data_pipeline/pipelines/graph_rag/layer1.py`.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

ALIASES_PATH = Path(__file__).resolve().parents[2] / "config" / "graph_rag_aliases.csv"

# Layer 1 moves dates back this many days before labelling, so 52/53-week
# years ending in early January count in December.
LABEL_SHIFT_DAYS = 15
FISCAL_LABEL = re.compile(r"^FY\d{4}( Q[1-3])?$")
# Company totals whose FY row gives the fiscal year's period end.
FY_END_METRICS = ("revenue", "net_income", "total_assets")

_ITEM = re.compile(r"(?<![\d.])(\d{1,2})\.(\d{1,2})(?!\d)")

# SEC Form 8-K items (9.01 is not stored by layer 1, kept for the prompt).
EVENT_ITEMS: Mapping[str, str] = {
    "1.01": "Entry into a Material Definitive Agreement",
    "1.02": "Termination of a Material Definitive Agreement",
    "1.03": "Bankruptcy or Receivership",
    "1.04": "Mine Safety - Reporting of Shutdowns and Patterns of Violations",
    "1.05": "Material Cybersecurity Incidents",
    "2.01": "Completion of Acquisition or Disposition of Assets",
    "2.02": "Results of Operations and Financial Condition",
    "2.03": "Creation of a Direct Financial Obligation or an Off-Balance Sheet Arrangement",
    "2.04": "Triggering Events That Accelerate or Increase a Direct Financial Obligation",
    "2.05": "Costs Associated with Exit or Disposal Activities",
    "2.06": "Material Impairments",
    "3.01": "Notice of Delisting or Failure to Satisfy a Continued Listing Rule; Transfer of Listing",
    "3.02": "Unregistered Sales of Equity Securities",
    "3.03": "Material Modification to Rights of Security Holders",
    "4.01": "Changes in Registrant's Certifying Accountant",
    "4.02": "Non-Reliance on Previously Issued Financial Statements or a Related Audit Report",
    "5.01": "Changes in Control of Registrant",
    "5.02": "Departure or Election of Directors or Officers; Compensatory Arrangements of Officers",
    "5.03": "Amendments to Articles of Incorporation or Bylaws; Change in Fiscal Year",
    "5.04": "Temporary Suspension of Trading Under Registrant's Employee Benefit Plans",
    "5.05": "Amendments to the Code of Ethics, or Waiver of a Provision of the Code of Ethics",
    "5.06": "Change in Shell Company Status",
    "5.07": "Submission of Matters to a Vote of Security Holders",
    "5.08": "Shareholder Director Nominations",
    "6.01": "ABS Informational and Computational Material",
    "6.02": "Change of Servicer or Trustee",
    "6.03": "Change in Credit Enhancement or Other External Support",
    "6.04": "Failure to Make a Required Distribution",
    "6.05": "Securities Act Updating Disclosure",
    "7.01": "Regulation FD Disclosure",
    "8.01": "Other Events",
    "9.01": "Financial Statements and Exhibits",
}


@dataclass(frozen=True)
class Span:
    start: date
    end: date


@dataclass(frozen=True)
class Alias:
    kind: str  # geographies, auditors, exchanges, products, segments
    alias: str
    target: str  # a member ID (geo:/auditor:/exchange:) or a replacement name


def fiscal_label(period_end: date, end_month: int, offset: int) -> tuple[int, str]:
    """(fiscal year, `FY` or `Q1`..`Q3`) of a period end for a company whose
    fiscal year ends in `end_month` with layer 1's `offset`. A period ending
    at the fiscal year end is `FY` (layer 1 keeps no Q4 label for instants)."""

    shifted = period_end - timedelta(days=LABEL_SHIFT_DAYS)
    year = shifted.year + offset + (1 if shifted.month > end_month else 0)
    quarter = round(((shifted.month - end_month + 12) % 12) / 3) % 4
    return year, "FY" if quarter == 0 else f"Q{quarter}"


def fiscal_text(year: int, period: str) -> str:
    """`FY2025` or `FY2025 Q2`."""

    return f"FY{year}" if period == "FY" else f"FY{year} {period}"


def _month_end(index: int) -> date:
    """Last day of month `index` (= year * 12 + month - 1)."""

    year, month = divmod(index + 1, 12)
    return date(year, month + 1, 1) - timedelta(days=1)


def fiscal_window(
    end_month: int, offset: int, year: int, period: str, slack_days: int
) -> Span:
    """Dates of a company's fiscal year (`FY`) or quarter (`Q1`..`Q4`): FY
    `year` ends in `end_month` of calendar year `year - offset`, quarter q
    3 * (4 - q) months earlier. With `slack_days = LABEL_SHIFT_DAYS` an FY
    window holds exactly the dates `fiscal_label` puts in fiscal year `year`,
    and a quarter window the period ends it labels that quarter."""

    quarter = 4 if period == "FY" else int(period[1])
    end_index = (year - offset) * 12 + end_month - 1 - 3 * (4 - quarter)
    start_index = end_index - (12 if period == "FY" else 3)
    slack = timedelta(days=slack_days)
    return Span(
        _month_end(start_index) + timedelta(days=1) + slack,
        _month_end(end_index) + slack,
    )


def fy_period_end(
    ends: Mapping[str, date], end_month: int, offset: int, year: int
) -> date:
    """Period end of fiscal year `year`: that of the first `FY_END_METRICS`
    total in `ends` (metric -> FY row period end), else the calendar end of
    the fiscal window."""

    for metric in FY_END_METRICS:
        if metric in ends:
            return ends[metric]
    return fiscal_window(end_month, offset, year, "FY", 0).end


def covers(
    first: date, last: date, end: date, slack_days: int = LABEL_SHIFT_DAYS
) -> bool:
    """Whether an edge seen from `first` to `last` (fact period ends) covers `end`."""

    slack = timedelta(days=slack_days)
    return first - slack <= end <= last + slack


def member_preference(member_id: str) -> tuple[bool, str]:
    """Sort key among a company's members matching one name (e.g. a country):
    the shared `geo:` member first, then member ID; never by value."""

    return not member_id.startswith("geo:"), member_id


def item_code(text: str) -> str | None:
    """8-K item code in a stored or asked item: `Item 5.2`, `5.02(c)` -> `5.02`."""

    match = _ITEM.search(text)
    return f"{int(match[1])}.{int(match[2]):02d}" if match else None


def load_aliases(path: Path = ALIASES_PATH) -> tuple[Alias, ...]:
    """Rows of the alias CSV (header `kind,alias,target`)."""

    with path.open(encoding="utf-8", newline="") as handle:
        return tuple(
            Alias(row["kind"].strip(), row["alias"].strip(), row["target"].strip())
            for row in csv.DictReader(handle)
        )
