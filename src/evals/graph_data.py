"""Gold layer-1 reads for the graph eval sampler (`--plan v2graph`): the six
`graph_rag.*` tables as tuples, the universe company directory, member and
name filters, and the aliases answers may use. No Silver.

Memory: ~526k metric rows as NamedTuples (~430 MB) on the 500-company Gold;
ad-hoc runs go under a `systemd-run ... MemoryMax` cap (AGENTS.md).
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date
from functools import cached_property
from pathlib import Path
from typing import Any, NamedTuple

from pyiceberg.table import Table

from src.data_pipeline.storage.iceberg import open_gold_catalog_read_only, scan_batches
from src.evals.sampling_data import company_aliases
from src.evals.testset import CompanyRef
from src.rag_engine.layer1_terms import FY_END_METRICS, load_aliases
from src.rag_engine.universe import (
    CompanyProfile,
    company_sector,
    display_name,
    load_universe,
)


class CompanyRow(NamedTuple):
    cik: str
    company_name: str
    sic: str | None
    sic_description: str | None
    is_universe: bool
    fy_end_month: int
    fy_offset: int


class MemberRow(NamedTuple):
    member_id: str
    cik: str | None  # None for shared nodes (geography, auditors, exchanges)
    label: str
    axis: str
    vocabulary: str
    display_name: str
    role: str
    local_names: tuple[str, ...]


class EdgeRow(NamedTuple):
    cik: str
    member_id: str
    edge: str
    first_period_end: date
    last_period_end: date
    filings: int


class ValueRow(NamedTuple):
    cik: str
    member_id: str | None  # None = company total
    metric: str
    fiscal_year: int
    fiscal_period: str
    period_start: date | None
    period_end: date
    value: float
    unit: str
    concept: str
    value_first_reported: float
    source_filing_id: str


class EventRow(NamedTuple):
    filing_id: str
    cik: str
    filing_date: date
    item: str


MetricKey = tuple[str, str | None, str, int, str]  # (cik, member_id, metric, fy, fp)

# Columns read per table (gold table name -> columns); nothing else is scanned.
GRAPH_COLUMNS: dict[str, tuple[str, ...]] = {
    "companies": (
        "cik",
        "company_name",
        "sic",
        "sic_description",
        "is_universe",
        "fiscal_year_end_month",
        "fiscal_year_offset",
    ),
    "members": (
        "member_id",
        "cik",
        "label",
        "axis",
        "vocabulary",
        "display_name",
        "role",
        "local_names",
    ),
    "company_members": (
        "cik",
        "member_id",
        "edge",
        "first_period_end",
        "last_period_end",
        "filings",
    ),
    "metric_values": (
        "cik",
        "member_id",
        "metric",
        "fiscal_year",
        "fiscal_period",
        "period_start",
        "period_end",
        "value",
        "unit",
        "concept",
        "value_first_reported",
        "source_filing_id",
    ),
    "filing_events": ("filing_id", "cik", "filing_date", "item"),
}
# Company totals whose FY rows mark a fiscal year as filed (R18).
NEWEST_FY_METRICS = ("revenue", "net_income")


@dataclass(frozen=True, eq=False)
class GraphTables:
    """Layer-1 rows held in memory, with lazily built indexes."""

    companies: dict[str, CompanyRow]
    members: dict[str, MemberRow]
    edges: tuple[EdgeRow, ...]
    metrics: dict[MetricKey, ValueRow]
    events: tuple[EventRow, ...]

    @cached_property
    def edges_of(self) -> dict[str, tuple[EdgeRow, ...]]:
        found: dict[str, list[EdgeRow]] = defaultdict(list)
        for edge in self.edges:
            found[edge.cik].append(edge)
        return {cik: tuple(edges) for cik, edges in found.items()}

    @cached_property
    def member_rows(self) -> dict[str, dict[str, tuple[ValueRow, ...]]]:
        """cik -> member_id -> that member's value rows."""

        found: dict[str, dict[str, list[ValueRow]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for row in self.metrics.values():
            if row.member_id is not None:
                found[row.cik][row.member_id].append(row)
        return {
            cik: {member: tuple(rows) for member, rows in by_member.items()}
            for cik, by_member in found.items()
        }

    @cached_property
    def events_of(self) -> dict[str, tuple[EventRow, ...]]:
        found: dict[str, list[EventRow]] = defaultdict(list)
        for event in sorted(self.events):
            found[event.cik].append(event)
        return {cik: tuple(events) for cik, events in found.items()}

    @cached_property
    def last_filing_date(self) -> date | None:
        """The corpus's last 8-K filing date (R18)."""

        return max((event.filing_date for event in self.events), default=None)

    @cached_property
    def total_years(self) -> dict[str, tuple[int, ...]]:
        """cik -> fiscal years with an FY total row of FY_END_METRICS."""

        found: dict[str, set[int]] = defaultdict(set)
        for cik, member, metric, year, period in self.metrics:
            if member is None and period == "FY" and metric in FY_END_METRICS:
                found[cik].add(year)
        return {cik: tuple(sorted(years)) for cik, years in found.items()}

    @cached_property
    def fy_source_filings(self) -> dict[tuple[str, int], str]:
        """(cik, fiscal year) -> the most common `source_filing_id` of its FY
        total rows (ties: the smallest ID)."""

        counts: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)
        for (cik, member, _, year, period), row in self.metrics.items():
            if member is None and period == "FY":
                counts[cik, year][row.source_filing_id] += 1
        return {
            key: min(found, key=lambda filing: (-found[filing], filing))
            for key, found in counts.items()
        }

    @cached_property
    def newest_years(self) -> dict[str, int]:
        newest: dict[str, int] = {}
        for cik, member, metric, year, period in self.metrics:
            if member is None and period == "FY" and metric in NEWEST_FY_METRICS:
                newest[cik] = max(year, newest.get(cik, year))
        return newest


def graph_tables(
    *,
    companies: Iterable[Mapping[str, Any]],
    members: Iterable[Mapping[str, Any]],
    company_members: Iterable[Mapping[str, Any]],
    metric_values: Iterable[Mapping[str, Any]],
    filing_events: Iterable[Mapping[str, Any]],
) -> GraphTables:
    """GraphTables from row mappings (Gold batches or test rows)."""

    metrics: dict[MetricKey, ValueRow] = {}
    for row in metric_values:
        value = ValueRow(*(row[name] for name in GRAPH_COLUMNS["metric_values"]))
        key = (value.cik, value.member_id, value.metric)
        metrics[(*key, value.fiscal_year, value.fiscal_period)] = value
    return GraphTables(
        companies={
            row["cik"]: CompanyRow(*(row[name] for name in GRAPH_COLUMNS["companies"]))
            for row in companies
        },
        members={
            row["member_id"]: MemberRow(
                member_id=row["member_id"],
                cik=row["cik"],
                label=row["label"],
                axis=row["axis"],
                vocabulary=row["vocabulary"],
                display_name=row["display_name"],
                role=row["role"],
                local_names=tuple(row["local_names"] or ()),
            )
            for row in members
        },
        edges=tuple(
            EdgeRow(*(row[name] for name in GRAPH_COLUMNS["company_members"]))
            for row in company_members
        ),
        metrics=metrics,
        events=tuple(
            EventRow(*(row[name] for name in GRAPH_COLUMNS["filing_events"]))
            for row in filing_events
        ),
    )


def _rows(table: Table, columns: tuple[str, ...]) -> Iterator[dict[str, Any]]:
    for batch in scan_batches(table, columns):
        yield from batch.to_pylist()


def read_graph_tables(gold_dir: Path) -> GraphTables:
    """The layer-1 tables of the Gold catalog at `gold_dir`, needed columns
    only, one batch in memory at a time while reading."""

    with open_gold_catalog_read_only(gold_dir) as gold:
        rows = {
            name: _rows(gold.load_table(f"graph_rag.{name}"), columns)
            for name, columns in GRAPH_COLUMNS.items()
        }
        return graph_tables(**rows)


# --- companies -------------------------------------------------------------------


@dataclass(frozen=True)
class Directory:
    refs: dict[str, CompanyRef]  # universe companies (`is_universe`) by CIK
    deciles: dict[str, int]  # IVV weight decile, companies with a profile
    display: dict[str, str]  # display_name(SEC name)


def build_directory(
    tables: GraphTables, profiles: Mapping[str, CompanyProfile]
) -> Directory:
    """Universe companies with tickers, aliases and sector (IVV, else SIC)."""

    refs: dict[str, CompanyRef] = {}
    for cik, company in sorted(tables.companies.items()):
        if not company.is_universe:
            continue
        profile = profiles.get(cik)
        refs[cik] = CompanyRef(
            cik=cik,
            name=company.company_name,
            tickers=profile.tickers if profile else (),
            aliases=company_aliases(company.company_name),
            sector=company_sector(profile, company.sic),
        )
    return Directory(
        refs=refs,
        deciles={cik: profiles[cik].size_decile for cik in refs if cik in profiles},
        display={cik: display_name(ref.name) for cik, ref in refs.items()},
    )


def company_directory(tables: GraphTables, bronze_dir: Path) -> Directory:
    """`build_directory` with the latest universe snapshot under `bronze_dir`."""

    return build_directory(tables, load_universe(bronze_dir))


def newest_fy(tables: GraphTables, cik: str) -> int | None:
    """Max FY with an FY total revenue or net income row (R18)."""

    return tables.newest_years.get(cik)


def fy_source_filing(tables: GraphTables, cik: str, fy: int) -> str | None:
    """The most common `source_filing_id` of the company's FY `fy` total rows:
    the vintage that wins in layer 1 (often the FY t+2 10-K)."""

    return tables.fy_source_filings.get((cik, fy))


# --- member and name filters ---------------------------------------------------------

USABLE_LABELS = frozenset({"Segment", "Geography", "Product"})
# Other labels are never answer items: people have no roster and near-duplicate
# spellings, customers are mostly anonymous, legal cases repeat, and
# acquisition dates are fact dates.
NAME_SUFFIXES = (
    "segment",
    "segments",
    "revenue",
    "revenues",
    "member",
    "inc",
    "llc",
    "corp",
    "corporation",
    "ltd",
    "plc",
    "lp",
    r"l\.p",
)
GENERIC_NAME = re.compile(
    r"^(all )?others?\b|^corporate|^total|^eliminat|customer [a-z]$|"
    r"accounts receivable|litigation|newly formed|^(products?|services?)$",
    re.IGNORECASE,
)
_NUMBER = r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\b"
SPELLED_NUMBERS = re.compile(rf"{_NUMBER}.*{_NUMBER}", re.IGNORECASE)  # Three Six Five
NAME_MAX_WORDS = 6
_SUFFIX_TAIL = re.compile(
    rf"(?:[\s,.]+(?:{'|'.join(NAME_SUFFIXES)})\.?)+$", re.IGNORECASE
)
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_LOCAL_TAIL = re.compile(r"(?:Segment)?Member$")
_KEY_DROP = re.compile(r"[^a-z0-9]")


def clean_name(name: str) -> str:
    """`name` without NAME_SUFFIXES at the end ("Google Cloud Segment" ->
    "Google Cloud"); the name itself when nothing would be left."""

    return _SUFFIX_TAIL.sub("", f" {name.strip()}").strip(" ,") or name.strip()


def name_key(text: str) -> str:
    """Lowercase alphanumerics of `clean_name(text)`: "Linked In Corporation"
    and "LinkedIn" give one key."""

    return _KEY_DROP.sub("", clean_name(text).lower())


def usable_member(member: MemberRow, company: CompanyRow) -> bool:
    """A named segment, geography or product a question can ask about."""

    name = clean_name(member.display_name)
    key = name_key(name)
    return (
        member.role == "entity"
        and member.label in USABLE_LABELS
        and len(name.split()) <= NAME_MAX_WORDS
        and not SPELLED_NUMBERS.search(name)
        and not GENERIC_NAME.search(name)
        and len(key) >= 3
        and key != name_key(display_name(company.company_name))
    )


def member_names(member: MemberRow) -> tuple[str, ...]:
    """display_name, its clean form and camel-split local names (without
    Member/Segment), deduped by `name_key`."""

    split = (
        _CAMEL.sub(" ", _LOCAL_TAIL.sub("", local)).strip()
        for local in member.local_names
    )
    names: dict[str, str] = {}
    for name in (member.display_name, clean_name(member.display_name), *split):
        if name and name_key(name) and name_key(name) not in names:
            names[name_key(name)] = name
    return tuple(names.values())


# --- aliases answers may use ------------------------------------------------------------


def _alias_groups(kind: str, prefix: str) -> dict[str, tuple[str, ...]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for alias in load_aliases():
        if alias.kind == kind and alias.target.startswith(prefix):
            groups[alias.target.removeprefix(prefix)].append(alias.alias)
    return {target: tuple(names) for target, names in groups.items()}


# ISO country code -> English aliases (alias CSV rows on `geo:country:XX`).
GEO_ALIASES: dict[str, tuple[str, ...]] = _alias_groups("geographies", "geo:country:")
# Auditor member ID (`auditor:pcaob:42`) -> short names (alias CSV rows).
AUDITOR_SHORT: dict[str, tuple[str, ...]] = _alias_groups("auditors", "")
# Exchange member ID (`exchange:NYSE`) -> other names (alias CSV rows).
EXCHANGE_NAMES: dict[str, tuple[str, ...]] = _alias_groups("exchanges", "")
# ISO -> Vietnamese names, matched case-sensitive as whole words on unfolded
# text (R22). Short names (Anh, Úc, Đức, Pháp, Ý, Nga) only in safe phrases.
# Country templates ask only about these countries.
GEO_VI: dict[str, tuple[str, ...]] = {
    "AU": ("nước Úc",),
    "BR": ("Brazil", "Bra-xin"),
    "CA": ("Canada",),
    "CH": ("Thụy Sĩ",),
    "CN": ("Trung Quốc",),
    "DE": ("nước Đức",),
    "ES": ("Tây Ban Nha",),
    "FR": ("nước Pháp",),
    "GB": ("Vương quốc Anh", "Anh Quốc", "nước Anh"),
    "HK": ("Hồng Kông",),
    "IE": ("Ireland", "Ai-len"),
    "IL": ("Israel",),
    "IN": ("Ấn Độ",),
    "IT": ("nước Ý", "Italia"),
    "JP": ("Nhật Bản",),
    "KR": ("Hàn Quốc",),
    "MX": ("Mexico", "Mê-hi-cô"),
    "NL": ("Hà Lan",),
    "RU": ("nước Nga",),
    "SG": ("Singapore",),
    "TW": ("Đài Loan",),
    "US": ("Hoa Kỳ", "nước Mỹ"),
}
# 8-K item code -> plain key phrase (titles: layer1_terms.EVENT_ITEMS).
EIGHT_K_ITEMS: dict[str, str] = {
    "1.01": "material agreement",
    "1.02": "agreement terminated",
    "1.03": "bankruptcy",
    "1.04": "mine safety",
    "1.05": "cybersecurity incident",
    "2.01": "acquisition or disposition completed",
    "2.02": "results of operations",
    "2.03": "new financial obligation",
    "2.04": "obligation accelerated",
    "2.05": "exit or restructuring costs",
    "2.06": "material impairment",
    "3.01": "delisting notice",
    "3.02": "unregistered equity sale",
    "3.03": "security holder rights modified",
    "4.01": "auditor change",
    "4.02": "non-reliance on financial statements",
    "5.01": "change in control",
    "5.02": "director or officer change",
    "5.03": "bylaws or fiscal year change",
    "5.04": "benefit plan trading suspension",
    "5.05": "code of ethics change",
    "5.06": "shell company status change",
    "5.07": "shareholder vote",
    "5.08": "shareholder director nominations",
    "6.01": "ABS informational material",
    "6.02": "servicer or trustee change",
    "6.03": "credit enhancement change",
    "6.04": "missed distribution",
    "6.05": "Securities Act updating disclosure",
    "7.01": "Regulation FD disclosure",
    "8.01": "other events",
}
