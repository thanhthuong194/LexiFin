"""GraphRAG layer-1 facts (Gold `graph_rag.*`) as passages.

Fixed templates fed by a checked plan, no model-written query: company facts
of named companies (profile, auditors, exchanges, segments, products,
geographies, 8-K items), a cohort (universe companies meeting up to
`MAX_FILTERS` AND-ed conditions, each names or one `like_company` hop) and
its ranking by a metric. Free-text names resolve to members by the alias
CSV, then exact compact name, then whole-token containment. Period rules,
line format and header cells: docs/plans/graphrag_layer1_retrieval_eval_spec.md
(Part 0: R2, R3, R4, R11, R19, R23). Placed after metric passages.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import pyarrow as pa
import pyarrow.compute as pc

from src.data_pipeline.contracts.graph_rag.layer1 import METRIC_VALUES_SCHEMA
from src.data_pipeline.storage.iceberg import open_gold_catalog_read_only, scan_batches
from src.rag_engine.layer1_terms import (
    ALIASES_PATH,
    EVENT_ITEMS,
    FY_END_METRICS,
    Alias,
    Span,
    covers,
    fiscal_label,
    fiscal_text,
    fiscal_window,
    fy_period_end,
    item_code,
    load_aliases,
)
from src.rag_engine.retrieval.companies import normalize_name
from src.rag_engine.retrieval.expand import Passage
from src.rag_engine.retrieval.metrics import (
    MetricRow,
    MetricTable,
    label_order,
    matches,
    metric_line,
    number,
    wanted_labels,
)
from src.rag_engine.retrieval.relations import sic_codes
from src.rag_engine.retrieval.search import PeriodAsk, calendar_span
from src.rag_engine.universe import CompanyProfile, company_sector, display_name

LAYER1_CORPUS = "xbrl_graph"
MAX_ROWS = 60  # detail lines over all layer-1 passages (a cohort may add more)
MIN_SHARE = 5  # detail lines of each company-facts call at least
MIN_COHORT_SHARE = 20  # detail lines of the cohort at least
MAX_NAMES = 5  # names per fact ask or cohort condition (plan checks)
MAX_FILTERS = 3  # AND-ed cohort conditions
MAX_PARTIAL = 200  # more partial name matches than this: too generic, dropped
NAMES_TAIL = 200  # names-only tail of a cut cohort
EVIDENCE_MEMBERS = 2  # matched members shown per cohort cell
NONE = "–"

SECTORS = (
    "Communication",
    "Consumer Discretionary",
    "Consumer Staples",
    "Energy",
    "Financials",
    "Health Care",
    "Industrials",
    "Information Technology",
    "Materials",
    "Real Estate",
    "Utilities",
)
_SECTOR_KEYS: Mapping[str, str] = {s.casefold(): s for s in SECTORS} | {
    "technology": "Information Technology",
    "it": "Information Technology",
    "communication services": "Communication",
}
SECTOR_FROM_SIC = "sector from SIC (approximate)"
SECTOR_FROM_IVV = "sector from IVV holdings"

MEMBER_HEADER = (
    "member | node | role | first fact period end | last fact period end"
    " | first FY | last FY | filings | value | asked"
)
EVENTS_HEADER = "filing date | item | item title | filing"
PROFILE_HEADER = (
    "company | CIK | SIC | SIC description | sector | state of incorporation"
    " | fiscal year end month | co-registrants"
)
COHORT_HEAD = ("company", "SIC", "sector")  # then one cell per condition
COHORT_TAIL = ("fiscal period", "value")
RANK_HEAD = ("rank", "company", "SIC")  # then one cell per condition
RANK_TAIL = ("metric", "fiscal period", "period", "value", "unit", "concept")
Q4_NOTE = "Q4 not tagged; FY − Q3 YTD is not computed"


@dataclass(frozen=True)
class Kind:
    edges: tuple[str, ...]  # company_members.edge listed for company facts
    labels: tuple[str, ...]  # member labels names resolve against, in order
    facts: bool  # allowed in company_facts
    cohort: bool  # allowed in cohort
    title: str  # passage section title (caveat shown to the answerer)


KINDS: Mapping[str, Kind] = {
    "profile": Kind(
        (),
        (),
        True,
        False,
        "SIC, sector, state of incorporation, fiscal year end, co-registrants"
        " (SEC header + DEI)",
    ),
    "auditors": Kind(
        ("AUDITED_BY",),
        ("Auditor",),
        True,
        True,
        "Auditor named on 10-K covers (DEI, years ending after 2021-12-15)",
    ),
    "exchanges": Kind(
        ("LISTED_ON",),
        ("Exchange",),
        True,
        True,
        "Exchanges on 10-K/10-Q/8-K covers (DEI)",
    ),
    "segments": Kind(
        ("HAS_SEGMENT",),
        ("Segment",),
        True,
        True,
        "Reportable segments (XBRL); segment values add up to the company total",
    ),
    "products": Kind(
        ("SELLS",),
        ("Product",),
        True,
        True,
        "Products/services (XBRL); breakdowns overlap, never add them up",
    ),
    "geographies": Kind(
        ("OPERATES_IN",),
        ("Geography", "Segment"),
        True,
        True,
        "Countries/regions (XBRL); regions and aggregates overlap",
    ),
    "events_8k": Kind((), (), True, True, "8-K items filed (filing dates)"),
    "sector": Kind((), (), False, True, "IVV GICS sector"),
    "industry": Kind((), (), False, True, "SEC SIC code"),
}
_TITLES: Mapping[str, str] = {name: kind.title for name, kind in KINDS.items()} | {
    "cohort": "Companies meeting every condition, from 10-K/10-Q XBRL and 8-K filings",
    "ranking": "Companies ranked by a metric, from 10-K/10-Q XBRL and 8-K filings",
}
# Member labels with values in metric_values (period rule R2; others R3).
VALUE_LABELS = frozenset({"Segment", "Product", "Geography"})
_SHARED = ("geo:", "auditor:", "exchange:")  # member IDs shared by companies
_ROLE_ORDER = {"entity": 0, "class": 1, "aggregate": 2, "anonymous": 3}

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN = re.compile(r"[a-z0-9]+")
_NOISE = frozenset(
    {
        "member",
        "members",
        "segment",
        "segments",
        "revenue",
        "revenues",
        "inc",
        "incorporated",
        "corp",
        "corporation",
        "llc",
        "llp",
        "ltd",
        "limited",
        "plc",
        "co",
        "company",
        "pbc",
    }
)
_STOP = frozenset({"and", "of", "the"})
_NEGATION = frozenset({"excluding", "except", "ex", "non", "outside", "other", "rest"})
_MONTH = re.compile(r"\d{4}-\d{2}")

VALUE_COLUMNS = ("member_id", "cik", "metric", *MetricRow._fields)
_VALUE_SCHEMA = pa.schema([METRIC_VALUES_SCHEMA.field(n) for n in VALUE_COLUMNS])


@dataclass(frozen=True)
class FactAsk:
    kind: str  # a KINDS key with `facts`
    names: tuple[str, ...] = ()  # narrowing names or 8-K item codes; () = all


@dataclass(frozen=True)
class CohortFilter:
    kind: str  # a KINDS key with `cohort`
    names: tuple[str, ...] = ()  # names, item codes, sectors or SIC prefixes
    like_company: str | None = None  # the same values of this kind as a company


@dataclass(frozen=True)
class Layer1Request:
    companies: tuple[tuple[str, str], ...] = ()  # resolved named (cik, name)
    facts: tuple[FactAsk, ...] = ()
    cohort: tuple[CohortFilter, ...] = ()
    metrics: tuple[str, ...] = ()
    fiscal_years: tuple[int, ...] = ()
    fiscal_periods: tuple[str, ...] = ()
    calendar: bool = False
    filed_months: tuple[str, ...] = ()  # "YYYY-MM"
    rank_order: str = "none"  # none, highest, lowest
    rank_basis: str = "company_total"  # or member_value
    rank_limit: int = 0


@dataclass(frozen=True)
class MemberMatch:
    member_id: str
    exact: bool


class _Company(NamedTuple):
    cik: str
    company_name: str
    sic: str | None
    sic_description: str | None
    state_of_incorporation: str | None
    is_universe: bool
    fiscal_year_end_month: int
    fiscal_year_offset: int


class _Member(NamedTuple):
    member_id: str
    cik: str | None
    label: str
    axis: str
    vocabulary: str
    display_name: str
    role: str
    local_names: tuple[str, ...]


class _Edge(NamedTuple):
    cik: str
    member_id: str
    edge: str
    first_period_end: date
    last_period_end: date
    filings: int


class _Event(NamedTuple):
    filing_id: str
    cik: str
    filing_date: date
    item: str


class _CoRegistrant(NamedTuple):
    filer_cik: str
    cik: str


class _Value(NamedTuple):
    metric: str
    row: MetricRow


_SOURCES: Mapping[str, tuple[str, ...]] = {
    "companies": _Company._fields,
    "members": _Member._fields,
    "company_members": _Edge._fields,
    "filing_events": _Event._fields,
    "co_registrants": _CoRegistrant._fields,
}


@dataclass(frozen=True)
class _Tables:
    companies: dict[str, _Company]
    members: list[_Member]
    edges: list[_Edge]
    events: list[_Event]
    co_registrants: list[_CoRegistrant]
    values: pa.Table  # member rows of metric_values (VALUE_COLUMNS)


@dataclass
class _Context:
    """One `passages` call: request, period labels, notes and caches."""

    request: Layer1Request
    metrics: MetricTable | None
    tickers: Mapping[str, str]
    labels: list[str]
    notes: list[str]
    values: dict[str, dict[str, list[_Value]]] = field(default_factory=dict)
    ends: dict[tuple[str, str], date] = field(default_factory=dict)


@dataclass
class _Condition:
    """A cohort condition resolved to universe CIKs with their evidence cell."""

    kind: str
    header: str
    text: str
    evidence: dict[str, str]
    # Matched qualifying members per CIK (value kinds with names only).
    members: dict[str, list[MemberMatch]] | None = None


def sector_name(text: str) -> str | None:
    """IVV sector name of `text` (case-insensitive; Technology/IT ->
    Information Technology, Communication Services -> Communication)."""

    return _SECTOR_KEYS.get(" ".join(text.casefold().split()))


def name_keys(text: str, *, camel: bool) -> tuple[tuple[str, ...], str]:
    """(tokens, compact) of a name: ASCII, camel case split when `camel`
    (XBRL local names), `&` -> and, lowercase, trailing noise words
    (member, segment, revenue, legal forms) and a leading `the` dropped."""

    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    if camel:
        text = _CAMEL.sub(" ", text)
    tokens = _TOKEN.findall(text.replace("&", " and ").lower())
    while tokens:
        if tokens[-1] in _NOISE:
            tokens.pop()
        elif tokens[-3:] == ["l", "l", "c"]:
            del tokens[-3:]
        else:
            break
    if tokens and tokens[0] == "the":
        tokens.pop(0)
    return tuple(tokens), "".join(tokens)


def _member_names(member: _Member) -> list[tuple[str, ...]]:
    """Token tuples a member is found under (display name, local names, code)."""

    names = [name_keys(member.display_name, camel=False)]
    camel = member.vocabulary != "dei"
    names += [name_keys(local, camel=camel) for local in member.local_names]
    if member.member_id.startswith(("geo:", "exchange:")):
        names.append(name_keys(member.member_id.rsplit(":", 1)[1], camel=True))
    return list(dict.fromkeys(tokens for tokens, compact in names if compact))


def _parse_label(label: str) -> tuple[int, str, bool]:
    """(year, period, calendar) of a `wanted_labels` label."""

    year, _, period = label[2:].partition(" ")
    return int(year), period or "FY", label.startswith("CY")


def _sec_url(cik: str, filing_id: str) -> str:
    accession = filing_id.removeprefix("sec:").replace("-", "")
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession}/"


def _month_span(months: Sequence[str]) -> Span | None:
    """First to last day of the contiguous range of valid "YYYY-MM" months."""

    firsts = []
    for month in months:
        try:
            firsts.append(date.fromisoformat(f"{month}-01"))
        except ValueError:
            continue
    if not firsts:
        return None
    last = max(firsts)
    following = date(last.year + last.month // 12, last.month % 12 + 1, 1)
    return Span(min(firsts), following - timedelta(days=1))


def _in_spans(day: date, spans: Sequence[Span] | None) -> bool:
    return spans is None or any(s.start <= day <= s.end for s in spans)


def _value_text(value: _Value, *, label: bool) -> str:
    row = value.row
    period = f" {fiscal_text(row.fiscal_year, row.fiscal_period)}" if label else ""
    return f"{value.metric}{period} {number(row.value)} {row.unit}"


def _tail(names: Sequence[str]) -> list[str]:
    """`also: …` line naming up to NAMES_TAIL companies, then `and N more`."""

    if not names:
        return []
    shown = "; ".join(names[:NAMES_TAIL])
    more = len(names) - NAMES_TAIL
    return [f"also: {shown}" + (f" and {more} more" if more > 0 else "")]


def _passage(name: str, cik: str, kind: str, lines: list[str], sec_url: str) -> Passage:
    text = "\n".join(lines)
    return Passage(
        rank=0,
        score=0.0,
        chunk_ids=(),
        hit_chunk_ids=(),
        context=f"{name} | XBRL graph: {kind}",
        text=text,
        tokens=len(text) // 4,
        corpus=LAYER1_CORPUS,
        company_name=name if cik else "companies",
        cik=cik,
        form="XBRL",
        document_type="XBRL graph",
        fiscal_year=None,
        fiscal_period=None,
        filing_date="",
        section_title=_TITLES[kind],
        sec_url=sec_url,
    )


def _value_table(rows: Iterable[Mapping[str, Any]]) -> pa.Table:
    data = [
        {n: row[n] for n in VALUE_COLUMNS}
        for row in rows
        if row.get("member_id") is not None
    ]
    return pa.Table.from_pylist(data, schema=_VALUE_SCHEMA)


def _slices(values: pa.Table) -> tuple[pa.Table, dict[str, tuple[int, int]]]:
    """Member value rows sorted by member_id and each member's row slice."""

    if values.num_rows == 0:
        return values, {}
    values = values.take(
        pc.sort_indices(values, sort_keys=[("member_id", "ascending")])
    )
    ids = values.column("member_id").to_pylist()
    index: dict[str, tuple[int, int]] = {}
    start = 0
    for stop in range(1, len(ids) + 1):
        if stop == len(ids) or ids[stop] != ids[start]:
            index[ids[start]] = (start, stop)
            start = stop
    return values, index


class Layer1Graph:
    """Layer-1 graph held in memory: Python rows for companies, members,
    edges, 8-K items and co-registrants; member values as one Arrow table
    sorted by member_id, read per member through a slice index."""

    def __init__(
        self,
        tables: _Tables,
        aliases: Iterable[Alias],
        profiles: Mapping[str, CompanyProfile] | None,
    ) -> None:
        self._companies = tables.companies
        self._universe = sorted(
            c.cik for c in tables.companies.values() if c.is_universe
        )
        self._universe_set = frozenset(self._universe)
        self._profiles = dict(profiles or {})
        self._sector_source = SECTOR_FROM_SIC if profiles is None else SECTOR_FROM_IVV
        self._values, self._value_index = _slices(tables.values)
        self._members = {m.member_id: m for m in tables.members}
        self._names: dict[str, list[tuple[str, ...]]] = {}
        self._by_compact: dict[str, set[str]] = defaultdict(set)
        self._by_token: dict[str, set[str]] = defaultdict(set)
        for member in tables.members:
            self._names[member.member_id] = _member_names(member)
            for tokens in self._names[member.member_id]:
                self._by_compact["".join(tokens)].add(member.member_id)
                for token in tokens:
                    self._by_token[token].add(member.member_id)
        self._edges_by_cik: dict[str, list[_Edge]] = defaultdict(list)
        self._edges_by_member: dict[str, list[_Edge]] = defaultdict(list)
        self._latest: dict[tuple[str, str], date] = {}
        for edge in tables.edges:
            self._edges_by_cik[edge.cik].append(edge)
            self._edges_by_member[edge.member_id].append(edge)
            key = (edge.cik, edge.edge)
            self._latest[key] = max(
                edge.last_period_end, self._latest.get(key, date.min)
            )
        self._events: dict[str, list[_Event]] = defaultdict(list)
        for event in sorted(
            tables.events,
            key=lambda e: (-e.filing_date.toordinal(), e.item, e.filing_id),
        ):
            self._events[event.cik].append(event)
        self._co_registrants: dict[str, list[_CoRegistrant]] = defaultdict(list)
        for row in sorted(tables.co_registrants, key=lambda r: (r.filer_cik, r.cik)):
            self._co_registrants[row.filer_cik].append(row)
        self._aliases = {
            (a.kind, name_keys(a.alias, camel=False)[1]): a.target for a in aliases
        }

    @classmethod
    def from_rows(
        cls,
        rows: Mapping[str, Iterable[Mapping[str, Any]]],
        *,
        aliases: Iterable[Alias] = (),
        profiles: Mapping[str, CompanyProfile] | None = None,
    ) -> Layer1Graph:
        """From rows keyed by Gold table name (`companies`, `members`,
        `company_members`, `filing_events`, `co_registrants`, `metric_values`;
        a missing table counts as empty)."""

        def read(name: str) -> list[tuple[Any, ...]]:
            return [
                tuple(
                    tuple(r[f] or ()) if f == "local_names" else r[f]
                    for f in _SOURCES[name]
                )
                for r in rows.get(name, ())
            ]

        tables = _Tables(
            companies={c[0]: _Company(*c) for c in read("companies")},
            members=[_Member(*m) for m in read("members")],
            edges=[_Edge(*e) for e in read("company_members")],
            events=[_Event(*e) for e in read("filing_events")],
            co_registrants=[_CoRegistrant(*c) for c in read("co_registrants")],
            values=_value_table(rows.get("metric_values", ())),
        )
        return cls(tables, aliases, profiles)

    @classmethod
    def from_gold(
        cls,
        gold_dir: Path,
        *,
        aliases_path: Path = ALIASES_PATH,
        profiles: Mapping[str, CompanyProfile] | None = None,
    ) -> Layer1Graph:
        """Read the layer-1 Gold tables (needed columns, one file at a time).
        A missing catalog raises FileNotFoundError, a missing table
        NoSuchTableError."""

        with open_gold_catalog_read_only(gold_dir) as catalog:
            rows: dict[str, Iterable[Mapping[str, Any]]] = {
                name: [
                    r
                    for b in scan_batches(catalog.load_table(f"graph_rag.{name}"), cols)
                    for r in b.to_pylist()
                ]
                for name, cols in _SOURCES.items()
            }
            batches = [
                b.filter(pc.is_valid(b["member_id"]))
                for b in scan_batches(
                    catalog.load_table("graph_rag.metric_values"), VALUE_COLUMNS
                )
            ]
        graph = cls.from_rows(
            rows, aliases=load_aliases(aliases_path), profiles=profiles
        )
        if batches:
            values = pa.Table.from_batches(batches).select(list(VALUE_COLUMNS))
            graph._values, graph._value_index = _slices(values)
        return graph

    # Name resolution -------------------------------------------------------

    def resolve(
        self, kind: str, name: str, ciks: Collection[str] | None = None
    ) -> tuple[list[MemberMatch], str | None]:
        """Members of `kind` a free-text name means, and a note (no match,
        unreadable, too generic). With `ciks` (company facts), only members
        of those companies, and partial matches only without an exact one."""

        spec = KINDS.get(kind)
        if spec is None or not spec.labels:
            return [], f"{kind} '{name}': names are not members"
        tokens, compact = name_keys(name, camel=False)
        if not compact:
            return [], f"{kind} '{name}': unreadable name"
        allowed = self._allowed(spec, ciks)
        exact: set[str] = set()
        target = self._aliases.get((kind, compact))
        if target is not None and target.startswith(_SHARED):
            exact |= {target} & allowed
        elif target is not None:
            tokens, compact = name_keys(target, camel=False)
        exact |= self._by_compact.get(compact, set()) & allowed
        partial: set[str] = set()
        note = None
        if not (ciks is not None and exact):
            partial = self._partial(tokens, allowed) - exact
            if len(partial) > MAX_PARTIAL:
                note = f"{kind} '{name}': too generic ({len(partial)} partial matches dropped)"
                partial = set()
        found = [MemberMatch(m, True) for m in exact] + [
            MemberMatch(m, False) for m in partial
        ]
        if not found:
            return [], f"{kind} '{name}': no member matched"

        def order(match: MemberMatch) -> tuple[bool, int, str, str]:
            member = self._members[match.member_id]
            label = spec.labels.index(member.label)
            return (
                not match.exact,
                label,
                member.display_name.casefold(),
                member.member_id,
            )

        return sorted(found, key=order), note

    def _allowed(self, spec: Kind, ciks: Collection[str] | None) -> set[str]:
        """Member IDs a name of `spec` may resolve to."""

        if ciks is None:
            pool: Iterable[str] = self._members
        else:
            pool = {e.member_id for c in ciks for e in self._edges_by_cik.get(c, ())}
        return {
            m
            for m in pool
            if self._members[m].label in spec.labels
            and self._members[m].role != "anonymous"
        }

    def _partial(self, tokens: tuple[str, ...], allowed: set[str]) -> set[str]:
        """Members with a name holding every query word as a whole token, the
        word before the first one not a negation (`Excluding United States`)."""

        words = [t for t in tokens if t not in _STOP]
        if not words or (len(words) == 1 and len(words[0]) < 3):
            return set()
        pool = (
            set.intersection(*(self._by_token.get(w, set()) for w in words)) & allowed
        )
        found = set()
        for member_id in pool:
            if self._members[member_id].role not in ("entity", "class"):
                continue
            for name in self._names[member_id]:
                if not set(words) <= set(name):
                    continue
                first = min(name.index(w) for w in words)
                if first == 0 or name[first - 1] not in _NEGATION:
                    found.add(member_id)
                    break
        return found

    def company_cik(self, name: str, named: Sequence[tuple[str, str]]) -> str | None:
        """CIK of a company name: among the named (cik, name) first, equal
        then a whole-word prefix either way; then unique in Gold or by ticker."""

        key = normalize_name(name)
        if not key:
            return None

        def prefix(other: str) -> bool:
            return (
                other == key
                or other.startswith(f"{key} ")
                or key.startswith(f"{other} ")
            )

        named_keys = [(cik, normalize_name(n)) for cik, n in named]
        gold_keys = [
            (c.cik, normalize_name(c.company_name)) for c in self._companies.values()
        ]
        tickers = [
            (cik, t.upper()) for cik, p in self._profiles.items() for t in p.tickers
        ]
        for pool, test in (
            (named_keys, key.__eq__),
            (named_keys, prefix),
            (gold_keys, key.__eq__),
            (gold_keys, prefix),
            (tickers, name.strip().upper().__eq__),
        ):
            hits = list(dict.fromkeys(cik for cik, other in pool if test(other)))
            if len(hits) == 1 or (hits and pool is named_keys):
                return hits[0]
        return None

    # Passages --------------------------------------------------------------

    def passages(
        self,
        request: Layer1Request,
        metrics: MetricTable | None,
        tickers: Mapping[str, str] | None = None,
    ) -> tuple[list[Passage], list[str]]:
        """Company-facts passages (per kind x named company, then the
        like_company hops), then one cohort or ranking passage; notes. Each
        company-facts call keeps its share of `MAX_ROWS` (at least
        `MIN_SHARE`), the cohort at least `MIN_COHORT_SHARE` lines."""

        labels = (
            wanted_labels(
                request.fiscal_years, request.fiscal_periods, calendar=request.calendar
            )
            if request.fiscal_years
            else []
        )
        ctx = _Context(request, metrics, tickers or {}, labels, [])
        hops: dict[str, str | None] = {}
        for item in request.cohort[:MAX_FILTERS]:
            if item.like_company and item.like_company not in hops:
                cik_x = self.company_cik(item.like_company, request.companies)
                if cik_x is not None and cik_x not in self._companies:
                    ctx.notes.append(
                        f"like_company '{item.like_company}': not in the layer-1 graph"
                    )
                    cik_x = None
                elif cik_x is None:
                    ctx.notes.append(
                        f"like_company '{item.like_company}': no company resolved"
                    )
                hops[item.like_company] = cik_x
        calls = self._calls(ctx, hops)
        cohort = bool(request.cohort) or request.rank_order != "none"
        reserved = MIN_COHORT_SHARE if cohort else 0
        share = max(MIN_SHARE, (MAX_ROWS - reserved) // max(1, len(calls)))
        found = [p for ask, cik in calls if (p := self._facts(ctx, ask, cik, share))]
        if cohort:
            cohort_share = max(MIN_COHORT_SHARE, MAX_ROWS - share * len(calls))
            if passage := self._cohort(ctx, cohort_share, hops):
                found.append(passage)
        return found, list(dict.fromkeys(ctx.notes))

    def _calls(
        self, ctx: _Context, hops: Mapping[str, str | None]
    ) -> list[tuple[FactAsk, str]]:
        """(ask, cik) per fact kind x named company, then per like_company hop."""

        request, calls = ctx.request, []
        for ask in request.facts:
            spec = KINDS.get(ask.kind)
            if spec is None or not spec.facts:
                ctx.notes.append(f"company_facts kind '{ask.kind}' not supported")
                continue
            if not request.companies:
                ctx.notes.append("company_facts: no company resolved")
            for cik, name in request.companies:
                if cik in self._companies:
                    calls.append((ask, cik))
                else:
                    ctx.notes.append(f"{name}: not in the layer-1 graph")
        for item in request.cohort[:MAX_FILTERS]:
            cik_x = hops.get(item.like_company or "")
            if cik_x is None or item.kind not in KINDS or item.kind == "events_8k":
                continue
            kind = item.kind if KINDS[item.kind].facts else "profile"
            if not any(a.kind == kind and c == cik_x and not a.names for a, c in calls):
                calls.append((FactAsk(kind), cik_x))
        return calls

    def _label(self, ctx: _Context, cik: str) -> str:
        """`display_name(SEC name)` plus ` (TICKER)` when a ticker is known."""

        company = self._companies.get(cik)
        name = display_name(company.company_name) if company else cik
        profile = self._profiles.get(cik)
        ticker = (
            profile.tickers[0] if profile and profile.tickers else ctx.tickers.get(cik)
        )
        return f"{name} ({ticker})" if ticker else name

    def _sector(self, cik: str) -> str | None:
        return company_sector(self._profiles.get(cik), self._companies[cik].sic)

    def _facts(
        self, ctx: _Context, ask: FactAsk, cik: str, share: int
    ) -> Passage | None:
        if ask.kind == "profile":
            return self._profile(ctx, cik)
        if ask.kind == "events_8k":
            return self._events_passage(ctx, ask, cik, share)
        return self._member_facts(ctx, ask, cik, share)

    def _profile(self, ctx: _Context, cik: str) -> Passage:
        company, label = self._companies[cik], self._label(ctx, cik)
        co_registrants = "; ".join(
            display_name(self._companies[r.cik].company_name)
            if r.cik in self._companies
            else r.cik
            for r in self._co_registrants.get(cik, ())
        )
        if cik not in self._profiles:
            ctx.notes.append(f"{label}: {SECTOR_FROM_SIC}")
        cells = [
            label,
            cik,
            company.sic,
            company.sic_description,
            self._sector(cik),
            company.state_of_incorporation,
            str(company.fiscal_year_end_month),
            co_registrants,
        ]
        line = " | ".join(cell or NONE for cell in cells)
        return _passage(label, cik, "profile", [PROFILE_HEADER, line], "")

    def _event_spans(self, ctx: _Context, cik: str) -> list[Span] | None:
        """Filing-date windows of an 8-K ask (None = any): named months
        (contiguous min..max, exact), else each asked period, fiscal by the
        company's calendar or calendar."""

        request = ctx.request
        months = [m for m in request.filed_months if _MONTH.fullmatch(m)]
        if months and (span := _month_span(months)):
            return [span]
        if not ctx.labels:
            return None
        company, spans = self._companies[cik], []
        for label in ctx.labels:
            year, period, calendar = _parse_label(label)
            if calendar:
                window = calendar_span(PeriodAsk(year, period, calendar=True))
                spans.append(Span(window.start, window.end))
            else:
                end_month, offset = (
                    company.fiscal_year_end_month,
                    company.fiscal_year_offset,
                )
                spans.append(fiscal_window(end_month, offset, year, period, 0))
        return spans

    def _matched_events(
        self, ctx: _Context, cik: str, codes: Collection[str]
    ) -> list[_Event]:
        spans = self._event_spans(ctx, cik)
        return [
            e
            for e in self._events.get(cik, ())
            if (not codes or item_code(e.item) in codes)
            and _in_spans(e.filing_date, spans)
        ]

    def _events_passage(
        self, ctx: _Context, ask: FactAsk, cik: str, share: int
    ) -> Passage | None:
        label = self._label(ctx, cik)
        codes = {c for n in ask.names if (c := item_code(n))}
        events = self._matched_events(ctx, cik, codes)
        if not events:
            ctx.notes.append(f"{label}: no 8-K items in the window")
            return None
        total = len(events)
        if total > share:
            ctx.notes.append(f"{label}: 8-K items cut to {share} of {total}")
            events = events[:share]
        lines = [f"{total} 8-K items in the window", EVENTS_HEADER]
        for event in events:
            code = item_code(event.item) or event.item
            title = EVENT_ITEMS.get(code, NONE)
            url = _sec_url(event.cik, event.filing_id)
            lines.append(f"{event.filing_date} | {code} | {title} | {url}")
        return _passage(
            label, cik, "events_8k", lines, _sec_url(cik, events[0].filing_id)
        )

    # Member periods (R2, R3, R4) -------------------------------------------

    def _member_values(self, ctx: _Context, member_id: str, cik: str) -> list[_Value]:
        """Value rows of a member for one company, oldest period end first."""

        per_cik = ctx.values.get(member_id)
        if per_cik is None:
            per_cik = defaultdict(list)
            if span := self._value_index.get(member_id):
                rows = self._values.slice(span[0], span[1] - span[0]).to_pylist()
                for r in rows:
                    row = MetricRow(*(r[f] for f in MetricRow._fields))
                    per_cik[r["cik"]].append(_Value(r["metric"], row))
                for values in per_cik.values():
                    values.sort(key=lambda v: v.row.period_end)
            ctx.values[member_id] = per_cik
        return per_cik.get(cik, [])

    def _label_end(self, ctx: _Context, cik: str, label: str) -> date:
        """Period end of an asked label for a company: its first FY_END_METRICS
        total row of that label, else the end of the fiscal or calendar window."""

        if (cik, label) in ctx.ends:
            return ctx.ends[cik, label]
        year, period, calendar = _parse_label(label)
        company = self._companies[cik]
        end_month, offset = company.fiscal_year_end_month, company.fiscal_year_offset
        ends: dict[str, date] = {}
        if ctx.metrics is not None:
            rows = (
                (m, ctx.metrics.value(cik, m, (year,), (period,), calendar=calendar))
                for m in FY_END_METRICS
            )
            ends = {m: row.period_end for m, row in rows if row is not None}
        if not calendar and period == "FY":
            end = fy_period_end(ends, end_month, offset, year)
        elif ends:
            end = next(iter(ends.values()))
        elif calendar:
            end = calendar_span(PeriodAsk(year, period, calendar=True)).end
        else:
            end = fiscal_window(end_month, offset, year, period, 0).end
        ctx.ends[cik, label] = end
        return end

    def _qualifies(self, ctx: _Context, edge: _Edge) -> list[str]:
        """Asked labels an edge qualifies for: a value row of that label for
        members with values (R2), else coverage of the label's end (R3)."""

        if not ctx.labels:
            return []
        if self._members[edge.member_id].label in VALUE_LABELS:
            values = self._member_values(ctx, edge.member_id, edge.cik)
            return [w for w in ctx.labels if any(matches(v.row, w) for v in values)]
        return [
            w
            for w in ctx.labels
            if covers(
                edge.first_period_end,
                edge.last_period_end,
                self._label_end(ctx, edge.cik, w),
            )
        ]

    def _active(self, ctx: _Context, edge: _Edge) -> bool:
        """In a cohort: qualifies for an asked label, else covers the
        company's latest period end of that edge type."""

        if ctx.labels:
            return bool(self._qualifies(ctx, edge))
        latest = self._latest[edge.cik, edge.edge]
        return covers(edge.first_period_end, edge.last_period_end, latest)

    def _pick(
        self, ctx: _Context, values: Sequence[_Value], metric: str
    ) -> _Value | None:
        """Row of `metric` for the latest asked label, else the newest row
        of the asked periods (FY when none)."""

        rows = [v for v in values if v.metric == metric]
        if ctx.labels:
            latest = max(ctx.labels, key=label_order)
            return next((v for v in reversed(rows) if matches(v.row, latest)), None)
        periods = ctx.request.fiscal_periods or ("FY",)
        return next((v for v in reversed(rows) if v.row.fiscal_period in periods), None)

    def _member_value(self, ctx: _Context, edge: _Edge) -> _Value | None:
        """Value cell row: the first asked metric with rows for this member,
        else revenue."""

        if self._members[edge.member_id].label not in VALUE_LABELS:
            return None
        values = self._member_values(ctx, edge.member_id, edge.cik)
        have = {v.metric for v in values}
        metric = next((m for m in ctx.request.metrics if m in have), "revenue")
        return self._pick(ctx, values, metric)

    def _fy_range(self, ctx: _Context, edge: _Edge) -> tuple[str, str]:
        """`first FY` and `last FY` cells (R4)."""

        member = self._members[edge.member_id]
        if member.label in VALUE_LABELS:
            years = [
                v.row.fiscal_year
                for v in self._member_values(ctx, edge.member_id, edge.cik)
                if v.row.fiscal_period == "FY"
            ]
            if not years:
                return NONE, NONE
            return fiscal_text(min(years), "FY"), fiscal_text(max(years), "FY")
        company = self._companies[edge.cik]
        end_month, offset = company.fiscal_year_end_month, company.fiscal_year_offset
        first = fiscal_label(edge.first_period_end, end_month, offset)
        last = fiscal_label(edge.last_period_end, end_month, offset)
        return fiscal_text(*first), fiscal_text(*last)

    # Company facts of member kinds -------------------------------------------

    def _fact_edges(
        self, ctx: _Context, ask: FactAsk, cik: str, label: str
    ) -> list[_Edge]:
        """The company's edges of the kind, or to the members its names
        resolve to (whatever the edge, R23)."""

        own = self._edges_by_cik.get(cik, [])
        if not ask.names:
            edges = [e for e in own if e.edge in KINDS[ask.kind].edges]
            if not edges:
                ctx.notes.append(f"{label}: no {ask.kind} in the XBRL graph")
            return edges
        wanted: set[str] = set()
        for name in ask.names:
            found, note = self.resolve(ask.kind, name, [cik])
            if note:
                ctx.notes.append(f"{label}: {note}")
            wanted |= {m.member_id for m in found}
        return [e for e in own if e.member_id in wanted]

    def _member_line(self, ctx: _Context, edge: _Edge, value: _Value | None) -> str:
        member = self._members[edge.member_id]
        shared = member.member_id.startswith(_SHARED)
        node = f"{member.label} {member.member_id}" if shared else member.label
        first_fy, last_fy = self._fy_range(ctx, edge)
        cells = [
            member.display_name,
            node,
            member.role,
            str(edge.first_period_end),
            str(edge.last_period_end),
            first_fy,
            last_fy,
            str(edge.filings),
            _value_text(value, label=True) if value else NONE,
            ", ".join(self._qualifies(ctx, edge)) or NONE,
        ]
        return " | ".join(cells)

    def _member_facts(
        self, ctx: _Context, ask: FactAsk, cik: str, share: int
    ) -> Passage | None:
        """Member lines: rows qualifying for an asked label first, then role,
        newest last period end, filings, name."""

        label = self._label(ctx, cik)
        edges = self._fact_edges(ctx, ask, cik, label)
        if not edges:
            return None

        def order(edge: _Edge) -> tuple[bool, int, int, int, str, str]:
            member = self._members[edge.member_id]
            unasked = bool(ctx.labels) and not self._qualifies(ctx, edge)
            role = _ROLE_ORDER.get(member.role, len(_ROLE_ORDER))
            day, name = (
                -edge.last_period_end.toordinal(),
                member.display_name.casefold(),
            )
            return unasked, role, day, -edge.filings, name, member.member_id

        edges.sort(key=order)
        if len(edges) > share:
            ctx.notes.append(
                f"{label}: XBRL graph {ask.kind} lines cut to {share} of {len(edges)}"
            )
            edges = edges[:share]
        values = [self._member_value(ctx, e) for e in edges]
        if "Q4" in ctx.request.fiscal_periods and any(
            v is None and self._members[e.member_id].label in VALUE_LABELS
            for e, v in zip(edges, values, strict=True)
        ):
            ctx.notes.append(Q4_NOTE)
        lines = [MEMBER_HEADER] + [
            self._member_line(ctx, e, v) for e, v in zip(edges, values, strict=True)
        ]
        rows = [v.row for v in values if v is not None]
        newest = max(
            rows, key=lambda r: (r.period_end, r.source_filing_id), default=None
        )
        sec_url = _sec_url(cik, newest.source_filing_id) if newest else ""
        return _passage(label, cik, ask.kind, lines, sec_url)

    # Cohort ----------------------------------------------------------------

    def _condition(
        self, ctx: _Context, item: CohortFilter, hops: Mapping[str, str | None]
    ) -> _Condition | None:
        """A cohort condition resolved to universe CIKs; None (with a note)
        when nothing it names resolves, so no list is shown."""

        spec = KINDS.get(item.kind)
        if spec is None or not spec.cohort:
            ctx.notes.append(f"cohort kind '{item.kind}' not supported")
            return None
        cik_x = hops.get(item.like_company) if item.like_company else None
        if item.like_company and cik_x is None:
            return None  # noted when the hop was resolved
        build = {
            "sector": self._sector_condition,
            "industry": self._industry_condition,
            "events_8k": self._events_condition,
        }.get(item.kind)
        if build is not None:
            return build(ctx, item, cik_x)
        if cik_x is not None:
            return self._like_condition(ctx, item, cik_x)
        return self._names_condition(ctx, item)

    def _sector_condition(
        self, ctx: _Context, item: CohortFilter, cik_x: str | None
    ) -> _Condition | None:
        if cik_x is not None:
            wanted = {s} if (s := self._sector(cik_x)) else set()
            what = f"same as {self._label(ctx, cik_x)}"
        else:
            wanted = {s for n in item.names if (s := sector_name(n))}
            what = ", ".join(sorted(wanted))
        if not wanted:
            ctx.notes.append(f"sector {list(item.names)}: no known sector")
            return None
        evidence = {
            cik: sector
            for cik in self._universe
            if cik != cik_x and (sector := self._sector(cik)) in wanted
        }
        return _Condition("sector", f"sector: {what}", f"sector = {what}", evidence)

    def _industry_condition(
        self, ctx: _Context, item: CohortFilter, cik_x: str | None
    ) -> _Condition | None:
        if cik_x is not None:
            sic = self._companies[cik_x].sic
            prefixes: tuple[str, ...] = (sic,) if sic else ()
            what = f"same as {self._label(ctx, cik_x)}"
        else:
            prefixes = sic_codes(item.names)
            what = ", ".join(prefixes)
        if not prefixes:
            ctx.notes.append(f"industry {list(item.names)}: no SIC code")
            return None
        evidence = {}
        for cik in self._universe:
            company = self._companies[cik]
            if cik != cik_x and company.sic and company.sic.startswith(prefixes):
                evidence[cik] = f"{company.sic} {company.sic_description or ''}".strip()
        return _Condition(
            "industry", f"industry: {what}", f"industry = {what}", evidence
        )

    def _events_condition(
        self, ctx: _Context, item: CohortFilter, cik_x: str | None
    ) -> _Condition | None:
        if cik_x is not None:
            ctx.notes.append("events_8k: like_company not supported")
            return None
        codes = sorted({c for n in item.names if (c := item_code(n))})
        if not codes:
            ctx.notes.append(f"events_8k {list(item.names)}: no 8-K item code")
            return None
        evidence = {}
        for cik in self._universe:
            events = self._matched_events(ctx, cik, codes)
            if not events:
                continue
            cells = []
            for code in codes:
                days = [str(e.filing_date) for e in events if item_code(e.item) == code]
                if days:
                    shown = ", ".join(days[:EVIDENCE_MEMBERS])
                    more = ", …" if len(days) > EVIDENCE_MEMBERS else ""
                    cells.append(f"{code} ×{len(days)} ({shown}{more})")
            evidence[cik] = "; ".join(cells)
        what = ", ".join(codes)
        return _Condition(
            "events_8k", f"events_8k: {what}", f"events_8k = {what}", evidence
        )

    def _member_evidence(
        self,
        ctx: _Context,
        found: Mapping[str, MemberMatch],
        exclude: str | None,
    ) -> dict[str, list[tuple[MemberMatch, _Edge]]]:
        """Universe CIKs with an active edge to a matched member."""

        per_cik: dict[str, list[tuple[MemberMatch, _Edge]]] = defaultdict(list)
        for member_id, match in found.items():
            for edge in self._edges_by_member.get(member_id, ()):
                if (
                    edge.cik != exclude
                    and edge.cik in self._universe_set
                    and self._active(ctx, edge)
                ):
                    per_cik[edge.cik].append((match, edge))
        return per_cik

    def _evidence_cell(
        self, items: Sequence[tuple[MemberMatch, _Edge]], prefix: str
    ) -> str:
        """Up to EVIDENCE_MEMBERS matched members (`name [Label] first..last`), `+n`."""

        def order(item: tuple[MemberMatch, _Edge]) -> tuple[bool, str, str]:
            member = self._members[item[0].member_id]
            return not item[0].exact, member.display_name.casefold(), member.member_id

        ranked = sorted(items, key=order)
        cells = []
        for match, edge in ranked[:EVIDENCE_MEMBERS]:
            member = self._members[match.member_id]
            span = f"{edge.first_period_end}..{edge.last_period_end}"
            cells.append(f"{member.display_name} [{member.label}] {span}")
        more = (
            f" +{len(ranked) - EVIDENCE_MEMBERS}"
            if len(ranked) > EVIDENCE_MEMBERS
            else ""
        )
        return prefix + "; ".join(cells) + more

    def _names_condition(self, ctx: _Context, item: CohortFilter) -> _Condition | None:
        found: dict[str, MemberMatch] = {}
        for name in item.names:
            matched, note = self.resolve(item.kind, name)
            if note:
                ctx.notes.append(note)
            for match in matched:
                found.setdefault(match.member_id, match)
        if not found:
            return None
        per_cik = self._member_evidence(ctx, found, None)
        names = ", ".join(item.names)
        shown = "; ".join(
            self._members[m].display_name for m in list(found)[:MAX_NAMES]
        )
        more = f"; +{len(found) - MAX_NAMES}" if len(found) > MAX_NAMES else ""
        valued = bool(set(KINDS[item.kind].labels) & VALUE_LABELS)
        return _Condition(
            item.kind,
            f"{item.kind}: {names}",
            f"{item.kind} = {names} ({shown}{more})",
            {cik: self._evidence_cell(items, "") for cik, items in per_cik.items()},
            {cik: [m for m, _ in items] for cik, items in per_cik.items()}
            if valued
            else None,
        )

    def _like_condition(
        self, ctx: _Context, item: CohortFilter, cik_x: str
    ) -> _Condition | None:
        """The same members as company X: shared nodes directly, company-scoped
        members by X's member names (approximate, noted)."""

        label_x = self._label(ctx, cik_x)
        own = sorted(
            (
                e
                for e in self._edges_by_cik.get(cik_x, ())
                if e.edge in KINDS[item.kind].edges and self._active(ctx, e)
            ),
            key=lambda e: e.member_id,
        )
        if not own:
            ctx.notes.append(f"{item.kind}: {label_x} has none in the period")
            return None
        found: dict[str, MemberMatch] = {}
        for edge in own:
            member = self._members[edge.member_id]
            if member.cik is None:
                found[member.member_id] = MemberMatch(member.member_id, True)
                continue
            ctx.notes.append(f"{item.kind}: like_company by name (approximate)")
            for match in self.resolve(item.kind, member.display_name)[0]:
                found.setdefault(match.member_id, match)
        per_cik = self._member_evidence(ctx, found, cik_x)
        prefix = f"same as {label_x}: "
        shown = "; ".join(self._members[e.member_id].display_name for e in own)
        return _Condition(
            item.kind,
            f"{item.kind}: same as {label_x}",
            f"{item.kind} = same as {label_x} ({shown})",
            {cik: self._evidence_cell(items, prefix) for cik, items in per_cik.items()},
        )

    def _best_value(
        self, ctx: _Context, cik: str, condition: _Condition, metric: str
    ) -> tuple[_Value, str] | None:
        """Value of the best matched member (exact, label order, larger
        value, member_id) and its name; never a sum."""

        labels = KINDS[condition.kind].labels
        best: tuple[tuple[bool, int, bool, float, str], _Value | None, str] | None = (
            None
        )
        for match in (condition.members or {}).get(cik, ()):
            member = self._members[match.member_id]
            value = self._pick(
                ctx, self._member_values(ctx, match.member_id, cik), metric
            )
            amount = -value.row.value if value else math.inf
            key = (
                not match.exact,
                labels.index(member.label),
                value is None,
                amount,
                member.member_id,
            )
            if best is None or key < best[0]:
                best = (key, value, member.display_name)
        if best is None or best[1] is None:
            return None
        return best[1], best[2]

    def _period_text(self, ctx: _Context) -> str:
        request = ctx.request
        text = (
            f"period {', '.join(ctx.labels)} ({'calendar' if request.calendar else 'fiscal'})"
            if ctx.labels
            else "period latest"
        )
        months = sorted(m for m in request.filed_months if _MONTH.fullmatch(m))
        if months:
            text += f"; 8-Ks filed {months[0]}..{months[-1]}"
        return text

    def _cohort(
        self, ctx: _Context, share: int, hops: Mapping[str, str | None]
    ) -> Passage | None:
        conditions = []
        for item in ctx.request.cohort[:MAX_FILTERS]:
            condition = self._condition(ctx, item, hops)
            if condition is None:
                ctx.notes.append(
                    f"cohort: {item.kind} condition unresolved, no company list"
                )
                return None
            conditions.append(condition)
        request = ctx.request
        named = [c for c, _ in request.companies if c in self._companies]
        ciks = set(self._universe)
        texts = "none (all universe companies)"
        if not conditions and request.rank_order != "none" and len(named) >= 2:
            # A ranking of named companies only, not of the whole universe.
            ciks = set(named)
            texts = "named companies only"
        for condition in conditions:
            ciks &= condition.evidence.keys()
        if self._sector_source == SECTOR_FROM_SIC:
            ctx.notes.append(SECTOR_FROM_SIC)
        texts = " AND ".join(c.text for c in conditions) or texts
        preamble = (
            f"conditions: {texts}; {self._period_text(ctx)}; {self._sector_source}"
        )
        if request.rank_order != "none" and not request.metrics:
            ctx.notes.append("rank needs a metric: dropped")
        elif request.rank_order != "none":
            return self._ranking(ctx, conditions, sorted(ciks), preamble, share)
        return self._listing(ctx, conditions, sorted(ciks), preamble, share)

    def _listing(
        self,
        ctx: _Context,
        conditions: list[_Condition],
        ciks: list[str],
        preamble: str,
        share: int,
    ) -> Passage:
        """Cohort lines: companies with a value first (value desc), then by name."""

        valued = next((c for c in conditions if c.members is not None), None)
        metric = ctx.request.metrics[0] if ctx.request.metrics else "revenue"
        values = {
            cik: self._best_value(ctx, cik, valued, metric) if valued else None
            for cik in ciks
        }

        def order(cik: str) -> tuple[bool, float, str, str]:
            got = values[cik]
            amount = -got[0].row.value if got else 0.0
            return got is None, amount, self._label(ctx, cik).casefold(), cik

        ciks.sort(key=order)
        header = " | ".join(
            [*COHORT_HEAD, *(c.header for c in conditions), *COHORT_TAIL]
        )
        lines = [
            preamble,
            (
                f"{len(ciks)} companies match; {min(share, len(ciks))} shown"
                if ciks
                else "0 companies match"
            ),
            header,
        ]
        for cik in ciks[:share]:
            got = values[cik]
            company = self._companies[cik]
            period = ", ".join(ctx.labels) or NONE
            cell = NONE
            if got:
                row = got[0].row
                period = fiscal_text(row.fiscal_year, row.fiscal_period)
                cell = f"{_value_text(got[0], label=False)} ({got[1]})"
            evidence = [c.evidence[cik] for c in conditions]
            cells = [
                self._label(ctx, cik),
                company.sic or NONE,
                self._sector(cik) or NONE,
            ]
            lines.append(" | ".join([*cells, *evidence, period, cell]))
        rest = [self._label(ctx, cik) for cik in ciks[share:]]
        if rest:
            ctx.notes.append(
                f"cohort: {len(ciks)} companies match; {share} detailed,"
                f" {min(len(rest), NAMES_TAIL)} names only"
            )
        if valued and "Q4" in ctx.request.fiscal_periods and None in values.values():
            ctx.notes.append(Q4_NOTE)
        return _passage("Companies", "", "cohort", lines + _tail(rest), "")

    def _rank_value(
        self, ctx: _Context, cik: str, valued: _Condition | None, metric: str
    ) -> tuple[_Value, str] | None:
        """Ranked value: the matched member's (member_value) or the company total."""

        if valued is not None:
            return self._best_value(ctx, cik, valued, metric)
        if ctx.metrics is None:
            return None
        request = ctx.request
        if ctx.labels:
            year, period, calendar = _parse_label(max(ctx.labels, key=label_order))
            row = ctx.metrics.value(cik, metric, (year,), (period,), calendar=calendar)
        else:
            row = ctx.metrics.value(
                cik, metric, (), request.fiscal_periods, calendar=request.calendar
            )
        return (_Value(metric, row), "") if row else None

    def _ranking(
        self,
        ctx: _Context,
        conditions: list[_Condition],
        ciks: list[str],
        preamble: str,
        share: int,
    ) -> Passage:
        request = ctx.request
        metric = request.metrics[0]
        member_basis = request.rank_basis == "member_value"
        valued = next((c for c in conditions if c.members is not None), None)
        valued = valued if member_basis else None
        latest = max(ctx.labels, key=label_order) if ctx.labels else "latest"
        if len(ctx.labels) > 1:
            ctx.notes.append(f"ranking uses the latest asked period: {latest}")
        if ctx.metrics is None and valued is None:
            ctx.notes.append("ranking: no metric table")
        found = {cik: self._rank_value(ctx, cik, valued, metric) for cik in ciks}
        got = {cik: value for cik, value in found.items() if value}
        ranked = list(got)
        missing = [cik for cik in ciks if cik not in got]
        sign = -1 if request.rank_order == "highest" else 1

        def order(cik: str) -> tuple[float, str, str]:
            value = got[cik][0].row.value
            return sign * value, self._label(ctx, cik).casefold(), cik

        ranked.sort(key=order)
        years = {v[0].row.fiscal_year for v in got.values() if v}
        if not ctx.labels and len(years) > 1:
            ctx.notes.append(
                f"latest fiscal years differ: FY{min(years)}-FY{max(years)}"
            )
        shown = request.rank_limit + 3 if request.rank_limit else share
        basis = "matched member value" if valued else "company total"
        lines = [
            (
                f"{preamble}; ranked by {metric} {latest} ({basis}),"
                f" {request.rank_order} first"
            ),
            (
                f"{len(ciks)} companies match; {len(ranked)} with a value;"
                f" {len(missing)} companies have no {metric} for {latest}"
                if ciks
                else "0 companies match"
            ),
            " | ".join([*RANK_HEAD, *(c.header for c in conditions), *RANK_TAIL]),
        ]
        for rank, cik in enumerate(ranked[:shown], start=1):
            value, member = got[cik]
            name = f"{metric} ({member})" if member else metric
            evidence = [c.evidence[cik] for c in conditions]
            sic = self._companies[cik].sic or NONE
            row_text = metric_line(name, value.row, first_reported=False)
            lines.append(
                " | ".join([str(rank), self._label(ctx, cik), sic, *evidence, row_text])
            )
        rest = [self._label(ctx, cik) for cik in ranked[shown:] + missing]
        if len(ranked) > shown:
            ctx.notes.append(
                f"cohort: {len(ciks)} companies match; {shown} detailed,"
                f" {min(len(rest), NAMES_TAIL)} names only"
            )
        return _passage("Companies", "", "ranking", lines + _tail(rest), "")
