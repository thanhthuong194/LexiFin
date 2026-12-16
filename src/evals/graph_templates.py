"""Graph eval templates (`--plan v2graph`): each turns params into a
`GraphAnswer` computed from layer 1, or None when a rule rejects it.
`answer_for` is shared by the sampler and `check_testset` (drift check).

Rules: docs/plans/graphrag_layer1_retrieval_eval_spec.md Part 0 and
Appendix B §2. Company-set templates sort every cohort company into a state
(yes / no / ambiguous / unknown): answer = yes, cohort = yes + no, excluded =
ambiguous + unknown.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from functools import cache
from itertools import pairwise
from typing import Literal
from weakref import WeakKeyDictionary

from pydantic import ValidationError

from src.data_pipeline.pipelines.graph_rag.rules import load_rules
from src.evals.graph_data import (
    AUDITOR_SHORT,
    EIGHT_K_ITEMS,
    EXCHANGE_NAMES,
    GEO_ALIASES,
    GEO_VI,
    USABLE_LABELS,
    Directory,
    EdgeRow,
    EventRow,
    GraphTables,
    MemberRow,
    ValueRow,
    clean_name,
    fy_source_filing,
    member_names,
    name_key,
    usable_member,
)
from src.evals.sampling_facts import growth, percent, plain
from src.evals.testset import (
    AnswerItem,
    CompanyRef,
    GraphAnswer,
    GraphRow,
    GraphShape,
    QuestionType,
)
from src.rag_engine.layer1_terms import (
    EVENT_ITEMS,
    FY_END_METRICS,
    covers,
    fiscal_label,
    fiscal_text,
    fy_period_end,
    item_code,
    member_preference,
)
from src.rag_engine.universe import display_name

# --- bounds (B §2.5) -----------------------------------------------------------------

COHORT_MIN, COHORT_MAX = 5, 40  # universe companies in yes + no
SET_MIN, SET_MAX = 2, 15  # company sets
SET_MAX_SHARE = 0.6  # answer / cohort: "name them all" must not win
MEMBER_SET_MIN, MEMBER_SET_MAX = 2, 12
TOP_K = (3, 4, 5)
RANK_GAP = Decimal("0.01")  # adjacent ranked values, k vs k+1 included
TREND_MIN = Decimal(5)  # |growth| first -> last in percent
FIRST_SEEN_MARGIN = 2  # fiscal years of same-label rows before a first-seen year
MAX_ANCHOR_USES = 2  # a company names at most 2 questions
MAX_COHORT_USES = 2
SEGMENT_SUM_TOLERANCE = Decimal("0.01")
EXCLUDED_MAX_SHARE = 0.3
RESTATED_SHARE = 0.005  # |value / first reported - 1| above this is restated
LISTING_WINDOW = timedelta(days=120)  # current listings end this close to the latest
QUARTER_SLACK = timedelta(days=3)  # an 8-K quarter needs data up to its end - 3 d
MAX_DISTRACTORS = 5
NAMED_RANKING_SIZES = (4, 3)
NAMED_RANKING_OFFSETS = 3  # picks per (sector, metric, year)
ASC_SHARE = 0.25  # cohort_top: "lowest" on at most this share of its quota

RARE_ITEMS = frozenset(
    {
        "1.01",
        "1.02",
        "1.05",
        "2.01",
        "2.03",
        "2.05",
        "2.06",
        "3.01",
        "4.01",
        "5.01",
        "5.02",
        "5.03",
        "5.07",
    }
)
COMMON_ITEMS = frozenset({"2.02", "7.01", "8.01"})
SKIPPED_ITEMS = frozenset({"9.01"})
RANK_METRICS = (
    "revenue",
    "net_income",
    "operating_cash_flow",
    "total_assets",
    "rd_expense",
    "capex",
    "buybacks",
    "dividends_paid",
    "long_term_debt",
    "eps_diluted",
    "goodwill",
)
ASC_METRICS = frozenset({"net_income", "long_term_debt", "capex"})
TREND_METRICS = (*RANK_METRICS, "gross_profit", "operating_income")
# Fallback concepts mean something else: compare only first-concept rows.
SAME_MEANING_METRICS = frozenset(
    {"cash", "equity", "operating_expenses", "accounts_receivable"}
)
METRIC_WORDS = {
    "revenue": "revenue",
    "net_income": "net income",
    "operating_cash_flow": "operating cash flow",
    "total_assets": "total assets",
    "rd_expense": "R&D expense",
    "capex": "capital expenditures",
    "buybacks": "share buybacks",
    "dividends_paid": "dividends paid",
    "long_term_debt": "long-term debt",
    "eps_diluted": "diluted EPS",
    "goodwill": "goodwill",
    "gross_profit": "gross profit",
    "operating_income": "operating income",
}
# Countries country templates ask about (Vietnamese names known), not US.
COUNTRIES = tuple(sorted(iso for iso in GEO_VI if iso != "US"))
_MONTHS = ("January", "April", "July", "October")
_MONTHS_END = ("March", "June", "September", "December")
_DERIVED = frozenset({"predicate", "split_adjusted"})

State = Literal["yes", "no", "ambiguous", "unknown"]
Judged = tuple[State, tuple[GraphRow, ...]]  # state and its evidence rows


@cache
def _first_concepts() -> dict[str, str]:
    return {metric.metric: metric.concepts[0] for metric in load_rules().metrics}


@cache
def _geo_names() -> dict[str, str]:
    names = load_rules().geo_names
    return {
        code: name
        for (vocabulary, code), name in names.items()
        if vocabulary == "country"
    }


def country_name(iso: str) -> str:
    return _geo_names().get(iso, iso)


# --- periods ---------------------------------------------------------------------------


def fy_end(tables: GraphTables, cik: str, fy: int) -> date:
    """Period end of the company's fiscal year `fy` (R3, `fy_period_end`)."""

    company = tables.companies[cik]
    ends = {
        metric: row.period_end
        for metric in FY_END_METRICS
        if (row := tables.metrics.get((cik, None, metric, fy, "FY"))) is not None
    }
    return fy_period_end(ends, company.fy_end_month, company.fy_offset, fy)


def covering(tables: GraphTables, cik: str, fy: int, edge: str) -> list[EdgeRow]:
    """The company's `edge` edges covering its FY `fy` period end."""

    end = fy_end(tables, cik, fy)
    return [
        e
        for e in tables.edges_of.get(cik, ())
        if e.edge == edge and covers(e.first_period_end, e.last_period_end, end)
    ]


def fy_years(tables: GraphTables, cik: str) -> tuple[int, ...]:
    """Fiscal years with an FY total row of FY_END_METRICS."""

    return tables.total_years.get(cik, ())


def _label(tables: GraphTables, cik: str, day: date) -> str:
    company = tables.companies[cik]
    return fiscal_text(*fiscal_label(day, company.fy_end_month, company.fy_offset))


def quarter_span(quarter: str) -> tuple[date, date]:
    """`2024-Q1` -> (2024-01-01, 2024-03-31)."""

    year, number = int(quarter[:4]), int(quarter[-1])
    start = date(year, 3 * number - 2, 1)
    end = date(year + number // 4, 3 * number % 12 + 1, 1) - timedelta(days=1)
    return start, end


def quarter_of(day: date) -> str:
    return f"{day.year}-Q{(day.month - 1) // 3 + 1}"


def quarter_phrase(quarter: str) -> str:
    number = int(quarter[-1])
    months = f"{_MONTHS[number - 1]}–{_MONTHS_END[number - 1]}"
    return f"Q{number} {quarter[:4]} ({months}, calendar)"


def quarter_ready(tables: GraphTables, quarter: str) -> bool:
    """Whether the corpus's last filing date reaches the quarter end - 3 days."""

    last = tables.last_filing_date
    return last is not None and last >= quarter_span(quarter)[1] - QUARTER_SLACK


def _codes(events: Sequence[EventRow]) -> dict[str, list[EventRow]]:
    found: dict[str, list[EventRow]] = {}
    for event in events:
        code = item_code(event.item)
        if code is not None and code not in SKIPPED_ITEMS:
            found.setdefault(code, []).append(event)
    return found


def _quarter_events(tables: GraphTables, cik: str, quarter: str) -> list[EventRow]:
    start, end = quarter_span(quarter)
    return [e for e in tables.events_of.get(cik, ()) if start <= e.filing_date <= end]


# --- values ----------------------------------------------------------------------------


def amount(row: ValueRow) -> Decimal:
    return Decimal(repr(row.value))


def _moved(row: ValueRow) -> bool:
    first = row.value_first_reported
    if first == 0:
        return row.value != 0
    return abs(row.value / first - 1) > RESTATED_SHARE


def restated(row: ValueRow) -> bool:
    """A USD value changed since first reported (per-share and share values
    change with splits, so they are never restated here)."""

    return row.unit == "USD" and _moved(row)


def split_adjusted(rows: Sequence[ValueRow]) -> bool:
    return any(row.unit != "USD" and _moved(row) for row in rows)


def same_meaning(metric: str, rows: Sequence[ValueRow]) -> bool:
    """Rows comparable across companies: metrics whose fallback concepts mean
    something else need the first concept on every row."""

    if metric not in SAME_MEANING_METRICS:
        return True
    first = _first_concepts().get(metric)
    return all(row.concept == first for row in rows)


def apart(one: Decimal, other: Decimal) -> bool:
    high = max(abs(one), abs(other))
    return high > 0 and abs(one - other) >= RANK_GAP * high


def _gapped(values: Sequence[Decimal]) -> bool:
    return all(apart(a, b) for a, b in pairwise(values))


# --- rows and items ----------------------------------------------------------------------


@dataclass
class _Rows:
    rows: list[GraphRow] = field(default_factory=list)

    def add(self, row: GraphRow) -> int:
        if row in self.rows:
            return self.rows.index(row)
        self.rows.append(row)
        return len(self.rows) - 1


def member_row(member: MemberRow) -> GraphRow:
    return GraphRow(
        table="members",
        key={"member_id": member.member_id},
        shown={
            "display_name": member.display_name,
            "label": member.label,
            "role": member.role,
        },
    )


def edge_row(tables: GraphTables, edge: EdgeRow) -> GraphRow:
    member = tables.members.get(edge.member_id)
    return GraphRow(
        table="company_members",
        key={"cik": edge.cik, "member_id": edge.member_id},
        shown={
            "edge": edge.edge,
            "member": member.display_name if member else edge.member_id,
            "first_period_end": edge.first_period_end.isoformat(),
            "last_period_end": edge.last_period_end.isoformat(),
            "first_fiscal": _label(tables, edge.cik, edge.first_period_end),
            "last_fiscal": _label(tables, edge.cik, edge.last_period_end),
            "filings": str(edge.filings),
        },
    )


def value_row(tables: GraphTables, row: ValueRow) -> GraphRow:
    member = tables.members.get(row.member_id) if row.member_id else None
    return GraphRow(
        table="metric_values",
        key={
            "cik": row.cik,
            "member_id": row.member_id or "",
            "metric": row.metric,
            "fiscal_year": str(row.fiscal_year),
            "fiscal_period": row.fiscal_period,
        },
        shown={
            "member": member.display_name if member else "company total",
            "metric": row.metric,
            "fiscal_label": fiscal_text(row.fiscal_year, row.fiscal_period),
            "period_end": row.period_end.isoformat(),
            "value": plain(amount(row)),
            "unit": row.unit,
            "concept": row.concept,
        },
    )


def event_row(event: EventRow) -> GraphRow:
    code = item_code(event.item) or event.item
    return GraphRow(
        table="filing_events",
        key={"filing_id": event.filing_id, "item": event.item},
        shown={
            "filing_date": event.filing_date.isoformat(),
            "item": code,
            "title": EVENT_ITEMS.get(code, ""),
        },
    )


def _names(label: str, *names: str) -> tuple[str, ...]:
    seen = {name_key(label)}
    kept: list[str] = []
    for name in names:
        key = name_key(name)
        if key and key not in seen:
            seen.add(key)
            kept.append(name)
    return tuple(kept)


def company_item(
    directory: Directory,
    cik: str,
    rows: tuple[int, ...],
    *,
    value: ValueRow | None = None,
    period: str | None = None,
) -> AnswerItem:
    ref = directory.refs[cik]
    label = directory.display[cik]
    return AnswerItem(
        kind="company",
        label=label,
        names=_names(label, ref.name, *ref.tickers, *ref.aliases),
        company=ref,
        value=plain(amount(value)) if value else None,
        unit=value.unit if value else None,
        period=period,
        rows=rows,
    )


def member_item(
    member: MemberRow, company: CompanyRef, rows: tuple[int, ...], period: str | None
) -> AnswerItem:
    label = clean_name(member.display_name)
    return AnswerItem(
        kind="member",
        label=label,
        names=_names(label, *member_names(member)),
        company=company,
        period=period,
        rows=rows,
    )


def auditor_item(
    member: MemberRow,
    company: CompanyRef | None,
    rows: tuple[int, ...],
    period: str | None,
    *,
    hop: bool = False,
) -> AnswerItem:
    label = display_name(member.display_name)
    names = (member.display_name, *member.local_names)
    return AnswerItem(
        kind="auditor",
        label=label,
        names=_names(label, *names, *AUDITOR_SHORT.get(member.member_id, ())),
        company=company,
        period=period,
        hop=hop,
        rows=rows,
    )


def exchange_item(
    member: MemberRow, company: CompanyRef, rows: tuple[int, ...]
) -> AnswerItem:
    code = member.member_id.removeprefix("exchange:")
    names = (code, *EXCHANGE_NAMES.get(member.member_id, ()), *member.local_names)
    return AnswerItem(
        kind="exchange",
        label=member.display_name,
        names=_names(member.display_name, *names),
        company=company,
        rows=rows,
    )


def item_code_item(
    code: str, company: CompanyRef | None, rows: tuple[int, ...], quarter: str
) -> AnswerItem:
    phrase = EIGHT_K_ITEMS.get(code)
    return AnswerItem(
        kind="item_code",
        label=f"Item {code}",
        names=(phrase,) if phrase else (),
        company=company,
        value=code,
        period=quarter,
        rows=rows,
    )


def amount_item(
    row: ValueRow, company: CompanyRef, rows: tuple[int, ...]
) -> AnswerItem:
    value = plain(amount(row))
    return AnswerItem(
        kind="amount",
        label=f"{Decimal(value):,f} {row.unit}",
        company=company,
        value=value,
        unit=row.unit,
        period=fiscal_text(row.fiscal_year, row.fiscal_period),
        rows=rows,
    )


def period_item(year: int, company: CompanyRef, rows: tuple[int, ...]) -> AnswerItem:
    text = fiscal_text(year, "FY")
    return AnswerItem(kind="period", label=text, company=company, value=text, rows=rows)


def _params(params: Mapping[str, str], **derived: str) -> dict[str, str]:
    kept = {k: v for k, v in params.items() if k not in _DERIVED}
    return kept | derived


# --- cohorts (B §2.6, R6) ------------------------------------------------------------------


@dataclass(frozen=True)
class Cohort:
    key: str  # sector:<GICS>, sic:<4 digits>, sic2:<2 digits>
    label: str  # what writers paraphrase
    ciks: tuple[str, ...]


def cohort_of(tables: GraphTables, directory: Directory, key: str) -> Cohort | None:
    """Universe companies of a cohort key, None when its size is out of bounds."""

    kind, _, value = key.partition(":")
    universe = sorted(directory.refs)
    if kind == "sector":
        ciks = [c for c in universe if directory.refs[c].sector == value]
        label = f"S&P 500 {value} companies (GICS sector)"
    elif kind in ("sic", "sic2"):
        ciks = [
            c for c in universe if (tables.companies[c].sic or "").startswith(value)
        ]
        if kind == "sic" and ciks:
            ciks = [c for c in ciks if tables.companies[c].sic == value]
        descriptions = sorted(
            {tables.companies[c].sic_description or "" for c in ciks} - {""}
        )
        about = (
            f" ({descriptions[0].title()})" if kind == "sic" and descriptions else ""
        )
        group = "SIC" if kind == "sic" else "SIC major group"
        label = f"S&P 500 companies in {group} {value}{about}"
    else:
        return None
    if not COHORT_MIN <= len(ciks) <= COHORT_MAX:
        return None
    return Cohort(key, label, tuple(ciks))


def cohorts(tables: GraphTables, directory: Directory) -> list[Cohort]:
    """Every cohort within bounds; a SIC major group equal to one SIC code is skipped."""

    keys = {f"sector:{r.sector}" for r in directory.refs.values() if r.sector}
    for cik in directory.refs:
        sic = tables.companies[cik].sic
        if sic and len(sic) == 4 and sic.isdigit():
            keys |= {f"sic:{sic}", f"sic2:{sic[:2]}"}
    found: list[Cohort] = []
    seen: set[tuple[str, ...]] = set()
    for key in sorted(keys, key=lambda k: (k.startswith("sic2:"), k)):
        cohort = cohort_of(tables, directory, key)
        if cohort is None or (key.startswith("sic2:") and cohort.ciks in seen):
            continue
        seen.add(cohort.ciks)
        found.append(cohort)
    return found


# --- states (B §2.3, R2, R3) ---------------------------------------------------------------

_COUNTRY_MEMO: WeakKeyDictionary[
    GraphTables, dict[tuple[str, int], dict[str, Judged]]
] = WeakKeyDictionary()


def _words(text: str) -> tuple[str, ...]:
    return tuple(
        "".join(c for c in word if c.isalnum())
        for word in text.lower().replace("-", " ").split()
        if any(c.isalnum() for c in word)
    )


def _contains(words: tuple[str, ...], part: tuple[str, ...]) -> bool:
    size = len(part)
    return bool(size) and any(
        words[i : i + size] == part for i in range(len(words) - size + 1)
    )


def _country_terms(iso: str) -> tuple[set[str], list[tuple[str, ...]]]:
    names = (country_name(iso), *GEO_ALIASES.get(iso, ()))
    return {name_key(n) for n in names}, [_words(n) for n in names]


def _preferred(rows: Sequence[ValueRow]) -> ValueRow:
    return min(rows, key=lambda r: (r.metric != "revenue", r.metric))


def country_states(tables: GraphTables, cik: str, fy: int) -> dict[str, Judged]:
    """ISO -> state of every COUNTRIES country for the company in FY `fy`.

    yes: an FY row (revenue first, else any metric; R2) on `geo:country:X`, or
    on a company-scoped Geography/Segment entity named exactly after X;
    ambiguous: an entity whose name contains X with more words ("Greater
    China"); no: an FY geography breakdown without X; unknown: none."""

    memo = _COUNTRY_MEMO.setdefault(tables, {})
    if (cik, fy) in memo:
        return memo[(cik, fy)]
    found: dict[str, tuple[State, list[GraphRow]]] = {}
    breakdown = False
    for member_id, rows in sorted(tables.member_rows.get(cik, {}).items()):
        member = tables.members.get(member_id)
        if member is None or member.label not in ("Geography", "Segment"):
            continue
        year_rows = [r for r in rows if r.fiscal_year == fy and r.fiscal_period == "FY"]
        if not year_rows:
            continue
        breakdown |= member.label == "Geography"
        if member.role == "entity" and not member_id.startswith("geo:stpr:"):
            evidence = value_row(tables, _preferred(year_rows))
            for iso, state in _member_countries(member).items():
                held = found.get(iso)
                if state == "yes":
                    kept = held[1] if held and held[0] == "yes" else []
                    found[iso] = ("yes", [*kept, evidence])
                elif held is None:
                    found[iso] = ("ambiguous", [])
    default: State = "no" if breakdown else "unknown"
    states = {
        iso: (found[iso][0], tuple(found[iso][1])) if iso in found else (default, ())
        for iso in COUNTRIES
    }
    memo[(cik, fy)] = states
    return states


@cache
def _terms() -> dict[str, tuple[set[str], list[tuple[str, ...]]]]:
    return {iso: _country_terms(iso) for iso in COUNTRIES}


def _member_countries(member: MemberRow) -> dict[str, State]:
    """Countries a Geography/Segment entity is (yes) or overlaps (ambiguous)."""

    if member.member_id.startswith("geo:country:"):
        iso = member.member_id.removeprefix("geo:country:")
        return {iso: "yes"} if iso in COUNTRIES else {}
    names = member_names(member)
    keys = {name_key(n) for n in names}
    name_words = [_words(clean_name(n)) for n in names]
    states: dict[str, State] = {}
    for iso, (country_keys, country_words) in _terms().items():
        if member.cik is not None and keys & country_keys:
            states[iso] = "yes"
        elif any(_contains(w, part) for w in name_words for part in country_words):
            states[iso] = "ambiguous"
    return states


def auditor_state(
    tables: GraphTables, cik: str, fy: int, auditor_id: str
) -> tuple[State, EdgeRow | None]:
    """yes: the one AUDITED_BY edge covering FY `fy` is this firm; two
    covering edges with this firm: ambiguous; none: unknown (R3)."""

    edges = covering(tables, cik, fy, "AUDITED_BY")
    if not edges:
        return "unknown", None
    if len(edges) > 1:
        ids = {e.member_id for e in edges}
        return ("ambiguous" if auditor_id in ids else "no"), None
    return ("yes", edges[0]) if edges[0].member_id == auditor_id else ("no", None)


def sole_auditor(tables: GraphTables, cik: str, fy: int) -> EdgeRow | None:
    edges = covering(tables, cik, fy, "AUDITED_BY")
    return edges[0] if len(edges) == 1 else None


def exchange_state(
    tables: GraphTables, cik: str, fy: int, exchange_id: str
) -> tuple[State, EdgeRow | None]:
    edges = covering(tables, cik, fy, "LISTED_ON")
    match = next((e for e in edges if e.member_id == exchange_id), None)
    if match is not None:
        return "yes", match
    return ("no" if edges else "unknown"), None


# --- company sets --------------------------------------------------------------------------


@dataclass(frozen=True)
class SetAsk:
    """What a company-set answer is about."""

    template: str
    params: Mapping[str, str]
    cohort: Cohort
    period: str | None  # each answer company's period
    predicate: str  # R9
    anchors: frozenset[str] = frozenset()  # named companies, left out


def _company_set(
    ask: SetAsk,
    directory: Directory,
    judged: Mapping[str, Judged],
    rows: _Rows,
    hops: tuple[AnswerItem, ...] = (),
) -> GraphAnswer | None:
    """A set answer of the cohort's yes companies, within the bounds."""

    template, params, cohort = ask.template, ask.params, ask.cohort
    period, predicate, anchors = ask.period, ask.predicate, ask.anchors
    ciks = [c for c in cohort.ciks if c not in anchors]
    yes = [c for c in ciks if judged[c][0] == "yes"]
    members = [c for c in ciks if judged[c][0] in ("yes", "no")]
    excluded = [c for c in ciks if judged[c][0] in ("ambiguous", "unknown")]
    if (
        not COHORT_MIN <= len(members) <= COHORT_MAX
        or not SET_MIN <= len(yes) <= SET_MAX
        or len(yes) > SET_MAX_SHARE * len(members)
        or len(excluded) > EXCLUDED_MAX_SHARE * (len(members) + len(excluded))
    ):
        return None
    items = tuple(
        company_item(
            directory,
            cik,
            tuple(rows.add(row) for row in judged[cik][1]),
            period=period,
        )
        for cik in yes
    )
    return GraphAnswer(
        template=template,
        params=_params(params, predicate=predicate),
        shape="set",
        items=(*hops, *items),
        cohort_label=cohort.label,
        cohort=tuple(directory.refs[c] for c in members),
        excluded=tuple(excluded),
        rows=tuple(rows.rows),
    )


def _country_judged(
    tables: GraphTables, ciks: Sequence[str], fy: int, iso: str
) -> dict[str, Judged]:
    return {cik: country_states(tables, cik, fy)[iso] for cik in ciks}


def _auditor_judged(
    tables: GraphTables, ciks: Sequence[str], fy: int, auditor_id: str
) -> dict[str, Judged]:
    judged: dict[str, Judged] = {}
    for cik in ciks:
        state, edge = auditor_state(tables, cik, fy, auditor_id)
        judged[cik] = (state, (edge_row(tables, edge),) if edge else ())
    return judged


# --- relation ----------------------------------------------------------------------------


def _company_years(
    tables: GraphTables, directory: Directory
) -> Iterator[dict[str, str]]:
    for cik in directory.refs:
        for year in fy_years(tables, cik):
            yield {"cik": cik, "fiscal_year": str(year)}


def auditor_of(
    tables: GraphTables, directory: Directory, params: Mapping[str, str]
) -> GraphAnswer | None:
    cik, fy = params["cik"], int(params["fiscal_year"])
    if cik not in directory.refs:
        return None
    edge = sole_auditor(tables, cik, fy)
    member = tables.members.get(edge.member_id) if edge else None
    if edge is None or member is None:
        return None
    rows = _Rows()
    index = (rows.add(member_row(member)), rows.add(edge_row(tables, edge)))
    ref = directory.refs[cik]
    others = sorted(
        {
            e.member_id
            for e in tables.edges_of.get(cik, ())
            if e.edge == "AUDITED_BY" and e.member_id != member.member_id
        }
    )
    return GraphAnswer(
        template="auditor_of",
        params=_params(params),
        shape="value",
        items=(auditor_item(member, ref, index, fiscal_text(fy, "FY")),),
        distractors=tuple(
            auditor_item(tables.members[m], ref, (), None)
            for m in others
            if m in tables.members
        ),
        rows=tuple(rows.rows),
    )


def _companies(_tables: GraphTables, directory: Directory) -> Iterator[dict[str, str]]:
    for cik in directory.refs:
        yield {"cik": cik}


def exchanges_of(
    tables: GraphTables, directory: Directory, params: Mapping[str, str]
) -> GraphAnswer | None:
    cik = params["cik"]
    listed = [
        e
        for e in tables.edges_of.get(cik, ())
        if e.edge == "LISTED_ON" and e.member_id in tables.members
    ]
    if cik not in directory.refs or not listed:
        return None
    latest = max(e.last_period_end for e in listed)
    current = sorted(
        (e for e in listed if e.last_period_end >= latest - LISTING_WINDOW),
        key=lambda e: e.member_id,
    )
    codes = {e.member_id.removeprefix("exchange:") for e in current}
    if len(current) < 2 and codes <= {"NYSE", "NASDAQ"}:
        return None
    rows = _Rows()
    ref = directory.refs[cik]
    items = tuple(
        exchange_item(
            tables.members[e.member_id],
            ref,
            (
                rows.add(member_row(tables.members[e.member_id])),
                rows.add(edge_row(tables, e)),
            ),
        )
        for e in current
    )
    old = sorted({e.member_id for e in listed} - {e.member_id for e in current})
    return GraphAnswer(
        template="exchanges_of",
        params=_params(params),
        shape="value" if len(items) == 1 else "set",
        items=items,
        distractors=tuple(exchange_item(tables.members[m], ref, ()) for m in old),
        rows=tuple(rows.rows),
    )


def _label_years(tables: GraphTables, cik: str, label: str) -> Iterator[dict[str, str]]:
    years = {
        row.fiscal_year
        for member_id, rows in tables.member_rows.get(cik, {}).items()
        if (m := tables.members.get(member_id)) is not None and m.label == label
        for row in rows
        if row.fiscal_period == "FY"
    }
    for year in sorted(years):
        yield {"cik": cik, "fiscal_year": str(year)}


def _label_rows(
    tables: GraphTables, cik: str, label: str, fy: int
) -> tuple[dict[str, list[ValueRow]], set[str]]:
    """FY `fy` rows (any metric, R2 as retrieval's `_qualifies`) of the
    company's `label` members, and the members with FY rows in other years."""

    present: dict[str, list[ValueRow]] = {}
    other_years: set[str] = set()
    for member_id, rows in tables.member_rows.get(cik, {}).items():
        member = tables.members.get(member_id)
        if member is None or member.label != label:
            continue
        for row in rows:
            if row.fiscal_period != "FY":
                continue
            if row.fiscal_year == fy:
                present.setdefault(member_id, []).append(row)
            else:
                other_years.add(member_id)
    return present, other_years


def _segments_add_up(
    tables: GraphTables,
    cik: str,
    fy: int,
    source: str,
    present: Mapping[str, ValueRow],
) -> bool:
    """Segment revenue rows of the source filing (aggregates included) sum to
    the company total of that filing within SEGMENT_SUM_TOLERANCE."""

    total = tables.metrics.get((cik, None, "revenue", fy, "FY"))
    if total is None or total.source_filing_id != source or total.value == 0:
        return False
    parts = sum(
        (amount(r) for r in present.values() if r.source_filing_id == source),
        Decimal(0),
    )
    return abs(parts - amount(total)) <= SEGMENT_SUM_TOLERANCE * abs(amount(total))


def _inside(name: str, labels: Sequence[str]) -> bool:
    """`name` is a whole-word part of a label (`Australia` in `Australia And
    Asia`): a correct answer would name it, so it cannot be a distractor."""

    pattern = re.compile(rf"(?<!\w){re.escape(name.lower())}(?!\w)")
    return any(pattern.search(label.lower()) for label in labels)


def _member_set(
    label: str,
    template: str,
    tables: GraphTables,
    directory: Directory,
    params: Mapping[str, str],
) -> GraphAnswer | None:
    """Usable `label` members with an FY t row of any metric (R2), shown by
    their revenue row when they have one, from the FY source filing (R25).
    Distractors have FY rows in other years and none in FY t; the segment sum
    check uses revenue rows only."""

    cik, fy = params["cik"], int(params["fiscal_year"])
    source = fy_source_filing(tables, cik, fy)
    if cik not in directory.refs or source is None:
        return None
    company = tables.companies[cik]
    year_rows, other_years = _label_rows(tables, cik, label, fy)
    present = {m: _preferred(rows) for m, rows in year_rows.items()}
    revenue = {m: r for m, r in present.items() if r.metric == "revenue"}
    usable = sorted(
        (m for m in present if usable_member(tables.members[m], company)),
        key=lambda m: (clean_name(tables.members[m].display_name).casefold(), m),
    )
    if any(present[m].source_filing_id != source for m in usable):
        return None
    unreadable = [
        m for m in present if tables.members[m].role == "entity" and m not in usable
    ]
    if label == "Product" and len(unreadable) >= 2:
        return None
    if label == "Segment" and not _segments_add_up(tables, cik, fy, source, revenue):
        return None
    if not MEMBER_SET_MIN <= len(usable) <= MEMBER_SET_MAX:
        return None
    collected = _Rows()
    ref = directory.refs[cik]
    period = fiscal_text(fy, "FY")
    items = tuple(
        member_item(
            tables.members[m],
            ref,
            (
                collected.add(member_row(tables.members[m])),
                collected.add(value_row(tables, present[m])),
            ),
            period,
        )
        for m in usable
    )
    labels = [tables.members[m].display_name for m in usable]
    distractors = sorted(
        m
        for m in other_years - set(present)
        if usable_member(tables.members[m], company)
        and not _inside(tables.members[m].display_name, labels)
    )[:MAX_DISTRACTORS]
    return GraphAnswer(
        template=template,
        params=_params(params),
        shape="set",
        items=items,
        distractors=tuple(
            member_item(tables.members[m], ref, (), None) for m in distractors
        ),
        excluded=tuple(sorted(set(present) - set(usable))),
        rows=tuple(collected.rows),
    )


def _label_candidates(
    label: str,
) -> Callable[[GraphTables, Directory], Iterator[dict[str, str]]]:
    def candidates(
        tables: GraphTables, directory: Directory
    ) -> Iterator[dict[str, str]]:
        for cik in directory.refs:
            yield from _label_years(tables, cik, label)

    return candidates


def _member_set_answer(
    label: str, template: str
) -> Callable[[GraphTables, Directory, Mapping[str, str]], GraphAnswer | None]:
    def answer(
        tables: GraphTables, directory: Directory, params: Mapping[str, str]
    ) -> GraphAnswer | None:
        return _member_set(label, template, tables, directory, params)

    return answer


VALUE_PERIODS = ("FY", "Q1", "Q2", "Q3")


def _member_values(
    tables: GraphTables, directory: Directory
) -> Iterator[dict[str, str]]:
    for cik in directory.refs:
        company = tables.companies[cik]
        for member_id, rows in tables.member_rows.get(cik, {}).items():
            member = tables.members.get(member_id)
            if member is None or not usable_member(member, company):
                continue
            for row in rows:
                if row.metric == "revenue" and row.fiscal_period in VALUE_PERIODS:
                    yield {
                        "cik": cik,
                        "member_id": member_id,
                        "fiscal_year": str(row.fiscal_year),
                        "fiscal_period": row.fiscal_period,
                    }


def member_value(
    tables: GraphTables, directory: Directory, params: Mapping[str, str]
) -> GraphAnswer | None:
    cik, member_id = params["cik"], params["member_id"]
    fy, fp = int(params["fiscal_year"]), params["fiscal_period"]
    row = tables.metrics.get((cik, member_id, "revenue", fy, fp))
    member = tables.members.get(member_id)
    if (
        cik not in directory.refs
        or row is None
        or member is None
        or fp not in VALUE_PERIODS
        or not usable_member(member, tables.companies[cik])
        or restated(row)
    ):
        return None
    rows = _Rows()
    index = (rows.add(member_row(member)), rows.add(value_row(tables, row)))
    return GraphAnswer(
        template="member_value",
        params=_params(params),
        shape="value",
        items=(amount_item(row, directory.refs[cik], index),),
        rows=tuple(rows.rows),
    )


def _company_quarters(
    tables: GraphTables, directory: Directory
) -> Iterator[dict[str, str]]:
    for cik in directory.refs:
        quarters = {quarter_of(e.filing_date) for e in tables.events_of.get(cik, ())}
        for quarter in sorted(quarters):
            yield {"cik": cik, "quarter": quarter}


def filed_items(
    tables: GraphTables, directory: Directory, params: Mapping[str, str]
) -> GraphAnswer | None:
    cik, quarter = params["cik"], params["quarter"]
    if cik not in directory.refs or not quarter_ready(tables, quarter):
        return None
    codes = _codes(_quarter_events(tables, cik, quarter))
    if not 2 <= len(codes) <= 8 or set(codes) <= COMMON_ITEMS:
        return None
    rows = _Rows()
    ref = directory.refs[cik]
    items = tuple(
        item_code_item(
            code, ref, tuple(rows.add(event_row(e)) for e in events), quarter
        )
        for code, events in sorted(codes.items())
    )
    return GraphAnswer(
        template="filed_items",
        params=_params(params),
        shape="set",
        items=items,
        rows=tuple(rows.rows),
    )


# --- aggregation ---------------------------------------------------------------------------


def _cohort_years(tables: GraphTables, cohort: Cohort) -> list[int]:
    return sorted({year for cik in cohort.ciks for year in fy_years(tables, cik)})


def _country_candidates(
    tables: GraphTables, directory: Directory
) -> Iterator[dict[str, str]]:
    for cohort in cohorts(tables, directory):
        for year in _cohort_years(tables, cohort):
            for iso in COUNTRIES:
                yes = sum(
                    country_states(tables, c, year)[iso][0] == "yes"
                    for c in cohort.ciks
                )
                if yes >= SET_MIN:
                    yield {
                        "cohort": cohort.key,
                        "fiscal_year": str(year),
                        "country": iso,
                    }


def companies_in_country(
    tables: GraphTables, directory: Directory, params: Mapping[str, str]
) -> GraphAnswer | None:
    cohort = cohort_of(tables, directory, params["cohort"])
    fy, iso = int(params["fiscal_year"]), params["country"]
    if cohort is None or iso not in COUNTRIES:
        return None
    ask = SetAsk(
        "companies_in_country",
        params,
        cohort,
        fiscal_text(fy, "FY"),
        f"country:{iso}",
    )
    return _company_set(
        ask, directory, _country_judged(tables, cohort.ciks, fy, iso), _Rows()
    )


def _auditor_candidates(
    tables: GraphTables, directory: Directory
) -> Iterator[dict[str, str]]:
    for cohort in cohorts(tables, directory):
        for year in _cohort_years(tables, cohort):
            firms = {
                edge.member_id
                for cik in cohort.ciks
                if (edge := sole_auditor(tables, cik, year)) is not None
            }
            for firm in sorted(firms):
                yield {"cohort": cohort.key, "fiscal_year": str(year), "auditor": firm}


def companies_by_auditor(
    tables: GraphTables, directory: Directory, params: Mapping[str, str]
) -> GraphAnswer | None:
    cohort = cohort_of(tables, directory, params["cohort"])
    fy, firm = int(params["fiscal_year"]), params["auditor"]
    member = tables.members.get(firm)
    if cohort is None or member is None or member.label != "Auditor":
        return None
    rows = _Rows()
    rows.add(member_row(member))
    ask = SetAsk(
        "companies_by_auditor",
        params,
        cohort,
        fiscal_text(fy, "FY"),
        firm,
    )
    return _company_set(
        ask, directory, _auditor_judged(tables, cohort.ciks, fy, firm), rows
    )


def _item_candidates(
    tables: GraphTables, directory: Directory
) -> Iterator[dict[str, str]]:
    for cohort in cohorts(tables, directory):
        found: dict[str, set[str]] = {}
        for cik in cohort.ciks:
            for event in tables.events_of.get(cik, ()):
                code = item_code(event.item)
                if code in RARE_ITEMS:
                    found.setdefault(quarter_of(event.filing_date), set()).add(code)
        for quarter, codes in sorted(found.items()):
            for code in sorted(codes):
                yield {"cohort": cohort.key, "quarter": quarter, "item": code}


def companies_filed_item(
    tables: GraphTables, directory: Directory, params: Mapping[str, str]
) -> GraphAnswer | None:
    cohort = cohort_of(tables, directory, params["cohort"])
    quarter, code = params["quarter"], params["item"]
    if cohort is None or code not in RARE_ITEMS or not quarter_ready(tables, quarter):
        return None
    judged: dict[str, Judged] = {}
    for cik in cohort.ciks:
        events = _codes(_quarter_events(tables, cik, quarter)).get(code, [])
        judged[cik] = ("yes", tuple(map(event_row, events))) if events else ("no", ())
    ask = SetAsk(
        "companies_filed_item",
        params,
        cohort,
        quarter,
        f"item:{code}",
    )
    return _company_set(ask, directory, judged, _Rows())


def _exchange_candidates(
    tables: GraphTables, directory: Directory
) -> Iterator[dict[str, str]]:
    for cohort in cohorts(tables, directory):
        for year in _cohort_years(tables, cohort):
            found = {
                e.member_id
                for cik in cohort.ciks
                for e in covering(tables, cik, year, "LISTED_ON")
            }
            for exchange in sorted(found):
                yield {
                    "cohort": cohort.key,
                    "fiscal_year": str(year),
                    "exchange": exchange,
                }


def companies_on_exchange(
    tables: GraphTables, directory: Directory, params: Mapping[str, str]
) -> GraphAnswer | None:
    cohort = cohort_of(tables, directory, params["cohort"])
    fy, exchange = int(params["fiscal_year"]), params["exchange"]
    member = tables.members.get(exchange)
    if cohort is None or member is None or member.label != "Exchange":
        return None
    judged: dict[str, Judged] = {}
    for cik in cohort.ciks:
        state, edge = exchange_state(tables, cik, fy, exchange)
        judged[cik] = (state, (edge_row(tables, edge),) if edge else ())
    rows = _Rows()
    rows.add(member_row(member))
    ask = SetAsk(
        "companies_on_exchange",
        params,
        cohort,
        fiscal_text(fy, "FY"),
        exchange,
    )
    return _company_set(ask, directory, judged, rows)


# --- ranking --------------------------------------------------------------------------------


def _usable_total(
    tables: GraphTables, cik: str, metric: str, fy: int
) -> ValueRow | None:
    row = tables.metrics.get((cik, None, metric, fy, "FY"))
    return None if row is None or restated(row) else row


def _top_candidates(
    tables: GraphTables, directory: Directory
) -> Iterator[dict[str, str]]:
    for cohort in cohorts(tables, directory):
        for year in _cohort_years(tables, cohort):
            for metric in RANK_METRICS:
                if any(
                    (c, None, metric, year, "FY") not in tables.metrics
                    for c in cohort.ciks
                ):
                    continue
                orders = ("desc", "asc") if metric in ASC_METRICS else ("desc",)
                for k in TOP_K:
                    for order in orders:
                        yield {
                            "cohort": cohort.key,
                            "fiscal_year": str(year),
                            "metric": metric,
                            "k": str(k),
                            "order": order,
                        }


def _ranked(
    rows: Sequence[ValueRow], directory: Directory, order: str
) -> list[ValueRow]:
    sign = 1 if order == "asc" else -1
    return sorted(
        rows, key=lambda r: (sign * amount(r), directory.display[r.cik], r.cik)
    )


def cohort_top(
    tables: GraphTables, directory: Directory, params: Mapping[str, str]
) -> GraphAnswer | None:
    cohort = cohort_of(tables, directory, params["cohort"])
    fy, metric = int(params["fiscal_year"]), params["metric"]
    k, order = int(params["k"]), params["order"]
    if (
        cohort is None
        or metric not in RANK_METRICS
        or k not in TOP_K
        or order not in ("desc", "asc")
        or (order == "asc" and metric not in ASC_METRICS)
    ):
        return None
    found = [_usable_total(tables, cik, metric, fy) for cik in cohort.ciks]
    values = [row for row in found if row is not None]
    if len(values) < len(found) or len(values) <= k or not same_meaning(metric, values):
        return None
    ranked = _ranked(values, directory, order)[: k + 1]
    if not _gapped([amount(r) for r in ranked]):
        return None
    rows = _Rows()
    shown = [rows.add(value_row(tables, r)) for r in ranked]
    period = fiscal_text(fy, "FY")
    items = tuple(
        company_item(directory, r.cik, (index,), value=r, period=period)
        for r, index in zip(ranked[:k], shown, strict=False)
    )
    derived = {"split_adjusted": "1"} if split_adjusted(ranked) else {}
    return GraphAnswer(
        template="cohort_top",
        params=_params(params, **derived),
        shape="ranking",
        items=items,
        order="asc" if order == "asc" else "desc",
        cohort_label=cohort.label,
        cohort=tuple(directory.refs[c] for c in cohort.ciks),
        rows=tuple(rows.rows),
    )


def _named_candidates(
    tables: GraphTables, directory: Directory
) -> Iterator[dict[str, str]]:
    sectors: dict[str, list[str]] = {}
    for cik, ref in directory.refs.items():
        if ref.sector:
            sectors.setdefault(ref.sector, []).append(cik)
    seen: set[tuple[str, ...]] = set()
    for _, members in sorted(sectors.items()):
        by_size = sorted(members, key=lambda c: (directory.deciles.get(c, 99), c))
        years = sorted({y for c in by_size for y in fy_years(tables, c)})
        for metric in RANK_METRICS:
            for year in years:
                having = [c for c in by_size if _usable_total(tables, c, metric, year)]
                for size in NAMED_RANKING_SIZES:
                    if len(having) < size:
                        continue
                    bands = [
                        having[i * len(having) // size : (i + 1) * len(having) // size]
                        for i in range(size)
                    ]
                    for offset in range(NAMED_RANKING_OFFSETS):
                        ciks = tuple(sorted(band[offset % len(band)] for band in bands))
                        if (metric, str(year), *ciks) in seen:
                            continue
                        seen.add((metric, str(year), *ciks))
                        yield {
                            "ciks": "|".join(ciks),
                            "metric": metric,
                            "fiscal_year": str(year),
                        }


def named_ranking(
    tables: GraphTables, directory: Directory, params: Mapping[str, str]
) -> GraphAnswer | None:
    ciks = params["ciks"].split("|")
    fy, metric = int(params["fiscal_year"]), params["metric"]
    if (
        len(set(ciks)) != len(ciks)
        or len(ciks) not in NAMED_RANKING_SIZES
        or metric not in RANK_METRICS
        or any(c not in directory.refs for c in ciks)
        or len({directory.refs[c].sector for c in ciks}) != 1
        or directory.refs[ciks[0]].sector is None
    ):
        return None
    found = [_usable_total(tables, cik, metric, fy) for cik in ciks]
    values = [row for row in found if row is not None]
    if len(values) < len(ciks) or not same_meaning(metric, values):
        return None
    if not all(
        apart(amount(a), amount(b))
        for i, a in enumerate(values)
        for b in values[i + 1 :]
    ):
        return None
    rows = _Rows()
    period = fiscal_text(fy, "FY")
    items = tuple(
        company_item(
            directory, r.cik, (rows.add(value_row(tables, r)),), value=r, period=period
        )
        for r in _ranked(values, directory, "desc")
    )
    derived = {"split_adjusted": "1"} if split_adjusted(values) else {}
    return GraphAnswer(
        template="named_ranking",
        params=_params(params, **derived),
        shape="ranking",
        items=items,
        order="desc",
        rows=tuple(rows.rows),
    )


# --- multi_hop --------------------------------------------------------------------------------


def _peer_candidates(
    tables: GraphTables, directory: Directory
) -> Iterator[dict[str, str]]:
    for cohort in cohorts(tables, directory):
        for year in _cohort_years(tables, cohort):
            for cik in cohort.ciks:
                if sole_auditor(tables, cik, year) is not None:
                    yield {"cohort": cohort.key, "cik": cik, "fiscal_year": str(year)}


def shared_auditor_peers(
    tables: GraphTables, directory: Directory, params: Mapping[str, str]
) -> GraphAnswer | None:
    cohort = cohort_of(tables, directory, params["cohort"])
    anchor, fy = params["cik"], int(params["fiscal_year"])
    if cohort is None or anchor not in cohort.ciks:
        return None
    edge = sole_auditor(tables, anchor, fy)
    member = tables.members.get(edge.member_id) if edge else None
    if edge is None or member is None:
        return None
    rows = _Rows()
    period = fiscal_text(fy, "FY")
    hop = auditor_item(
        member,
        directory.refs[anchor],
        (rows.add(member_row(member)), rows.add(edge_row(tables, edge))),
        period,
        hop=True,
    )
    ask = SetAsk(
        "shared_auditor_peers",
        params,
        cohort,
        period,
        member.member_id,
        anchors=frozenset({anchor}),
    )
    return _company_set(
        ask,
        directory,
        _auditor_judged(tables, cohort.ciks, fy, member.member_id),
        rows,
        hops=(hop,),
    )


def _auditor_country_candidates(
    tables: GraphTables, directory: Directory
) -> Iterator[dict[str, str]]:
    for cohort in cohorts(tables, directory):
        for year in _cohort_years(tables, cohort):
            pairs: dict[tuple[str, str], int] = {}
            for cik in cohort.ciks:
                edge = sole_auditor(tables, cik, year)
                if edge is None:
                    continue
                for iso, (state, _) in country_states(tables, cik, year).items():
                    if state == "yes":
                        key = (edge.member_id, iso)
                        pairs[key] = pairs.get(key, 0) + 1
            for (firm, iso), count in sorted(pairs.items()):
                if count >= SET_MIN:
                    yield {
                        "cohort": cohort.key,
                        "fiscal_year": str(year),
                        "auditor": firm,
                        "country": iso,
                    }


def auditor_and_country(
    tables: GraphTables, directory: Directory, params: Mapping[str, str]
) -> GraphAnswer | None:
    cohort = cohort_of(tables, directory, params["cohort"])
    fy, firm, iso = int(params["fiscal_year"]), params["auditor"], params["country"]
    member = tables.members.get(firm)
    if (
        cohort is None
        or member is None
        or member.label != "Auditor"
        or iso not in COUNTRIES
    ):
        return None
    audits = _auditor_judged(tables, cohort.ciks, fy, firm)
    places = _country_judged(tables, cohort.ciks, fy, iso)
    judged: dict[str, Judged] = {}
    for cik in cohort.ciks:
        states = {audits[cik][0], places[cik][0]}
        if states & {"ambiguous", "unknown"}:
            judged[cik] = ("unknown", ())
        elif states == {"yes"}:
            judged[cik] = ("yes", (*audits[cik][1], *places[cik][1]))
        else:
            judged[cik] = ("no", ())
    rows = _Rows()
    rows.add(member_row(member))
    ask = SetAsk(
        "auditor_and_country",
        params,
        cohort,
        fiscal_text(fy, "FY"),
        f"{firm}|country:{iso}",
    )
    return _company_set(ask, directory, judged, rows)


def _revenue_of(tables: GraphTables, judged: Judged, fy: int) -> ValueRow | None:
    """The yes member's FY revenue row, by `member_preference` (as retrieval's
    `_best_value`)."""

    found = []
    for row in judged[1]:
        member_id = row.key["member_id"]
        value = tables.metrics.get((row.key["cik"], member_id, "revenue", fy, "FY"))
        if value is not None:
            found.append(value)
    found.sort(key=lambda r: member_preference(r.member_id or ""))
    return found[0] if found else None


def filter_then_rank(
    tables: GraphTables, directory: Directory, params: Mapping[str, str]
) -> GraphAnswer | None:
    cohort = cohort_of(tables, directory, params["cohort"])
    fy, iso = int(params["fiscal_year"]), params["country"]
    if cohort is None or iso not in COUNTRIES:
        return None
    judged = _country_judged(tables, cohort.ciks, fy, iso)
    yes = [c for c in cohort.ciks if judged[c][0] == "yes"]
    members = [c for c in cohort.ciks if judged[c][0] in ("yes", "no")]
    excluded = [c for c in cohort.ciks if c not in members]
    if (
        len(yes) < 2
        or not COHORT_MIN <= len(members) <= COHORT_MAX
        or len(excluded) > EXCLUDED_MAX_SHARE * len(cohort.ciks)
    ):
        return None
    found = [_revenue_of(tables, judged[c], fy) for c in yes]
    values = [row for row in found if row is not None and not restated(row)]
    if len(values) < len(yes):
        return None
    ranked = _ranked(values, directory, "desc")
    if not apart(amount(ranked[0]), amount(ranked[1])):
        return None
    rows = _Rows()
    top = rows.add(value_row(tables, ranked[0]))
    rows.add(value_row(tables, ranked[1]))
    item = company_item(
        directory, ranked[0].cik, (top,), value=ranked[0], period=fiscal_text(fy, "FY")
    )
    return GraphAnswer(
        template="filter_then_rank",
        params=_params(params, predicate=f"country:{iso}"),
        shape="value",
        items=(item,),
        cohort_label=cohort.label,
        cohort=tuple(directory.refs[c] for c in members),
        excluded=tuple(excluded),
        rows=tuple(rows.rows),
    )


# --- temporal_change ----------------------------------------------------------------------------


def _trend_candidates(
    tables: GraphTables, directory: Directory
) -> Iterator[dict[str, str]]:
    for cik in directory.refs:
        for metric in TREND_METRICS:
            years = [
                y
                for y in fy_years(tables, cik)
                if (cik, None, metric, y, "FY") in tables.metrics
            ]
            for year in years:
                if year - 2 in years:
                    yield {"cik": cik, "metric": metric, "fiscal_year": str(year)}


def metric_trend(
    tables: GraphTables, directory: Directory, params: Mapping[str, str]
) -> GraphAnswer | None:
    cik, metric, fy = params["cik"], params["metric"], int(params["fiscal_year"])
    if cik not in directory.refs or metric not in TREND_METRICS:
        return None
    found = [
        tables.metrics.get((cik, None, metric, y, "FY")) for y in (fy - 2, fy - 1, fy)
    ]
    series = [row for row in found if row is not None]
    if (
        len(series) < 3
        or len({row.concept for row in series}) != 1
        or any(restated(row) for row in series)
        or series[0].value == 0
    ):
        return None
    change = growth(amount(series[0]), amount(series[-1]))
    if abs(change) < TREND_MIN:
        return None
    rows = _Rows()
    ref = directory.refs[cik]
    items = tuple(
        amount_item(row, ref, (rows.add(value_row(tables, row)),)) for row in series
    )
    derived = {"split_adjusted": "1"} if split_adjusted(series) else {}
    return GraphAnswer(
        template="metric_trend",
        params=_params(params, **derived),
        shape="series",
        items=items,
        change=percent(change),
        rows=tuple(rows.rows),
    )


def _usable_members(
    tables: GraphTables, directory: Directory
) -> Iterator[dict[str, str]]:
    for cik in directory.refs:
        company = tables.companies[cik]
        for member_id in sorted(tables.member_rows.get(cik, {})):
            member = tables.members.get(member_id)
            if member is not None and usable_member(member, company):
                yield {"cik": cik, "member_id": member_id}


def _seen_years(
    tables: GraphTables, cik: str, member: MemberRow
) -> tuple[list[int], set[int]]:
    """FY years of the member's rows (any metric, R4) and of the company's
    other members of the same label."""

    own: set[int] = set()
    others: set[int] = set()
    for member_id, rows in tables.member_rows.get(cik, {}).items():
        other = tables.members.get(member_id)
        if other is None or other.label != member.label:
            continue
        years = {r.fiscal_year for r in rows if r.fiscal_period == "FY"}
        (own if member_id == member.member_id else others).update(years)
    return sorted(own), others


def _seen(
    template: str,
    tables: GraphTables,
    directory: Directory,
    params: Mapping[str, str],
) -> GraphAnswer | None:
    cik, member_id = params["cik"], params["member_id"]
    member = tables.members.get(member_id)
    if (
        cik not in directory.refs
        or member is None
        or member.label not in USABLE_LABELS
        or not usable_member(member, tables.companies[cik])
    ):
        return None
    own, others = _seen_years(tables, cik, member)
    if not own:
        return None
    if template == "member_first_seen":
        year = own[0]
        if len({y for y in others if y < year}) < FIRST_SEEN_MARGIN:
            return None
    else:
        year = own[-1]
        if not any(y > year for y in others):
            return None
    first = _preferred(
        [
            r
            for r in tables.member_rows[cik][member_id]
            if r.fiscal_year == year and r.fiscal_period == "FY"
        ]
    )
    rows = _Rows()
    index = (rows.add(member_row(member)), rows.add(value_row(tables, first)))
    return GraphAnswer(
        template=template,
        params=_params(params),
        shape="value",
        items=(period_item(year, directory.refs[cik], index),),
        rows=tuple(rows.rows),
    )


def member_first_seen(
    tables: GraphTables, directory: Directory, params: Mapping[str, str]
) -> GraphAnswer | None:
    return _seen("member_first_seen", tables, directory, params)


def member_last_seen(
    tables: GraphTables, directory: Directory, params: Mapping[str, str]
) -> GraphAnswer | None:
    return _seen("member_last_seen", tables, directory, params)


def auditor_change(
    tables: GraphTables, directory: Directory, params: Mapping[str, str]
) -> GraphAnswer | None:
    """Two AUDITED_BY edges whose spans do not overlap; answer: the fiscal
    year of the new edge's first period end; both firms are hops."""

    cik = params["cik"]
    audits = sorted(
        (
            e
            for e in tables.edges_of.get(cik, ())
            if e.edge == "AUDITED_BY" and e.member_id in tables.members
        ),
        key=lambda e: (e.first_period_end, e.member_id),
    )
    if cik not in directory.refs or len(audits) != 2:
        return None
    old, new = audits
    if new.first_period_end <= old.last_period_end:
        return None
    company = tables.companies[cik]
    calendar = (company.fy_end_month, company.fy_offset)
    old_year = fiscal_label(old.last_period_end, *calendar)[0]
    new_year = fiscal_label(new.first_period_end, *calendar)[0]
    ref = directory.refs[cik]
    rows = _Rows()
    hops = []
    for edge, year in ((old, old_year), (new, new_year)):
        member = tables.members[edge.member_id]
        index = (rows.add(member_row(member)), rows.add(edge_row(tables, edge)))
        hops.append(auditor_item(member, ref, index, fiscal_text(year, "FY"), hop=True))
    answer = period_item(new_year, ref, hops[1].rows)
    return GraphAnswer(
        template="auditor_change",
        params=_params(params),
        shape="value",
        items=(*hops, answer),
        rows=tuple(rows.rows),
    )


# --- hints --------------------------------------------------------------------------------------


def _who(directory: Directory, params: Mapping[str, str]) -> str:
    return directory.display.get(params.get("cik", ""), params.get("cik", ""))


def _fy(params: Mapping[str, str]) -> str:
    return f"fiscal {params.get('fiscal_year', '')}"


def _country(answer: GraphAnswer) -> str:
    return country_name(answer.params.get("country", ""))


def _hop(answer: GraphAnswer) -> str:
    """The auditor's name: a hop item, else the `params` auditor's member row."""
    hop = next((i.label for i in answer.items if i.kind == "auditor"), "")
    auditor = answer.params.get("auditor", "")
    return hop or next(
        (
            r.shown.get("display_name", "")
            for r in answer.rows
            if r.table == "members" and r.key.get("member_id") == auditor
        ),
        "",
    )


def _hint(answer: GraphAnswer, directory: Directory) -> str:
    p = answer.params
    who, fy = _who(directory, p), _fy(p)
    scope = answer.cohort_label or ""
    metric = METRIC_WORDS.get(p.get("metric", ""), p.get("metric", ""))
    hints: dict[str, Callable[[], str]] = {
        "auditor_of": lambda: f"auditor of {who} for {fy}",
        "exchanges_of": lambda: f"exchange(s) {who} is listed on (latest cover pages)",
        "segments_of": lambda: f"segments {who} reports revenue for in {fy}",
        "geographies_of": lambda: (
            f"countries/regions {who} reports revenue for in {fy}"
        ),
        "products_of": lambda: f"products/services {who} reports revenue for in {fy}",
        "member_value": lambda: (
            f"{who} revenue from {answer.rows[0].shown.get('display_name', '')} "
            f"in {answer.items[0].period}"
        ),
        "filed_items": lambda: (
            f"8-K items {who} filed in {quarter_phrase(p['quarter'])}"
        ),
        "companies_in_country": lambda: (
            f"{scope} reporting figures for {_country(answer)} as a separate line "
            f"in their {fy}"
        ),
        "companies_by_auditor": lambda: (
            f"{scope} audited by {_hop(answer)} for their {fy}"
        ),
        "companies_filed_item": lambda: (
            f"{scope} filing an 8-K Item {p['item']} "
            f"({EIGHT_K_ITEMS.get(p['item'], '')}) in {quarter_phrase(p['quarter'])}"
        ),
        "companies_on_exchange": lambda: (
            f"{scope} listed on {answer.rows[0].shown.get('display_name', '')} "
            f"at the end of their {fy}"
        ),
        "cohort_top": lambda: (
            f"{'lowest' if answer.order == 'asc' else 'top'} {p['k']} of {scope} "
            f"by {metric} in their {fy}"
        ),
        "named_ranking": lambda: (
            # Names in `params` (CIK) order: the answer order would leak it.
            f"rank {', '.join(directory.refs[c].name for c in p['ciks'].split('|'))} "
            f"by {metric} for {fy}, highest first"
        ),
        "shared_auditor_peers": lambda: (
            f"other {scope} audited by the same firm as {who} ({_hop(answer)}) for {fy}"
        ),
        "auditor_and_country": lambda: (
            f"{scope} audited by {_hop(answer)} reporting figures for "
            f"{_country(answer)} as a separate line in their {fy}"
        ),
        "filter_then_rank": lambda: (
            f"among {scope} reporting revenue for {_country(answer)} in their {fy}, "
            f"the one with the highest {_country(answer)} revenue"
        ),
        "metric_trend": lambda: (
            f"{who} {metric} for fiscal {int(p['fiscal_year']) - 2}-"
            f"{p['fiscal_year']} and the change"
        ),
        "member_first_seen": lambda: (
            f"first fiscal year {who} reported "
            f"{answer.rows[0].shown.get('display_name', '')} "
            f"({answer.rows[0].shown.get('label', '').lower()})"
        ),
        "member_last_seen": lambda: (
            f"last fiscal year {who} reported "
            f"{answer.rows[0].shown.get('display_name', '')} "
            f"({answer.rows[0].shown.get('label', '').lower()})"
        ),
        "auditor_change": lambda: (
            f"fiscal year {who}'s auditor changed from {answer.items[0].label} "
            f"to {answer.items[1].label}"
        ),
    }
    hint = hints.get(answer.template)
    text = hint() if hint else answer.template
    return f"{text} (split-adjusted)" if p.get("split_adjusted") == "1" else text


# --- registry -------------------------------------------------------------------------------------

Candidates = Callable[[GraphTables, Directory], Iterator[dict[str, str]]]
Answer = Callable[[GraphTables, Directory, Mapping[str, str]], GraphAnswer | None]


@dataclass(frozen=True)
class Template:
    name: str
    qtype: QuestionType
    shape: GraphShape  # usual shape (exchanges_of may give `value`)
    quota: int  # tasks of 120
    candidates: Candidates
    answer: Answer
    edge: str | None = None  # cell key `edge`: what the template reads
    hint: Callable[[GraphAnswer, Directory], str] = _hint
    # (param, value, share of quota) the sampler may pick at most
    limit: tuple[str, str, float] | None = None


_ALL: tuple[Template, ...] = (
    Template(
        "auditor_of", "relation", "value", 5, _company_years, auditor_of, "AUDITED_BY"
    ),
    Template(
        "exchanges_of", "relation", "set", 3, _companies, exchanges_of, "LISTED_ON"
    ),
    Template(
        "segments_of",
        "relation",
        "set",
        5,
        _label_candidates("Segment"),
        _member_set_answer("Segment", "segments_of"),
        "HAS_SEGMENT",
    ),
    Template(
        "geographies_of",
        "relation",
        "set",
        4,
        _label_candidates("Geography"),
        _member_set_answer("Geography", "geographies_of"),
        "OPERATES_IN",
    ),
    Template(
        "products_of",
        "relation",
        "set",
        4,
        _label_candidates("Product"),
        _member_set_answer("Product", "products_of"),
        "SELLS",
    ),
    Template("member_value", "relation", "value", 5, _member_values, member_value),
    Template(
        "filed_items", "relation", "set", 4, _company_quarters, filed_items, "8-K"
    ),
    Template(
        "companies_in_country",
        "aggregation",
        "set",
        8,
        _country_candidates,
        companies_in_country,
        "OPERATES_IN",
    ),
    Template(
        "companies_by_auditor",
        "aggregation",
        "set",
        6,
        _auditor_candidates,
        companies_by_auditor,
        "AUDITED_BY",
    ),
    Template(
        "companies_filed_item",
        "aggregation",
        "set",
        7,
        _item_candidates,
        companies_filed_item,
        "8-K",
    ),
    Template(
        "companies_on_exchange",
        "aggregation",
        "set",
        4,
        _exchange_candidates,
        companies_on_exchange,
        "LISTED_ON",
    ),
    Template(
        "cohort_top",
        "ranking",
        "ranking",
        12,
        _top_candidates,
        cohort_top,
        limit=("order", "asc", ASC_SHARE),
    ),
    Template(
        "named_ranking", "ranking", "ranking", 8, _named_candidates, named_ranking
    ),
    Template(
        "shared_auditor_peers",
        "multi_hop",
        "set",
        9,
        _peer_candidates,
        shared_auditor_peers,
        "AUDITED_BY",
    ),
    Template(
        "auditor_and_country",
        "multi_hop",
        "set",
        8,
        _auditor_country_candidates,
        auditor_and_country,
        "AUDITED_BY|OPERATES_IN",
    ),
    Template(
        "filter_then_rank",
        "multi_hop",
        "value",
        8,
        _country_candidates,
        filter_then_rank,
        "OPERATES_IN",
    ),
    Template(
        "metric_trend", "temporal_change", "series", 8, _trend_candidates, metric_trend
    ),
    Template(
        "member_first_seen",
        "temporal_change",
        "value",
        5,
        _usable_members,
        member_first_seen,
    ),
    Template(
        "member_last_seen",
        "temporal_change",
        "value",
        3,
        _usable_members,
        member_last_seen,
    ),
    Template(
        "auditor_change",
        "temporal_change",
        "value",
        4,
        _companies,
        auditor_change,
        "AUDITED_BY",
    ),
)
TEMPLATES: dict[str, Template] = {template.name: template for template in _ALL}


def answer_for(
    tables: GraphTables,
    directory: Directory,
    template: str,
    params: Mapping[str, str],
) -> GraphAnswer | None:
    """The answer of `template` for `params` on the current layer 1 (None when
    the template is unknown or a rule rejects it); derived params are recomputed."""

    found = TEMPLATES.get(template)
    if found is None:
        return None
    try:
        return found.answer(tables, directory, params)
    except ValidationError:
        raise
    except (KeyError, ValueError):  # missing or malformed params
        return None
