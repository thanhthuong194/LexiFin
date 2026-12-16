"""Graph answer scoring (Appendix B §4.1 with Part 0 R17, R19, R22): whether
a text names an answer item, set/ranking/series scores, and whether
delivered passages cover an item. Shared by `checks`, `answer_eval` and
`retrieval_eval`.

Names match as whole words on folded text (`đ` -> `d`): a name's tokens
joined by `[^a-z0-9]*`, so "Linked In" = "LinkedIn" while "Mac" is not in
"macroeconomic". Vietnamese country names (`GEO_VI`) match case-sensitive
whole words on the text as written, in answers only.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, NamedTuple

from src.evals.graph_data import (
    AUDITOR_SHORT,
    EIGHT_K_ITEMS,
    EXCHANGE_NAMES,
    GEO_ALIASES,
    GEO_VI,
    clean_name,
)
from src.evals.graph_templates import country_name, quarter_span
from src.evals.mentions import (
    _fold,
    asks_lowest,
    in_order,
    mention_positions,
    names_company,
)
from src.evals.numbers import Expected, states_direction, states_expected
from src.evals.testset import AnswerItem, CompanyRef, GraphAnswer
from src.rag_engine.layer1_terms import FISCAL_LABEL
from src.rag_engine.retrieval.graph_facts import LAYER1_CORPUS
from src.rag_engine.retrieval.metrics import METRICS_CORPUS
from src.rag_engine.retrieval.relations import GRAPH_CORPUS
from src.rag_engine.universe import display_name

STRUCTURED_CORPORA = frozenset({METRICS_CORPUS, LAYER1_CORPUS, GRAPH_CORPUS})
# Amounts in text passages may sit in tables in millions or thousands.
TEXT_DECIMALS = (None, "-6", "-3")
AMOUNT_DIGITS = 3  # significant digits an answer must state
# Cells naming the company on a cohort, ranking or relation line.
COMPANY_CELLS = ("company", "subject")
NONE_CELL = "–"
_TOKEN = re.compile(r"[a-z0-9]+")
_ISO_DATE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_QUARTER_WORDS = {
    "1": r"q1|first quarter|quy 1|quy i",
    "2": r"q2|second quarter|quy 2|quy ii",
    "3": r"q3|third quarter|quy 3|quy iii",
    "4": r"q4|fourth quarter|quy 4|quy iv",
}
_CALENDAR_QUARTER = re.compile(r"^(\d{4})-Q([1-4])$")
_FISCAL = re.compile(r"^FY(\d{4}(?: Q[1-4])?)$")
_PERIOD_ORDER = {"Q1": 1, "Q2": 2, "Q3": 3, "FY": 4}

Passage = Mapping[str, Any]


# --- names ---------------------------------------------------------------------------


def _name_pattern(name: str) -> re.Pattern[str] | None:
    tokens = _TOKEN.findall(_fold(name))
    if not tokens:
        return None
    return re.compile(rf"(?<![a-z0-9]){'[^a-z0-9]*'.join(tokens)}(?![a-z0-9])")


def has_name(text: str, names: Iterable[str]) -> bool:
    """`text` names one of `names` as whole words (R22)."""

    folded = _fold(text)
    return any(
        (pattern := _name_pattern(name)) is not None and pattern.search(folded)
        for name in names
    )


def _has_vi(text: str, names: Iterable[str]) -> bool:
    """Case-sensitive whole words on the text as written (GEO_VI)."""

    return any(
        re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) is not None
        for name in names
    )


def _has_code(text: str, code: str) -> bool:
    return re.search(rf"(?<![\d.]){re.escape(code)}(?!\d)", text) is not None


def _half(amount: Decimal) -> Decimal:
    """Half a unit of the AMOUNT_DIGITS-th significant digit."""

    if amount == 0:
        return Decimal(0)
    return Decimal(5) * Decimal(10) ** (amount.adjusted() - AMOUNT_DIGITS)


def states_amount(
    text: str, value: str, decimals: Sequence[str | None] = (None,)
) -> bool:
    """`text` states `value` to AMOUNT_DIGITS significant digits (any sign;
    Vietnamese formats through `states_expected`)."""

    try:
        amount = abs(Decimal(value))
    except InvalidOperation:
        return False
    half = _half(amount)
    return any(states_expected(text, Expected(amount, d, half)) for d in decimals)


def _year_quarter(label: str) -> tuple[int, str] | None:
    """(year, `FY`/`Q1`..`Q3`) of a fiscal label `FY2024` / `FY2024 Q1`."""

    if not FISCAL_LABEL.match(label):
        return None
    year, _, period = label.removeprefix("FY").partition(" ")
    return int(year), period or "FY"


def _asked_period(label: str) -> tuple[int, str] | None:
    """(year, quarter digit or "") of `FY2024`, `FY2024 Q2` or `2024-Q1`."""

    if parsed := _year_quarter(label):
        return parsed[0], "" if parsed[1] == "FY" else parsed[1].removeprefix("Q")
    if calendar := _CALENDAR_QUARTER.match(label):
        return int(calendar.group(1)), calendar.group(2)
    return None


def states_period(text: str, label: str) -> bool:
    """`text` names a fiscal label: its year (with a fiscal word or alone);
    a quarter also needs Q2 / "second quarter" / "quý 2"."""

    asked = _asked_period(label)
    if asked is None:
        return label in text
    year, quarter = asked
    if re.search(rf"(?<!\d){year}(?!\d)", text) is None:
        return False
    if not quarter:
        return True
    words = _QUARTER_WORDS[quarter]
    return re.search(rf"(?<![a-z0-9])(?:{words})(?![a-z0-9])", _fold(text)) is not None


def item_names(item: AnswerItem) -> tuple[str, ...]:
    """The label and accepted spellings (member_names leaves out the label's key)."""

    return (item.label, *item.names)


def item_named(text: str, item: AnswerItem) -> bool:
    """`text` names the item (B §4.1 with R22)."""

    if item.kind == "company":
        return item.company is not None and names_company(text, item.company)
    if item.kind in ("member", "auditor", "exchange"):
        return has_name(text, item_names(item))
    if item.kind == "item_code":
        code = item.value or item.label.removeprefix("Item ").strip()
        return _has_code(text, code) or has_name(text, item.names)
    if item.kind == "amount":
        return item.value is not None and states_amount(text, item.value)
    return states_period(text, item.value or item.label)  # period


def wrong_named(
    text: str, graph: GraphAnswer, anchors: Collection[str] = ()
) -> list[str]:
    """Cohort companies that are not items and distractors the text names;
    excluded IDs and `anchors` (CIKs of companies the question names) never count."""

    answers = {i.company.cik for i in graph.items if i.company and i.kind == "company"}
    skip = answers | set(graph.excluded) | set(anchors)
    wrong = [
        c.name for c in graph.cohort if c.cik not in skip and names_company(text, c)
    ]
    wrong += [d.label for d in graph.distractors if item_named(text, d)]
    return wrong


def set_scores(
    text: str, graph: GraphAnswer, anchors: Collection[str] = ()
) -> tuple[float, float | None, float]:
    """(recall, precision, f1) over the non-hop items; precision None when
    nothing is named, f1 0 when recall is 0."""

    answers = graph.answers
    named = sum(item_named(text, item) for item in answers)
    wrong = len(wrong_named(text, graph, anchors))
    recall = named / len(answers)
    precision = named / (named + wrong) if named + wrong else None
    if not recall or not precision:
        return recall, precision, 0.0
    return recall, precision, 2 * precision * recall / (precision + recall)


def ranking_holds_graph(
    text: str, graph: GraphAnswer, *asked: str, anchors: Collection[str] = ()
) -> bool:
    """`text` names the ranked companies in order (each by its mention
    nearest its value), reversed when the question or text asks for the
    lowest; for `cohort_top`, no other cohort company before the last item."""

    items = [i for i in graph.answers if i.company is not None]
    companies: list[CompanyRef] = [i.company for i in items if i.company]
    values = [(i.value, None) if i.value else None for i in items]
    if not in_order(text, companies, values, reverse=asks_lowest(text, *asked)):
        return False
    if graph.template != "cohort_top":
        return True
    last = max(max(mention_positions(text, c)) for c in companies)
    ranked = {c.cik for c in companies} | set(graph.excluded) | set(anchors)
    return not any(
        min(found) < last
        for c in graph.cohort
        if c.cik not in ranked and (found := mention_positions(text, c))
    )


def series_holds(text: str, graph: GraphAnswer) -> bool:
    """Every (period, value) of the series stated, and the direction of `change`."""

    for item in graph.answers:
        if item.value is None or not states_amount(text, item.value):
            return False
        if item.period is not None and not states_period(text, item.period):
            return False
    return graph.change is not None and states_direction(text, graph.change)


def answer_exact(
    text: str, graph: GraphAnswer, *asked: str, anchors: Collection[str] = ()
) -> bool:
    """value: the item named (a company item with a value also states it);
    set: every answer named and nothing wrong; ranking: in order; series:
    `series_holds`."""

    if graph.shape == "value":
        item = graph.answers[0]
        valued = item.kind == "company" and item.value is not None
        if valued and not states_amount(text, item.value or ""):
            return False
        return item_named(text, item)
    if graph.shape == "set":
        recall, _, _ = set_scores(text, graph, anchors)
        return recall == 1 and not wrong_named(text, graph, anchors)
    if graph.shape == "ranking":
        return all(item_named(text, i) for i in graph.answers) and (
            ranking_holds_graph(text, graph, *asked, anchors=anchors)
        )
    return series_holds(text, graph)


# --- predicate tokens (R9) ------------------------------------------------------------


def _member_display(graph: GraphAnswer, member_id: str) -> list[str]:
    names: list[str] = []
    for row in graph.rows:
        if row.table == "members" and row.key.get("member_id") == member_id:
            shown = row.shown.get("display_name", "")
            names += [shown, display_name(shown)]
    for item in graph.items:
        rows = [graph.rows[i] for i in item.rows]
        if item.kind in ("auditor", "exchange") and any(
            r.key.get("member_id") == member_id for r in rows
        ):
            names += item_names(item)
    return [n for n in dict.fromkeys(names) if n]


class PredicateToken(NamedTuple):
    names: tuple[str, ...]  # whole words on folded text (R22)
    codes: tuple[str, ...] = ()  # 8-K item codes
    vi: tuple[str, ...] = ()  # GEO_VI names, answers only


def predicate_tokens(graph: GraphAnswer, *, answer: bool) -> list[PredicateToken]:
    """Tokens of `params["predicate"]` (R9): country = geo name + aliases
    (+ GEO_VI in answers); auditor = display name + short names; exchange =
    display name + code; item = code (+ key phrase in answers)."""

    found: list[PredicateToken] = []
    for token in filter(None, graph.params.get("predicate", "").split("|")):
        if token.startswith("country:"):
            iso = token.removeprefix("country:")
            names = (country_name(iso), *GEO_ALIASES.get(iso, ()))
            found.append(
                PredicateToken(names, vi=GEO_VI.get(iso, ()) if answer else ())
            )
        elif token.startswith("item:"):
            code = token.removeprefix("item:")
            phrase = EIGHT_K_ITEMS.get(code)
            names = (phrase,) if answer and phrase else ()
            found.append(PredicateToken(names, codes=(code,)))
        elif token.startswith("auditor:"):
            short = AUDITOR_SHORT.get(token, ())
            found.append(PredicateToken((*_member_display(graph, token), *short)))
        else:
            code = token.removeprefix("exchange:")
            others = EXCHANGE_NAMES.get(token, ())
            found.append(
                PredicateToken((*_member_display(graph, token), code, *others))
            )
    return found


def token_on(text: str, token: PredicateToken) -> bool:
    return (
        any(_has_code(text, code) for code in token.codes)
        or has_name(text, token.names)
        or _has_vi(text, token.vi)
    )


def predicate_named(text: str, graph: GraphAnswer, *, answer: bool = True) -> bool:
    """`text` names every predicate token (True without a predicate)."""

    return all(token_on(text, t) for t in predicate_tokens(graph, answer=answer))


# --- coverage (R19) ---------------------------------------------------------------------


_HEADER_CELLS = frozenset(
    {"member", "filing date", "company", "rank", "metric", "subject"}
)


def _rows(text: str) -> Iterable[dict[str, str]]:
    """Cells of each ` | ` line under a header (R19), keyed by header cell,
    plus the whole line under ""; free-text lines are skipped. A header is
    the first ` | ` line, or one whose first cell is a header name."""

    header: list[str] | None = None
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(" | ")]
        if len(cells) < 2:
            continue
        if header is None or cells[0] in _HEADER_CELLS:
            header = cells
        elif len(cells) == len(header):
            yield dict(zip(header, cells, strict=True)) | {"": line}


def _label_in(cell: str, label: str) -> bool:
    return label in [part.strip() for part in cell.split(",")]


def _within(label: str, first: str, last: str) -> bool:
    found = [_year_quarter(x) for x in (label, first, last)]
    if any(f is None for f in found):
        return False
    keys = [(f[0], _PERIOD_ORDER[f[1]]) for f in found if f is not None]
    return keys[1] <= keys[0] <= keys[2]


def _in_quarter(line: str, quarter: str) -> bool:
    start, end = quarter_span(quarter)
    for year, month, day in _ISO_DATE.findall(line):
        try:
            found = date(int(year), int(month), int(day))
        except ValueError:
            continue
        if start <= found <= end:
            return True
    return False


def _december_year_end(item: AnswerItem, graph: GraphAnswer) -> bool:
    """The item's rows show its company's fiscal quarters ending with
    calendar quarters (FY end in December)."""

    cik = item.company.cik if item.company else None
    for index in item.rows:
        row = graph.rows[index]
        if cik and row.key.get("cik", cik) != cik:
            continue
        shown = row.shown
        for end, label in (
            ("period_end", "fiscal_label"),
            ("first_period_end", "first_fiscal"),
            ("last_period_end", "last_fiscal"),
        ):
            day, fiscal = shown.get(end, ""), shown.get(label, "")
            found = _FISCAL.match(fiscal)
            if not found or not day[5:7].isdigit():
                continue
            quarter = found.group(1)[6:]  # "" (FY) or "1".."3"
            if int(day[5:7]) == (3 * int(quarter) if quarter else 12):
                return True
    return False


def _period_ok(row: Mapping[str, str], item: AnswerItem, graph: GraphAnswer) -> bool:
    period = item.period
    if period is None:
        return True
    cells = (row.get("asked", ""), row.get("fiscal period", ""))
    calendar = _CALENDAR_QUARTER.match(period)
    if calendar:
        label = f"CY{calendar.group(1)} Q{calendar.group(2)}"
        return any(_label_in(c, label) for c in cells) or _in_quarter(row[""], period)
    labels = [period]
    fiscal = _FISCAL.match(period)
    if fiscal and _december_year_end(item, graph):
        labels.append(f"CY{fiscal.group(1)}")  # calendar = fiscal in December
    if any(_label_in(c, label) for c in cells for label in labels):
        return True
    return item.kind in ("auditor", "exchange") and _within(
        period, row.get("first FY", NONE_CELL), row.get("last FY", NONE_CELL)
    )


def _subject_ok(passage: Passage, row: Mapping[str, str], item: AnswerItem) -> bool:
    company = item.company
    if company is None:
        return True
    cik = passage.get("cik") or ""
    if cik:
        return bool(cik == company.cik)
    cell = next((row[c] for c in COMPANY_CELLS if c in row), None)
    return cell is not None and names_company(cell, company)


def _period_names(item: AnswerItem, graph: GraphAnswer) -> tuple[str, ...]:
    """Names of the member or auditor a period item is about (its rows[0])."""

    row = graph.rows[item.rows[0]] if item.rows else None
    if row is None:
        return ()
    shown = row.shown.get("display_name", "")
    names = [shown, clean_name(shown), display_name(shown)] if shown else []
    for other in graph.items:
        if other is not item and other.rows[:1] == item.rows[:1]:
            names += item_names(other)
    return tuple(n for n in dict.fromkeys(names) if n)


def _token_ok(
    text: str, item: AnswerItem, graph: GraphAnswer, decimals: Sequence[str | None]
) -> bool:
    if item.kind == "company":
        if item.value is not None:
            return states_amount(text, item.value, decimals)
        return predicate_named(text, graph, answer=False)
    if item.kind == "amount":
        return item.value is not None and states_amount(text, item.value, decimals)
    if item.kind == "period":
        return has_name(text, _period_names(item, graph))
    return item_named(text, item)


def _line_covers(
    passage: Passage, row: Mapping[str, str], item: AnswerItem, graph: GraphAnswer
) -> bool:
    if not _subject_ok(passage, row, item):
        return False
    if not _token_ok(row[""], item, graph, (None,)):
        return False
    if item.kind == "period":
        value = item.value or item.label
        return value in (row.get("first FY"), row.get("last FY"))
    return _period_ok(row, item, graph)


def item_covered(
    passages: Sequence[Passage], item: AnswerItem, graph: GraphAnswer
) -> bool:
    """One structured line, or one text passage, covers the item (R19)."""

    for passage in passages:
        text = passage.get("text", "")
        if passage.get("corpus") in STRUCTURED_CORPORA:
            if any(_line_covers(passage, row, item, graph) for row in _rows(text)):
                return True
            continue
        company = item.company
        if company is not None:
            cik = passage.get("cik")
            named = cik == company.cik if cik else names_company(text, company)
            if not named:
                continue
        if not _token_ok(text, item, graph, TEXT_DECIMALS):
            continue
        if item.kind == "period" and not states_period(text, item.value or item.label):
            continue
        return True
    return False


def coverage(passages: Sequence[Passage], graph: GraphAnswer) -> list[bool]:
    """Per item, hops included."""

    return [item_covered(passages, item, graph) for item in graph.items]


def covered_items(passage: Passage, graph: GraphAnswer) -> list[int]:
    """Indexes of the items one passage covers."""

    return [
        i for i, item in enumerate(graph.items) if item_covered([passage], item, graph)
    ]
