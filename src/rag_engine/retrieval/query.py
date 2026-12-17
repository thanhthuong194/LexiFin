"""Read a question once before search: language, per-corpus search text,
corpora, companies, periods, forms, topics.

One structured call to the query model (`[chat.query]`) does it all; its
schema has one required search text per corpus language (`analysis_model`),
and a text missing or left in the question's language is translated by a
second short call. When there is no model or it fails, rules give the same
plan without translation (the multilingual embedding still matches; BM25
then only matches names and numbers). The model's values are checked against each corpus's vocabulary,
and an unknown value is dropped rather than failing the plan.
"""

from __future__ import annotations

import calendar as calendar_module
import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from functools import cache
from typing import Any, Literal

from pydantic import BaseModel, Field, create_model

from src.llm import ChatModel, ChatOptions, LLMError, Message, generate_structured
from src.rag_engine.generation.answer import language_name
from src.rag_engine.layer1_terms import EVENT_ITEMS, item_code
from src.rag_engine.retrieval.companies import VIETNAMESE
from src.rag_engine.retrieval.corpora import CorpusProfile
from src.rag_engine.retrieval.graph_facts import (
    KINDS,
    MAX_FILTERS,
    MAX_NAMES,
    MAX_ROWS,
    SECTORS,
    CohortFilter,
    FactAsk,
    sector_name,
)
from src.rag_engine.retrieval.metrics import METRICS
from src.rag_engine.retrieval.relations import RELATIONS, GraphVocabulary, sic_codes

PERIODS = ("FY", "Q1", "Q2", "Q3", "Q4")
_MIN_YEAR, _MAX_YEAR = 1990, 2100


class CompanyMention(BaseModel):
    name: str = Field(
        description="Official company name, e.g. 'Alphabet Inc.' when the user "
        "says Google, 'Meta Platforms, Inc.' for Facebook"
    )
    ticker: str | None = Field(description="US stock ticker if known, e.g. GOOGL")


class SearchTexts(BaseModel):
    """The question per corpus language: one field per language, named by
    its ISO 639-1 code (`analysis_model` adds them)."""


class QueryAnalysis(BaseModel):
    """What the query model returns."""

    language: str = Field(description="ISO 639-1 code of the question, e.g. vi, en")
    corpora: list[str] = Field(description="Collections that can answer it")
    searches: SearchTexts = Field(
        default_factory=SearchTexts,
        description="The question in each collection language",
    )
    companies: list[CompanyMention]
    fiscal_years: list[int]
    fiscal_periods: list[str] = Field(description="FY, Q1, Q2, Q3 or Q4")
    period_basis: Literal["fiscal", "calendar"] = Field(
        description="Whether the years and quarters are the company's fiscal "
        "ones or calendar ones"
    )
    forms: list[str]
    topics: list[str]
    wants_latest: bool
    filed_months: list[str] = Field(
        default_factory=list,
        description="YYYY-MM of each month the user names as when a filing was "
        "filed or an event happened",
    )


class FactAskModel(BaseModel):
    kind: str = Field(description="Kind of fact (see list)")
    names: list[str] = Field(
        description="Names narrowing it, or 8-K item codes; empty = all"
    )


class CohortFilterModel(BaseModel):
    kind: str = Field(description="Kind of condition (see list)")
    names: list[str] = Field(
        description="Names, 8-K item codes, sectors or SIC codes the companies "
        "must have"
    )
    like_company: str | None = Field(
        description="Official name of a company whose own values of this kind "
        "the companies must share; null otherwise"
    )


@cache
def analysis_model(
    languages: tuple[str, ...],
    *,
    metrics: bool = False,
    relations: bool = False,
    layer1: bool = False,
) -> type[QueryAnalysis]:
    """`QueryAnalysis` whose `searches` requires one text per language, so a
    strict schema cannot leave a corpus without its search text; with
    `metrics`, also the metric ids, with `relations` the relation kinds, risk
    codes and SIC codes, with `layer1` the layer-1 asks (company facts,
    cohort, ranking; implies `metrics`). Only then, so the schema, prompt and
    cached replies stay as before when the metric table or graphs are off."""

    fields: dict[str, Any] = {
        code: (
            str,
            Field(
                description=f"The question written in {language_name(code)}, "
                "whatever language the user wrote in"
            ),
        )
        for code in languages
    }
    texts = create_model("SearchTexts", __base__=SearchTexts, **fields)
    extra: dict[str, Any] = (
        {"metrics": (list[str], Field(description="Metric ids the answer needs"))}
        if metrics or layer1
        else {}
    )
    if relations:
        extra |= {
            "relations": (
                list[str],
                Field(description="Relation kinds the answer needs"),
            ),
            "risk_codes": (list[str], Field(description="Risk codes asked about")),
            "sic_codes": (
                list[str],
                Field(description="SIC codes of an industry the question names"),
            ),
        }
    if layer1:
        extra |= {
            "company_facts": (
                list[FactAskModel],
                Field(description="Layer-1 facts about the named companies"),
            ),
            "cohort": (
                list[CohortFilterModel],
                Field(description="Conditions every listed company must meet"),
            ),
            "rank_order": (
                Literal["none", "highest", "lowest"],
                Field(description="Rank the listed companies by the first metric"),
            ),
            "rank_basis": (
                Literal["company_total", "member_value"],
                Field(
                    description="Rank by the company total or by the value of "
                    "the matched place/product/segment"
                ),
            ),
            "rank_limit": (
                int,
                Field(
                    description="How many the question asks for (top 5 -> 5); "
                    "0 when not said"
                ),
            ),
        }
    model: type[QueryAnalysis] = create_model(
        "QueryAnalysis", __base__=QueryAnalysis, searches=(texts, ...), **extra
    )
    return model


@dataclass(frozen=True)
class Mention:
    name: str
    ticker: str | None = None


@dataclass(frozen=True)
class QueryPlan:
    """A checked analysis: every value is one the corpora know."""

    question: str
    language: str
    corpora: tuple[str, ...]
    # Corpus language -> search text in that language.
    texts: Mapping[str, str]
    companies: tuple[Mention, ...] = ()
    fiscal_years: tuple[int, ...] = ()
    fiscal_periods: tuple[str, ...] = ()
    # Years/quarters are calendar ones (match by period end), not fiscal.
    calendar: bool = False
    forms: tuple[str, ...] = ()
    topics: tuple[str, ...] = ()
    wants_latest: bool = False
    # "YYYY-MM" months a filing (mostly an 8-K) was filed in, as the user
    # names them ("8-K filed in April 2022"); search turns them into
    # filing-date windows. Years only dating such a filing are not in
    # `fiscal_years`.
    filed_months: tuple[str, ...] = ()
    # Fiscal years relative to each company's current one ("this fiscal
    # year" 0, "last fiscal year" -1); the retriever resolves them from the
    # company's newest filing into `fiscal_years`.
    fiscal_offsets: tuple[int, ...] = ()
    # Metric ids (`metrics.METRICS`) whose company totals the question needs.
    metrics: tuple[str, ...] = ()
    # Relation kinds (`relations.RELATIONS`) read from the graph, risk codes
    # (of its `RiskCategory` nodes) and SIC prefixes for `exposed_to_risk`.
    relations: tuple[str, ...] = ()
    risk_codes: tuple[str, ...] = ()
    sic_codes: tuple[str, ...] = ()
    # Layer-1 asks (`graph_facts`): facts of the named companies, AND-ed
    # cohort conditions, and a ranking of the cohort by the first metric.
    company_facts: tuple[FactAsk, ...] = ()
    cohort: tuple[CohortFilter, ...] = ()
    rank_order: Literal["none", "highest", "lowest"] = "none"
    rank_basis: Literal["company_total", "member_value"] = "company_total"
    rank_limit: int = 0
    source: Literal["llm", "rules"] = "rules"
    notes: tuple[str, ...] = field(default=())

    def text_for(self, language: str) -> str:
        return self.texts.get(language) or self.question

    @property
    def has_period(self) -> bool:
        return bool(
            self.fiscal_years
            or self.fiscal_periods
            or self.filed_months
            or self.fiscal_offsets
        )


def _languages(corpora: Mapping[str, CorpusProfile]) -> tuple[str, ...]:
    return tuple(sorted({p.language for p in corpora.values()}))


def _system_prompt(
    corpora: Mapping[str, CorpusProfile],
    today: date,
    *,
    metrics: bool = False,
    graph: GraphVocabulary | None = None,
    layer1: bool = False,
) -> str:
    languages = _languages(corpora)
    lines = [
        (
            "You prepare a user's question for search over document collections. "
            f"Today is {today.isoformat()}."
        ),
        "",
        "Collections:",
    ]
    for profile in corpora.values():
        lines.append(
            f"- {profile.name} (language {profile.language}): {profile.description}. "
            f"Forms: {', '.join(profile.forms)}."
        )
        lines.append("  Topics (sections):")
        lines += [f"  - {topic}: {what}" for topic, what in profile.topics.items()]
    lines += [
        "",
        "Fill every field:",
        "- language: ISO 639-1 code of the question.",
        "- corpora: names of the collections that can answer it (all when unsure).",
        (
            "- searches: one field per collection language, named by its code "
            f"({', '.join(languages)}). Each holds the question written in THAT "
            "language, whatever language the user wrote in: a Vietnamese question "
            "gets an English text in `en`. One complete, standalone question (a "
            "question, not keywords: the reranker judges passages against it). "
            "Translate faithfully, use the words filings use (doanh thu -> revenue "
            "/ net sales, lợi nhuận -> net income, rủi ro -> risk factors), say what "
            "pronouns refer to, write official company names instead of tickers "
            "(Apple Inc., not AAPL), keep numbers and periods. Never answer the "
            "question."
        ),
        (
            "- companies: every company the question is about, with its official name "
            "and US ticker; empty when none."
        ),
        (
            "- fiscal_years: every year asked about (a range 2021-2024 -> 2021, 2022, "
            "2023, 2024); resolve relative years from today ('last year', 'năm "
            "ngoái'); not a year that only dates a filing (that goes in "
            "filed_months); empty when none."
        ),
        (
            "- fiscal_periods: exactly FY, Q1, Q2, Q3 or Q4, never with a year "
            "('Q2 2024' -> Q2 here, 2024 in fiscal_years): FY for a full year, Q1-Q4 "
            "for a quarter. Year-to-date figures are in a quarter's 10-Q: first half "
            "/ six months / H1 / 6 tháng đầu năm / nửa đầu năm -> Q2 only; nine "
            "months / 9 tháng đầu năm -> Q3 only; 'last six months' is no period. "
            "A partial period ending on a stated date ('six months ended March 30, "
            "2024') -> that date's nearest calendar quarter (Q1 2024), basis "
            "calendar. "
            "A balance at a date with a year ('as of September 30, 2022', 'tại "
            "ngày 30/9/2022') -> the calendar quarter whose end is nearest "
            "(September 30 -> Q3, January 26, 2025 -> Q4 2024), basis calendar; a "
            "year-end date ('fiscal year ended September 28, 2024') -> FY of that "
            "year. Empty when the question names no period."
        ),
        (
            "- period_basis: fiscal when the user says fiscal / FY / năm tài chính, or "
            "names a quarter the way companies report it (Q2 2024, Q2 FY24, second "
            "quarter of fiscal 2024); calendar for a plain year ('revenue in 2024', "
            "'năm 2024', 'last year'), explicit months (July-September 2025), a date "
            "('as of September 30, 2022') or part of a plain year ('first half of "
            "2025'). Part of a fiscal year stays fiscal ('first half of fiscal 2027 "
            "(six months to July 26, 2026)' -> Q2, 2027, fiscal; 'first nine months "
            "of fiscal 2026' -> Q3, 2026, fiscal). NVIDIA's fiscal 2025 ended in "
            "January 2025, so 'NVIDIA in 2024' is calendar."
        ),
        (
            "- filed_months: YYYY-MM of each month the user names as when a filing "
            "was filed or an event happened ('8-K filed in April 2022' -> 2022-04, "
            "'March 2023 bylaw amendment' -> 2023-03, '8-K nộp tháng 1/2025' -> "
            "2025-01); not a period end ('quarter ended March 2023' is Q1 2023). When "
            "it identifies an 8-K, leave fiscal_years and fiscal_periods empty ('the "
            "2021 shareholder letter filed with an April 2022 8-K' -> filed_months "
            "2022-04, no years). Empty when none."
        ),
        (
            "- forms: only forms the user explicitly asks for (annual report -> 10-K, "
            "quarterly report -> 10-Q, current report -> 8-K); otherwise empty."
        ),
        (
            "- topics: the topics most likely to hold the answer (at most 3); empty "
            "when unsure."
        ),
        (
            "- wants_latest: true when the user asks for the most recent information "
            "('latest', 'gần nhất', 'hiện nay') without naming a period."
        ),
    ]
    if metrics or layer1:
        lines.append(
            "- metrics: ids of the company-wide financial figures whose values the "
            "answer needs, including every input of a ratio or change ('R&D as a "
            "share of revenue' -> rd_expense, revenue); empty when it needs no "
            + (
                "such value (risks to revenue growth); for a segment, product or "
                "region figure give the metric too (Japan revenue -> revenue). Ids:"
                if layer1
                else "such value (risks to revenue growth, a segment, product or "
                "region figure). Ids:"
            )
        )
        lines += [f"  - {metric}: {what}" for metric, what in METRICS.items()]
    if layer1:
        lines += _layer1_prompt()
    if graph is not None:
        lines.append(
            "- relations: kinds of relations between companies, people and risks "
            "the answer needs, read from a graph built from the filings ('who "
            "supplies Apple' -> suppliers_of; 'directors Apple and Nike share' -> "
            "people_at_both); empty when it needs none. Kinds:"
        )
        lines += [f"  - {kind}: {what}" for kind, what in RELATIONS.items()]
        lines.append(
            "- risk_codes: for exposed_to_risk, the risk codes the question asks "
            "about; empty otherwise. Codes: "
            + (", ".join(graph.risk_codes) if graph.risk_codes else "none available.")
        )
        lines.append(
            "- sic_codes: for exposed_to_risk, 2-4 digit SIC codes of an industry "
            "the question restricts companies to (semiconductors -> 3674, banks -> "
            "602); empty when none."
        )
    return "\n".join(lines)


def _layer1_prompt() -> list[str]:
    """Prompt lines for the layer-1 asks (only with a layer-1 graph)."""

    facts = [f"  - {name}: {kind.title}" for name, kind in KINDS.items() if kind.facts]
    return [
        (
            "- company_facts: facts about the named companies read from their XBRL "
            "and cover pages, one entry per kind, with names that narrow it "
            '("Apple\'s iPhone revenue in FY2024" -> products ["iPhone"] plus '
            'metrics revenue; "who audits Apple" -> auditors []; "8-Ks Apple '
            'filed about executive changes in 2024" -> events_8k ["5.02"]); '
            "empty when none. Kinds:"
        ),
        *facts,
        (
            "- cohort: only when the question asks WHICH companies (a list, count "
            "or ranking) meet conditions; every condition they must all meet (at "
            f'most {MAX_FILTERS}), kind plus names, or like_company for "the same '
            "<kind> as company X\" ('companies audited by the same firm as Apple "
            "that report revenue in China' -> [{auditors, [], Apple Inc.}, "
            '{geographies, ["China"]}]). Extra kinds: sector (names from: '
            f"{', '.join(SECTORS)}), industry (2-4 digit SIC codes: banks -> 602, "
            "semiconductors -> 3674, oil and gas -> 13, REITs -> 6798). Empty for "
            "questions about named companies only."
        ),
        (
            "- names: places as English names (China, Germany, California) or "
            "regions as filings write them (Europe, Asia Pacific, EMEA, "
            "International); audit firms by firm name (Deloitte, PwC, Ernst & "
            "Young, KPMG); exchanges NYSE / Nasdaq; products and segments as the "
            "company names them (iPhone, Google Cloud, AWS). A firm, exchange, "
            "product or place is never in companies."
        ),
        (
            "- rank_order: highest / lowest when the question ranks the listed "
            'companies by a figure (the first of metrics): "top 5 banks by '
            'revenue in fiscal 2024" -> highest, rank_limit 5, metrics [revenue], '
            'cohort [{industry, ["602"]}]; none otherwise.'
        ),
        (
            "- rank_basis: member_value when the figure is that of the cohort's "
            'place, product or segment ("most revenue from China"), else '
            "company_total."
        ),
        "- rank_limit: the number asked (top 5 -> 5), 0 when not said.",
        "- 8-K items:",
        *(f"  - {code}: {title}" for code, title in EVENT_ITEMS.items()),
        (
            "- Years or quarters in which 8-Ks were filed are calendar unless the "
            "user says fiscal."
        ),
    ]


def analyze_query(  # noqa: PLR0913 - keyword-only optional asks
    question: str,
    corpora: Mapping[str, CorpusProfile],
    chat: ChatModel | None,
    today: date,
    *,
    metrics: bool = False,
    graph: GraphVocabulary | None = None,
    layer1: bool = False,
) -> QueryPlan:
    """The plan from the query model, or from rules when there is no model
    or its reply fails (the reason is kept in `notes`). `metrics`: also ask
    for metric ids (a metric table is loaded); `graph`: also ask for
    relation kinds, risk codes and SIC codes (a graph store is given);
    `layer1`: also ask for layer-1 facts, cohort and ranking (a layer-1
    graph is loaded; implies `metrics`)."""

    if chat is None:
        return rule_plan(
            question,
            corpora,
            notes=("no query model: rules",),
            today=today,
            layer1=layer1,
        )
    try:
        analysis, _ = generate_structured(
            chat,
            [Message.user(question)],
            analysis_model(
                _languages(corpora),
                metrics=metrics,
                relations=graph is not None,
                layer1=layer1,
            ),
            ChatOptions(
                system=_system_prompt(
                    corpora, today, metrics=metrics, graph=graph, layer1=layer1
                )
            ),
        )
    except LLMError as error:
        reason = f"query model failed ({type(error).__name__}: {error}): rules"
        return rule_plan(
            question, corpora, notes=(reason[:300],), today=today, layer1=layer1
        )
    return with_search_texts(
        checked_plan(
            question,
            analysis,
            corpora,
            today,
            risk_codes=graph.risk_codes if graph else (),
        ),
        corpora,
        chat,
    )


def _translation_prompt(language: str) -> str:
    return (
        f"Rewrite the user's question in {language_name(language)} for searching "
        "company filings: one complete, standalone question. Translate faithfully, "
        "use the words filings use (doanh thu -> revenue / net sales, lợi nhuận -> "
        "net income, vốn chủ sở hữu -> stockholders' equity), write official "
        "company names instead of tickers, keep numbers and periods. Reply with "
        "the question only; never answer it."
    )


def with_search_texts(
    plan: QueryPlan, corpora: Mapping[str, CorpusProfile], chat: ChatModel
) -> QueryPlan:
    """`plan` with a search text for each language of its corpora: a missing
    one is translated by a short call (none when the question is already in
    that language); when that fails too, search uses the question itself
    (noted)."""

    texts = dict(plan.texts)
    notes = list(plan.notes)
    asked_in = _question_language(plan.question)
    for language in _languages({c: corpora[c] for c in plan.corpora}):
        if texts.get(language) or language == asked_in:
            continue
        text, reason = _translate(chat, plan.question, language)
        if text and _in_language(text, language, plan.question):
            texts[language] = text
            notes.append(f"{language} search text translated separately")
        else:
            notes.append(
                f"no {language} search text ({reason}): the question is searched"[:300]
            )
    if texts == dict(plan.texts):
        return replace(plan, notes=tuple(notes))
    return replace(plan, texts=texts, notes=tuple(notes))


def _translate(chat: ChatModel, question: str, language: str) -> tuple[str, str]:
    """The model's translation (empty when the call failed), and how the
    call ended."""

    try:
        reply = chat.generate(
            [Message.user(question)], ChatOptions(system=_translation_prompt(language))
        )
    except LLMError as error:
        return "", f"{type(error).__name__}: {error}"
    text = reply.text.strip() if reply.stop_reason == "end" else ""
    return text, f"stop {reply.stop_reason}"


def _in_language(text: str, language: str, question: str) -> bool:
    """False when `text` is plainly not in `language`: Vietnamese letters in
    a text for an English corpus, or the question copied unchanged into
    another language's field."""

    if language == "en" and VIETNAMESE.search(text):
        return False
    return language == _question_language(question) or (
        text.strip() != question.strip()
    )


def _question_language(question: str) -> str:
    return "vi" if VIETNAMESE.search(question) else "en"


def checked_plan(
    question: str,
    analysis: QueryAnalysis,
    corpora: Mapping[str, CorpusProfile],
    today: date | None = None,
    *,
    risk_codes: Collection[str] = (),
) -> QueryPlan:
    """Keep only values the corpora (and the graph: `risk_codes`) know; no
    corpus left means all of them.
    Periods the model misreads most (partial years, dates, filing months,
    relative years against `today`) are completed from the question's own
    words, and forms the question does not name are dropped."""

    notes: list[str] = []
    chosen = tuple(dict.fromkeys(c for c in analysis.corpora if c in corpora))
    dropped = sorted(set(analysis.corpora) - set(chosen))
    if dropped:
        notes.append(f"unknown corpora dropped: {', '.join(dropped)}")
    chosen = chosen or tuple(corpora)
    profiles = [corpora[c] for c in chosen]
    languages = {p.language for p in profiles}
    proposed = {
        code.lower(): str(text).strip()
        for code, text in analysis.searches.model_dump().items()
        if str(text).strip()
    }
    texts = {
        code: text
        for code, text in proposed.items()
        if code in languages and _in_language(text, code, question)
    }
    if wrong := sorted((set(proposed) & languages) - set(texts)):
        notes.append(f"search texts not in their language dropped: {wrong}")
    forms = {f for p in profiles for f in p.forms}
    topics = {t for p in profiles for t in p.topics}
    plan_forms = _known((_form(f) for f in analysis.forms), forms)
    plan_topics = _known((t.lower() for t in analysis.topics), topics)
    for kind, given, kept in (
        ("forms", analysis.forms, plan_forms),
        ("topics", analysis.topics, plan_topics),
    ):
        if len(kept) < len(set(given)):
            notes.append(f"unknown {kind} dropped: {given}")
    # Not an 8-K for an event (a vote is in an 8-K the user need not name).
    named = (
        *_named_forms(question),
        *(("8-K",) if _EVENT_TOPIC.search(question) else ()),
    )
    if unnamed := [f for f in plan_forms if f not in named]:
        notes.append(f"forms the question does not name dropped: {unnamed}")
        plan_forms = tuple(f for f in plan_forms if f not in unnamed)
    parsed = [(value, _period(value)) for value in analysis.fiscal_periods]
    if unknown := [value for value, (period, _) in parsed if period is None]:
        notes.append(f"unknown periods dropped: {unknown}")
    periods = tuple(dict.fromkeys(p for _, (p, _) in parsed if p))
    years = {*analysis.fiscal_years, *(y for _, (_, y) in parsed if y)}
    relative = read_relative(question, today)
    words = _read_periods(relative.text)
    years = _plan_years(years, relative, words, notes, latest=analysis.wants_latest)
    periods, years, calendar = _completed(analysis, periods, years, words, notes)
    if relative.years and not words.fiscal:
        calendar = True
    if relative.offsets:
        calendar = False
    model_months = _model_months(question, analysis.filed_months, notes)
    filed = tuple(dict.fromkeys([*model_months, *words.filed_months]))
    kept_years, periods = _filed_scope(years, periods, filed, plan_forms, words)
    asked_metrics: list[str] = getattr(analysis, "metrics", [])
    metrics = tuple(dict.fromkeys(m for m in asked_metrics if m in METRICS))
    if unknown_metrics := sorted(set(asked_metrics) - set(metrics)):
        notes.append(f"unknown metrics dropped: {unknown_metrics}")
    relations, risks, sics = _graph_asks(analysis, risk_codes, notes)
    layer1 = _layer1_asks(analysis, metrics, notes)
    filed = _with_months(filed, relative)
    return QueryPlan(
        question=question,
        # Vietnamese letters decide: small models mislabel vi as en.
        language="vi"
        if VIETNAMESE.search(question)
        else analysis.language.lower() or "und",
        corpora=chosen,
        texts=texts,
        companies=tuple(
            dict.fromkeys(
                Mention(m.name.strip(), (m.ticker or "").strip().upper() or None)
                for m in analysis.companies
                if m.name.strip() or m.ticker
            )
        ),
        fiscal_years=kept_years,
        fiscal_periods=periods,
        calendar=calendar,
        forms=plan_forms,
        topics=plan_topics,
        wants_latest=analysis.wants_latest
        and not (kept_years or periods or filed or relative.offsets),
        filed_months=filed,
        fiscal_offsets=relative.offsets,
        metrics=metrics,
        relations=relations,
        risk_codes=risks,
        sic_codes=sics,
        company_facts=layer1.facts,
        cohort=layer1.cohort,
        rank_order=layer1.rank_order,
        rank_basis=layer1.rank_basis,
        rank_limit=layer1.rank_limit,
        source="llm",
        notes=tuple(notes),
    )


def _graph_asks(
    analysis: QueryAnalysis, risk_codes: Collection[str], notes: list[str]
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Known relation kinds, risk codes and well-formed SIC codes."""

    kept: list[tuple[str, ...]] = []
    for name, known in (("relations", RELATIONS), ("risk_codes", risk_codes)):
        asked: list[str] = getattr(analysis, name, [])
        values = tuple(dict.fromkeys(v for v in asked if v in known))
        if unknown := sorted(set(asked) - set(values)):
            notes.append(f"unknown {name} dropped: {unknown}")
        kept.append(values)
    asked_sics: list[str] = getattr(analysis, "sic_codes", [])
    sics = sic_codes(asked_sics)
    if unknown := sorted({s.strip() for s in asked_sics} - set(sics)):
        notes.append(f"unreadable sic_codes dropped: {unknown}")
    return kept[0], kept[1], sics


@dataclass(frozen=True)
class _Layer1Asks:
    facts: tuple[FactAsk, ...] = ()
    cohort: tuple[CohortFilter, ...] = ()
    rank_order: Literal["none", "highest", "lowest"] = "none"
    rank_basis: Literal["company_total", "member_value"] = "company_total"
    rank_limit: int = 0


# Member kinds whose values a member_value ranking reads.
_VALUE_KINDS = frozenset({"segments", "products", "geographies"})
_FACT_KINDS = frozenset(k for k, spec in KINDS.items() if spec.facts)
_COHORT_KINDS = frozenset(k for k, spec in KINDS.items() if spec.cohort)


def _layer1_asks(
    analysis: QueryAnalysis, metrics: tuple[str, ...], notes: list[str]
) -> _Layer1Asks:
    """Known layer-1 kinds with well-formed names (8-K item codes, sectors,
    SIC prefixes), merged fact kinds, at most `MAX_FILTERS` cohort
    conditions and a ranking only with a metric. Names are not checked
    against the graph here (the resolver notes misses)."""

    asked_facts: list[FactAskModel] = getattr(analysis, "company_facts", [])
    asked_cohort: list[CohortFilterModel] = getattr(analysis, "cohort", [])
    for name, kinds, allowed in (
        ("company_facts", {a.kind for a in asked_facts}, _FACT_KINDS),
        ("cohort", {c.kind for c in asked_cohort}, _COHORT_KINDS),
    ):
        if unknown := sorted(kinds - allowed):
            notes.append(f"unknown {name} kinds dropped: {unknown}")
    merged: dict[str, list[str]] = {}
    for ask in asked_facts:
        if ask.kind in _FACT_KINDS:
            merged.setdefault(ask.kind, []).extend(ask.names)
    facts = tuple(
        FactAsk(kind, _layer1_names(kind, names, notes))
        for kind, names in merged.items()
    )
    cohort = _layer1_cohort(asked_cohort, notes)
    order: Literal["none", "highest", "lowest"] = getattr(
        analysis, "rank_order", "none"
    )
    if order != "none" and not metrics:
        notes.append("rank needs a metric: dropped")
        order = "none"
    if order == "none":
        return _Layer1Asks(facts, cohort)
    basis: Literal["company_total", "member_value"] = getattr(
        analysis, "rank_basis", "company_total"
    )
    if basis == "member_value" and not any(
        c.kind in _VALUE_KINDS and c.names for c in cohort
    ):
        notes.append(
            "member_value rank needs a segment, product or geography name: "
            "company_total"
        )
        basis = "company_total"
    limit = min(max(int(getattr(analysis, "rank_limit", 0)), 0), MAX_ROWS)
    return _Layer1Asks(facts, cohort, order, basis, limit)


def _layer1_cohort(
    asked: Iterable[CohortFilterModel], notes: list[str]
) -> tuple[CohortFilter, ...]:
    """Known cohort conditions with names or a like_company, the first
    `MAX_FILTERS`."""

    cohort: list[CohortFilter] = []
    for item in asked:
        if item.kind not in _COHORT_KINDS:
            continue
        names = _layer1_names(item.kind, item.names, notes)
        like = (item.like_company or "").strip() or None
        if not names and like is None:
            notes.append(f"cohort {item.kind} without names or like_company dropped")
            continue
        cohort.append(CohortFilter(item.kind, names, like))
    if len(cohort) > MAX_FILTERS:
        notes.append(f"cohort cut to {MAX_FILTERS} conditions")
    return tuple(cohort[:MAX_FILTERS])


def _layer1_names(
    kind: str, values: Iterable[str], notes: list[str]
) -> tuple[str, ...]:
    """Names of one ask: stripped, deduped case-insensitively, read as 8-K
    item codes, SIC prefixes or sectors for those kinds, at most
    `MAX_NAMES`."""

    stripped = [v.strip() for v in values if v.strip()]
    if kind == "events_8k":
        codes = [(v, item_code(v) or "") for v in stripped]
        kept = [c for _, c in codes if c in EVENT_ITEMS]
        bad = [v for v, c in codes if c not in EVENT_ITEMS]
        what = "unknown 8-K items"
    elif kind == "industry":
        kept = list(sic_codes(stripped))
        bad = [v for v in stripped if v not in kept]
        what = "unreadable SIC codes"
    elif kind == "sector":
        sectors = [(v, sector_name(v) or "") for v in stripped]
        kept = [s for _, s in sectors if s]
        bad = [v for v, s in sectors if not s]
        what = "unknown sectors"
    else:
        kept, bad, what = stripped, [], ""
    if bad:
        notes.append(f"{what} dropped: {bad}")
    first: dict[str, str] = {}
    for value in kept:
        first.setdefault(value.casefold(), value)
    unique = list(first.values())
    if len(unique) > MAX_NAMES:
        notes.append(f"{kind} names cut to {MAX_NAMES}: {unique[MAX_NAMES:]}")
    return tuple(unique[:MAX_NAMES])


def _plan_years(
    years: set[int],
    relative: Relative,
    words: _Wording,
    notes: list[str],
    *,
    latest: bool,
) -> set[int]:
    """The model's years checked against the question's words: relative
    years replace them (the model's are guesses), years the question asks
    fill in when the model gives none and wants no latest filing
    ("year-end 2025"), and a change over a range keeps its ends."""

    if relative.offsets or relative.years:
        notes.append(
            f"relative years from the question: {relative.years or relative.offsets}"
        )
        years = set(words.years) if relative.years else set()
    if not years and not latest and (asked := _asked_years(relative.text, words)):
        notes.append(f"years from the question: {sorted(asked)}")
        years = asked
    return _endpoints(relative.text, years, words, notes)


# Right before a year that only bounds a span or dates a due date ("since
# 2019", "notes due 2030").
_SPAN_BEFORE = re.compile(
    r"\b(since|after|before|until|till|due|matur\w*|expir\w*|kể\s+từ|sau|trước|"
    r"đáo\s+hạn)(\s+(in|fiscal|năm))?\s+$",
    re.IGNORECASE,
)
# "The 2019 merger", "the 2023 banking crisis": a year naming an event.
_EVENT_YEAR = re.compile(
    r"\bthe\s+((?:19|20)\d{2})\s+(?!fiscal|annual|10-|8-|quarter|first|second|third|"
    r"fourth|full|year|results|report|filing|financial|balance|income|cash)[a-z]",
    re.IGNORECASE,
)


def _asked_years(text: str, words: _Wording) -> set[int]:
    """`words.years` except years written only after a span word or naming
    an event."""

    named = {m.start(1) for m in _EVENT_YEAR.finditer(text)}
    kinds: dict[int, set[bool]] = {}
    for m in _YEAR.finditer(text):
        only = m.start(1) in named or bool(_SPAN_BEFORE.search(text[: m.start()]))
        kinds.setdefault(int(m.group(1)), set()).add(only)
    bounds = {year for year, seen in kinds.items() if seen == {True}}
    return set(words.years) - bounds


def _completed(
    analysis: QueryAnalysis,
    periods: tuple[str, ...],
    years: set[int],
    words: _Wording,
    notes: list[str],
) -> tuple[tuple[str, ...], set[int], bool]:
    """A model's periods completed from the question's words: FY for a
    year-end date, the partial years' quarters, a date's calendar quarter
    unless the question names a quarter."""

    if words.year_ends and "FY" not in periods:
        # "fiscal year ended September 28, 2024": the year, not its last quarter.
        named = (*words.quarters, *words.partial)
        periods = (*(p for p in periods if p in named), "FY")
        years = years | set(words.year_ends)
        notes.append(f"FY from year-end dates in the question: {words.year_ends}")
    calendar = analysis.period_basis == "calendar"
    if words.partial and (periods or not analysis.wants_latest):
        merged = _with_partial(periods, words)
        if merged != periods:
            notes.append(f"partial-year periods from the question: {words.partial}")
        if words.partial_dated:
            # Ended on a stated date: that date's calendar quarter.
            return merged, years | set(words.date_years), True
        return merged, years, calendar
    if words.dated and periods and words.quarters:
        # The question names its quarter ("Q4 fiscal 2025, the quarter ended
        # June 30, 2025"): the model's reading stands, with the fiscal years
        # the question writes (the model shifts them next to dates).
        return periods, years | (set(words.years) if words.fiscal else set()), calendar
    if words.dated:
        # Otherwise a date's quarter is a calendar one (search matches its
        # period end) and overrules the model (a fiscal Q4 for "the quarter
        # ended September 30, 2025" of a June filer); FY stays when the
        # question names a whole year.
        whole = ("FY",) if words.full_year and "FY" in periods else ()
        dated = tuple(dict.fromkeys([*words.dated, *whole]))
        if dated != periods:
            notes.append(f"periods from dates in the question: {words.dated}")
        return dated, years | set(words.date_years), True
    return periods, years, calendar


def _model_months(question: str, values: Iterable[str], notes: list[str]) -> list[str]:
    """The model's filed months, only in a question about a filing or event."""

    months = [(value, _month(value)) for value in values]
    if bad := [value for value, month in months if month is None]:
        notes.append(f"unknown filed months dropped: {bad}")
    kept = [m for _, m in months if m]
    if kept and not _FILING_WORDS.search(question):
        # No filing or event asked: a month the model read is a period's.
        notes.append(f"filed months outside a filing question dropped: {kept}")
        return []
    return kept


def _form(value: str) -> str:
    """`10k`, `10 K`, `Form 10-K` -> `10-K`."""

    compact = re.sub(r"^FORM\s*", "", value.strip().upper())
    return re.sub(r"^(10|8)\W*([KQ])$", r"\1-\2", compact)


def _known(values: Iterable[str], allowed: set[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(v for v in values if v in allowed))


def _period(value: str) -> tuple[str | None, int | None]:
    """A model's period with a year folded in: `Q2 2024` -> (Q2, 2024),
    `FY 2025` -> (FY, 2025), `Q3 FY24` / `2Q24` / `FQ3` -> Q3/Q2/Q3, `H1
    2025` -> (Q2, 2025); (None, year) when no period is recognized."""

    text = value.strip().upper()
    if text in PERIODS:
        return text, None
    year = None
    if found := re.search(r"(?<!\d)((?:19|20)\d{2})(?!\d)", text):
        year = int(found.group(1))
    elif found := re.search(r"(?:FY|[1-4]Q)\s*'?(\d{2})(?!\d)", text):
        year = 2000 + int(found.group(1))
    if year is not None and not _MIN_YEAR <= year <= _MAX_YEAR:
        year = None
    for pattern, period in _VALUE_PERIODS:
        if found := pattern.search(text):
            return period or f"Q{next(g for g in found.groups() if g)}", year
    return None, year


def _month(value: str) -> str | None:
    """A model's filed month as `YYYY-MM` (`2022-4`, `04/2022`, `2022-04-14`,
    `April 2022`, `Apr-2022`, `tháng 4/2022`)."""

    text = value.strip()
    if found := re.fullmatch(
        r"((?:19|20)\d{2})\s*[-/.]\s*(\d{1,2})(?:[-/.]\d{1,2})?", text
    ):
        year, month = int(found.group(1)), int(found.group(2))
    elif found := re.fullmatch(r"(\d{1,2})\s*[-/.]\s*((?:19|20)\d{2})", text):
        year, month = int(found.group(2)), int(found.group(1))
    elif found := re.fullmatch(
        rf"{_MONTH}\s*[-/,]?\s*(?:of\s+)?{_Y}", text, re.IGNORECASE
    ):
        year, month = int(found.group(2)), _month_number(found.group(1))
    elif found := _VI_MONTH_YEAR.fullmatch(text):
        year, month = int(found.group(2)), int(found.group(1))
    else:
        return None
    if 1 <= month <= 12 and _MIN_YEAR <= year <= _MAX_YEAR:
        return f"{year:04d}-{month:02d}"
    return None


def _filed_scope(
    years: Iterable[int],
    periods: tuple[str, ...],
    filed: tuple[str, ...],
    forms: tuple[str, ...],
    words: _Wording,
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Years and periods once filing months are known: a filing month pins
    an asked 8-K by itself (the 2021 shareholder letter filed in April
    2022), and a year that only dates a filing is no period."""

    kept = {y for y in years if _MIN_YEAR <= y <= _MAX_YEAR}
    if filed and forms == ("8-K",):
        return (), ()
    kept -= {int(m[:4]) for m in filed} - set(words.years)
    return tuple(sorted(kept)), periods


def _with_partial(periods: tuple[str, ...], words: _Wording) -> tuple[str, ...]:
    """The asked periods plus the partial years' quarters, without what a
    model gives for a misread partial year: the quarters it spans, or FY
    when the question names no other year. Quarters the question names stay."""

    last = max(int(p[1]) for p in words.partial_named)
    misread = {f"Q{n}" for n in range(1, last + 1)} | {"FY"}
    misread -= set(words.quarters) | set(words.partial)
    misread -= {"FY"} if words.other_year else set()
    kept = (p for p in periods if p not in misread)
    return tuple(dict.fromkeys([*kept, *words.partial]))


# Rules: the same plan without the model (no translation, no company names;
# the retriever looks for tickers and names in the question itself).
_YEAR = re.compile(r"(?<!\d)(?:fy\s?)?((?:19|20)\d{2})(?!\d)", re.IGNORECASE)
_QUARTERS = (
    (re.compile(r"\bq([1-4])\b|\bquý\s*(?:thứ\s*)?([1-4])\b", re.IGNORECASE), None),
    (re.compile(r"\b(first|1st)[\s-]+quarter\b|\bquý\s+(thứ\s+)?(một|nhất|i)\b",
                re.IGNORECASE), "Q1"),
    (re.compile(r"\b(second|2nd)[\s-]+quarter\b|\bquý\s+(thứ\s+)?(hai|ii)\b",
                re.IGNORECASE), "Q2"),
    (re.compile(r"\b(third|3rd)[\s-]+quarter\b|\bquý\s+(thứ\s+)?(ba|iii)\b",
                re.IGNORECASE), "Q3"),
    (re.compile(r"\b(fourth|4th)[\s-]+quarter\b|\bquý\s+(thứ\s+)?(bốn|tư|iv)\b",
                re.IGNORECASE), "Q4"),
)  # fmt: skip
# Periods in a model's value, first match wins (None: the quarter number is
# the first group that matched).
_VALUE_PERIODS: tuple[tuple[re.Pattern[str], str | None], ...] = (
    (re.compile(r"(?<![A-Z])F?Q([1-4])(?!\d)|(?<!\d)([1-4])Q|\bQUARTER\s*([1-4])\b"),
     None),
    *_QUARTERS,
    (re.compile(r"(?<![A-Z0-9])(H1|1H|6M)(?![A-Z])|\bFIRST\s+HALF\b"), "Q2"),
    (re.compile(r"(?<![A-Z0-9])9M(?![A-Z])|\bNINE\s+MONTHS\b"), "Q3"),
    (re.compile(r"(?<![A-Z])FY|FULL[\s-]+YEAR|ANNUAL"), "FY"),
)  # fmt: skip

# Year-to-date periods: their figures are in the 10-Q of the quarter they
# end with. Only with a year next to them ("first half of 2025", "H1 FY25",
# "6 tháng đầu năm 2025", "six months ended June 30, 2025"), never relative
# ("last six months", "6 tháng qua"); "6 tháng 9" is a date.
_PARTIAL = (
    (re.compile(r"\b(first|1st)\s+half\b|\b(h1|1h)\b|\bhalf[\s-]+year\b|"
                r"\b(six|6)[\s-]+months?\b|(?<!ngày )\b(6|sáu)\s+tháng\b(?!\s*\d)|"
                r"\bnửa\s+đầu\b|\bbán\s+niên\b|(?<![$\d.,])\b6m(?=\s*(fy\s?)?'?\d{2})",
                re.IGNORECASE), "Q2"),
    (re.compile(r"\b(nine|9)[\s-]+months?\b|(?<!ngày )\b(9|chín)\s+tháng\b(?!\s*\d)|"
                r"(?<![$\d.,])\b9m(?=\s*(fy\s?)?'?\d{2})", re.IGNORECASE), "Q3"),
)  # fmt: skip
_ANCHOR_YEAR = r"(?:19|20)\d{2}(?!\d)|\bfy\s?'?\d{2}(?!\d)"
_ANCHOR_AFTER = re.compile(rf"^[^.;?!]{{0,45}}?(?:{_ANCHOR_YEAR})", re.IGNORECASE)
_ANCHOR_BEFORE = re.compile(rf"(?:{_ANCHOR_YEAR})\s*$", re.IGNORECASE)
_RELATIVE_BEFORE = re.compile(
    r"\b(last|past|next|previous|prior|trailing|coming|recent|within)\s+$",
    re.IGNORECASE,
)
_RELATIVE_AFTER = re.compile(
    r"^\s*(ago|later|after|before|from now|qua|tới|gần đây|vừa qua|tiếp theo|sau|"
    r"trước)\b",
    re.IGNORECASE,
)
# Bare comparative years after a partial year ("six months ended June 30,
# 2024 and 2023"): the same partial year; "so với năm 2023" is a whole year.
_COMPARATIVE_TAIL = re.compile(
    r"(?:\s*,?\s*(?:and|or|vs\.?|versus|compared\s+(?:to|with)|so\s+với|và)\s+"
    r"(?:19|20)\d{2}(?!\d))+",
    re.IGNORECASE,
)
# "2Q24": a quarter and its year.
_SHORT_QUARTER = re.compile(r"\b([1-4])q'?(\d{2})\b", re.IGNORECASE)
# A quarter with its year ("Q1 2025", "quý 1/2025", "first quarter of 2025").
_QUARTER_YEAR_TAIL = re.compile(
    r"\s*(?:[/,-]|of|in|năm(?:\s+tài\s+chính)?)?\s*(?:fiscal\s+(?:year\s+)?|fy\s?'?)?"
    r"(?:(?:19|20)\d{2}|\d{2})(?!\d)",
    re.IGNORECASE,
)
# "annual" except an annual meeting (8-K item 5.07), which is no period.
_ANNUAL = (
    r"\bannual\b(?![\s-]+(general\s+)?(shareholders?'?\s+|stockholders?'?\s+)?meeting)"
)
_FULL_YEAR = re.compile(
    rf"\bfy\s?\d{{2,4}}\b|\bfiscal (year )?\d{{4}}\b|{_ANNUAL}|"
    r"\bcả năm\b|\bhàng năm\b|\bnăm tài chính\b|\btài khóa\b|\bbáo cáo thường niên\b",
    re.IGNORECASE,
)
# A whole year named outright, so FY is no misreading of a partial year.
_WHOLE_YEAR = re.compile(
    rf"\bfull[\s-]+year\b|\bwhole\s+year\b|{_ANNUAL}|\b10-?k\b|\bcả năm\b|"
    r"\btoàn năm\b|\bbáo cáo thường niên\b",
    re.IGNORECASE,
)
_FISCAL = re.compile(r"\bfy|\bfiscal\b|năm tài chính|tài khóa", re.IGNORECASE)
# Not "current"/"now": current assets, current liabilities.
_LATEST = re.compile(
    r"\b(latest|most recent|newest)\b|gần nhất|gần đây nhất|mới nhất|hiện nay",
    re.IGNORECASE,
)
_SHORT_FY = re.compile(r"\bfy\s?'?(\d{2})\b", re.IGNORECASE)
_TOPIC_WORDS = (
    (re.compile(r"risk factor|rủi ro", re.IGNORECASE), "risk_factors"),
    (re.compile(r"cyber|an ninh mạng", re.IGNORECASE), "cybersecurity"),
    (re.compile(r"lawsuit|litigation|legal proceeding|kiện tụng|tố tụng", re.IGNORECASE),
     "legal_proceedings"),
    (re.compile(r"press release|earnings release|thông cáo", re.IGNORECASE), "ex99"),
    (re.compile(r"repurchase|buyback|dividend|mua lại cổ phiếu|cổ tức", re.IGNORECASE),
     "market_equity"),
    (re.compile(r"\bmd&a\b|management'?s discussion", re.IGNORECASE), "mdna"),
)  # fmt: skip

# Dates and months. A dated balance ("as of September 30, 2022") reads the
# calendar quarter whose end is nearest (search matches calendar quarters by
# period end); a year-end date ("fiscal year ended September 28, 2024") the
# whole year; a month range its span ("January-December 2024" = the year). A
# date or month is a filing month next to "filed"/"announced"/"8-K", and a
# bare month + year in a question about an 8-K or event; elsewhere a bare
# month + year reads the calendar quarter holding it ("repurchases in
# February 2022" -> Q1 2022) when no other year or date is asked, unless it
# opens a span or is a due date ("since March 2020", "notes due March 2030").
# Off-calendar filers (quarters ending Jan/Apr/Jul/Oct) can miss a quarter's
# first month. A date without a year is neither.
_MONTH = (
    r"(january|february|march|april|may|june|july|august|september|october|"
    r"november|december|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)(?![a-z])\.?"
)
_Y = r"((?:19|20)\d{2})(?!\d)"
_DAY = r"(?<![\d.,/$])(\d{1,2})"
_DAY_DATES = (
    # (pattern, group of year, month, day); month groups are names or numbers.
    (re.compile(rf"\b{_MONTH}\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?!\s*(?:%|[.,]\d))"
                rf"(?:,?\s*{_Y})?", re.IGNORECASE), 3, 1, 2),
    (re.compile(rf"{_DAY}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}(?:,?\s*{_Y})?",
                re.IGNORECASE), 3, 2, 1),
    (re.compile(rf"ngày\s+(\d{{1,2}})(?:\s+tháng\s+|/)(\d{{1,2}})"
                rf"(?:(?:\s+năm\s+|/){_Y})?(?![\d/])", re.IGNORECASE), 3, 2, 1),
    (re.compile(rf"{_DAY}\s+tháng\s+(\d{{1,2}})\s+năm\s+{_Y}", re.IGNORECASE), 3, 2, 1),
    (re.compile(rf"(?<!\d){_Y}-(\d{{1,2}})-(\d{{1,2}})(?!\d)"), 1, 2, 3),
)  # fmt: skip
# d/m/yyyy in Vietnamese, m/d/yyyy in English (whichever fits when one > 12).
_NUMERIC_DATE = re.compile(rf"(?<![\d/.])(\d{{1,2}})[/.](\d{{1,2}})[/.]{_Y}")
_MONTH_YEAR = re.compile(rf"\b{_MONTH},?\s+(?:of\s+)?{_Y}", re.IGNORECASE)
_VI_MONTH_YEAR = re.compile(
    rf"tháng\s+(\d{{1,2}})\s*(?:/|-|\s+năm\s+){_Y}", re.IGNORECASE
)
# "June quarter of 2024": a quarter named by its last month.
_MONTH_QUARTER = re.compile(
    rf"\b{_MONTH}\s+quarter\s+(?:of\s+|in\s+)?{_Y}", re.IGNORECASE
)
# A month next to "quarter"/"quý" ends that quarter ("the September 2022
# quarter", "quý tháng 9/2022").
_QUARTER_BEFORE = re.compile(r"\b(quarter|quý)\s+$", re.IGNORECASE)
_QUARTER_AFTER = re.compile(r"^\s*quarter\b", re.IGNORECASE)
_YEAR_END_BEFORE = re.compile(
    r"\byear\s+(ended|ending)\s+(on\s+)?$|"
    # Not "6 tháng đầu năm tài chính 2023, kết thúc ...": a partial year.
    r"(?<!đầu )\bnăm(\s+tài\s+chính)?(\s+\d{4})?,?\s+kết\s+thúc(\s+vào)?"
    r"(\s+ngày)?\s+$",
    re.IGNORECASE,
)
_PERIOD_END_BEFORE = re.compile(
    r"\b(ended|ending|end of|as of|as at|at|through|until|to|kết thúc|cuối|đến|"
    r"tại)(\s+(vào|ngày))?\s+$",
    re.IGNORECASE,
)
# The first month of a range ("October-December 2024", "tháng 7 - tháng 9/2025").
_RANGE_START = re.compile(
    rf"\b{_MONTH}\s*(?:-|–|to|through|until)\s*$|"
    r"\btháng\s+(\d{1,2})\s*(?:-|–|đến)\s*$",
    re.IGNORECASE,
)
# Right before a date or month: it dates a filing or an announcement.
_FILED_BEFORE = re.compile(
    r"(\b(filed|filing|submitted|dated|issued|released|announced|nộp|công bố|"
    r"thông báo|ban hành)\b|\b8-?ks?\b)[^.;?!\d]{0,25}$",
    re.IGNORECASE,
)
# A month qualifying a filing or release noun dates it ("an April 2022
# 8-K", "July 2026 earnings press releases", "press release of July 2026",
# "thông cáo báo chí tháng 7/2026"); not "release say about revenue in".
_FILED_AFTER = re.compile(
    r"^\s*(form\s+)?8-?ks?\b|^\s*((quarterly|annual|earnings|results|financial)\s+)*"
    r"(press\s+releases?|releases?|filings?|current\s+reports?)\b",
    re.IGNORECASE,
)
_RELEASE_BEFORE = re.compile(
    r"\b(press\s+)?releases?\s+((issued|published)\s+)?(of|from|in|on)?\s*$|"
    r"\bthông\s+cáo(\s+báo\s+chí)?(\s+(phát\s+hành|công\s+bố))?(\s+(vào|trong))?\s*$",
    re.IGNORECASE,
)
# A question about an 8-K or an event: a bare month + year dates its filing
# ("March 2023 bylaw amendment", "January 2026 deal", "the credit facility
# it ended in April 2025", "the vote at its May 2026 meeting"). Not "press release":
# a release reports periods ("revenue in September 2024").
_EVENT_TOPIC = re.compile(
    r"\b8-?ks?\b|current report|báo cáo hiện hành|\bbylaws?\b|điều lệ|\bamend|"
    r"sửa đổi|\bappoint|bổ nhiệm|\bresign|từ nhiệm|từ chức|\bdeals?\b|\bacqui|"
    r"\bmergers?\b|\bdivest|thương vụ|sáp nhập|thâu tóm|"
    r"\bcredit\s+(facility|agreement)|\brevolv|\bterminat|\bindenture|"
    r"hạn mức tín dụng|khoản vay|chấm dứt|\bvot(e|ed|es|ing)\b|\belect(ed|ion)s?\b|"
    r"\b(shareholders?|stockholders?|annual)\s+meetings?\b|bỏ phiếu|biểu quyết|"
    r"đại hội",
    re.IGNORECASE,
)
# Any filing or event wording: only then can a model's month be a filing's.
_FILING_WORDS = re.compile(
    rf"{_EVENT_TOPIC.pattern}|\b(filed|filing|submitted|dated|issued|released|"
    r"announced?|announcement)\b|\bnộp\b|công bố|thông báo|ban hành",
    re.IGNORECASE,
)
# Right before a month that opens a span: no single period.
_OPEN_BEFORE = re.compile(
    r"\b(since|after|before|from|starting|beginning|until|till|by|due|"
    r"matur\w*|expir\w*|kể\s+từ|từ|sau|trước|đến|đáo\s+hạn|hết\s+hạn)"
    r"(\s+(in|on|of))?\s+$",
    re.IGNORECASE,
)
# Words right before a date or month that decide what it is, in order.
_BEFORE_KINDS: tuple[
    tuple[Literal["year_end", "range", "period"], re.Pattern[str]], ...
] = (
    ("year_end", _YEAR_END_BEFORE),
    ("range", _RANGE_START),
    ("period", _PERIOD_END_BEFORE),
    ("period", _QUARTER_BEFORE),
)
_MONTH_ABBREVIATIONS = (
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"
)  # fmt: skip


def _month_number(value: str) -> int:
    if value.isdigit():
        return int(value)
    return _MONTH_ABBREVIATIONS.index(value[:3].lower()) + 1


@dataclass(frozen=True)
class _Mention:
    """A date or month in the question."""

    start: int
    end: int
    year: int | None
    month: int
    day: int | None


@dataclass(frozen=True)
class _Wording:
    """What a question's own words say about periods."""

    # Years outside filing dates (incl. `FY25`; a date gives its quarter's).
    years: tuple[int, ...]
    quarters: tuple[str, ...]
    # The quarter whose 10-Q holds an asked year-to-date period: the one it
    # names (first half -> Q2), or the calendar quarter nearest the date it
    # ends on ("six months ended March 30, 2024" -> Q1).
    partial: tuple[str, ...]
    # The named quarters (what a model may give for them instead).
    partial_named: tuple[str, ...]
    # Every partial year ends on a stated date: calendar quarters.
    partial_dated: bool
    # Calendar periods of asked dates, and their years.
    dated: tuple[str, ...]
    date_years: tuple[int, ...]
    # Years of "year ended <date>".
    year_ends: tuple[int, ...]
    filed_months: tuple[str, ...]
    full_year: bool
    # A whole year asked besides any partial year ("H1 FY2025 vs FY2024").
    other_year: bool
    fiscal: bool


def _mentions(question: str) -> list[_Mention]:
    """Dates first, then months without a day outside them; in text order."""

    vietnamese = bool(VIETNAMESE.search(question))
    found: list[_Mention] = []
    taken = [False] * len(question)

    def add(
        match: re.Match[str], year: str | None, month: int, day: int | None
    ) -> None:
        start, end = match.span()
        if any(taken[start:end]) or not 1 <= month <= 12:
            return
        if day is not None and not 1 <= day <= 31:
            return
        taken[start:end] = [True] * (end - start)
        found.append(_Mention(start, end, int(year) if year else None, month, day))

    for pattern, year_group, month_group, day_group in _DAY_DATES:
        for match in pattern.finditer(question):
            day = int(match.group(day_group))
            add(match, match.group(year_group), _month_number(match.group(month_group)),
                day)  # fmt: skip
    for match in _NUMERIC_DATE.finditer(question):
        first, second = int(match.group(1)), int(match.group(2))
        day_first = vietnamese if first <= 12 and second <= 12 else first > 12
        month, day = (second, first) if day_first else (first, second)
        add(match, match.group(3), month, day)
    for match in _MONTH_QUARTER.finditer(question):
        add(match, match.group(2), _month_number(match.group(1)), None)
    for match in _MONTH_YEAR.finditer(question):
        add(match, match.group(2), _month_number(match.group(1)), None)
    for match in _VI_MONTH_YEAR.finditer(question):
        add(match, match.group(2), int(match.group(1)), None)
    return sorted(found, key=lambda m: m.start)


def _nearest_quarter(year: int, month: int, day: int | None) -> tuple[int, str]:
    """The calendar quarter whose end is nearest the date (a month: its last
    day): April 27 -> Q1, January 26, 2025 -> Q4 2024, October 31 -> Q3."""

    last = calendar_module.monthrange(year, month)[1]
    when = date(year, month, min(day or last, last))
    ends = [date(year - 1, 12, 31)] + [
        date(year, m, calendar_module.monthrange(year, m)[1]) for m in (3, 6, 9, 12)
    ]
    end = min(ends, key=lambda e: abs((when - e).days))
    return end.year, f"Q{end.month // 3}"


def _mention_kind(
    question: str, mention: _Mention
) -> Literal["filed", "year_end", "range", "period", "month", "none"]:
    """What a date or month is: a filing's, a year's end, a month range's
    end, a period's end, a bare month (its quarter), or neither (no year; a
    month opening a span)."""

    before, after = question[: mention.start], question[mention.end :]
    inside = question[mention.start : mention.end]
    if mention.year is None:
        return "none"
    for kind, pattern in _BEFORE_KINDS:
        if pattern.search(before):
            return kind
    filed = bool(
        _FILED_BEFORE.search(before)
        or _RELEASE_BEFORE.search(before)
        or _FILED_AFTER.search(after)
    )
    if (
        _QUARTER_AFTER.search(after)
        or "quarter" in inside.lower()
        or (mention.day is not None and not filed)
    ):
        return "period"
    if filed or _EVENT_TOPIC.search(question):
        return "filed"
    return "none" if _OPEN_BEFORE.search(before) else "month"


def _partial_spans(question: str) -> list[tuple[int, int, str]]:
    """Each anchored partial year: (start, end incl. its year, quarter)."""

    spans = []
    for pattern, period in _PARTIAL:
        for match in pattern.finditer(question):
            before, after = question[: match.start()], question[match.end() :]
            if _RELATIVE_BEFORE.search(before):
                continue
            if _RELATIVE_AFTER.search(after):
                continue
            if anchor := _ANCHOR_AFTER.search(after):
                spans.append((match.start(), match.end() + anchor.end(), period))
            elif anchor := _ANCHOR_BEFORE.search(before):
                spans.append((anchor.start(), match.end(), period))
    return spans


def _blank(text: str, start: int, end: int) -> str:
    return text[:start] + " " * (end - start) + text[end:]


@dataclass
class _Dates:
    """The question's dates and months, by what they are."""

    filed: list[str] = field(default_factory=list)
    dated: list[str] = field(default_factory=list)
    date_years: list[int] = field(default_factory=list)
    year_ends: list[int] = field(default_factory=list)
    # Period ends: (start, end, calendar quarter).
    period_ends: list[tuple[int, int, str]] = field(default_factory=list)
    spans: list[tuple[int, int]] = field(default_factory=list)


def _read_dates(question: str) -> _Dates:
    dates = _Dates()
    # Bare months: (start, end, year, calendar quarter holding it).
    months: list[tuple[int, int, int, str]] = []
    for mention in _mentions(question):
        kind = _mention_kind(question, mention)
        if kind == "none" or mention.year is None:
            continue
        if kind == "month":
            quarter = f"Q{(mention.month + 2) // 3}"
            months.append((mention.start, mention.end, mention.year, quarter))
            continue
        dates.spans.append((mention.start, mention.end))
        if kind == "filed":
            dates.filed.append(f"{mention.year:04d}-{mention.month:02d}")
            continue
        if kind == "year_end":
            dates.year_ends.append(mention.year)
            continue
        range_start = _RANGE_START.search(question[: mention.start])
        if kind == "range" and range_start is not None:
            first = _month_number(range_start.group(1) or range_start.group(2))
            if first == 1 and mention.month == 12:
                dates.dated.append("FY")
                dates.date_years.append(mention.year)
                continue
        year, quarter = _nearest_quarter(mention.year, mention.month, mention.day)
        dates.dated.append(quarter)
        dates.date_years.append(year)
        dates.period_ends.append((mention.start, mention.end, quarter))
    _add_months(question, months, dates)
    return dates


def _add_months(
    question: str, months: list[tuple[int, int, int, str]], dates: _Dates
) -> None:
    """Bare months read the calendar quarter holding them (the 10-Q that
    reports them, for calendar-quarter filers), only when no other date or
    year is asked: else the month is context ("closed in March 2022, revenue
    in 2023") and only its year counts, as before."""

    if not months or dates.dated or dates.year_ends:
        return
    text = question
    for start, end in dates.spans:
        text = _blank(text, start, end)
    for start, end, _, _ in months:
        text = _blank(text, start, end)
    if _YEAR.search(text) or _SHORT_FY.search(text):
        return
    for start, end, year, quarter in months:
        dates.spans.append((start, end))
        dates.dated.append(quarter)
        dates.date_years.append(year)


def _partials(question: str, dates: _Dates) -> list[tuple[int, int, str, str | None]]:
    """Each anchored partial year: (start, end incl. its year, a date it
    ends on and comparative years, named quarter, its date's calendar
    quarter or None)."""

    found = []
    for start, anchor_end, named in _partial_spans(question):
        end, quarter = anchor_end, None
        for m_start, m_end, m_quarter in dates.period_ends:
            gap = question[anchor_end:m_start]
            if start <= m_start and len(gap) <= 25 and not re.search(r"[.;?!]", gap):
                end, quarter = max(anchor_end, m_end), m_quarter
                break
        if tail := _COMPARATIVE_TAIL.match(question, end):
            end = tail.end()  # "... June 30, 2024 and 2023": no other year
        found.append((start, end, named, quarter))
    return sorted(found)


def _read_periods(question: str) -> _Wording:
    dates = _read_dates(question)
    blanked = question  # without filing dates; dates add their own years
    for start, end in dates.spans:
        blanked = _blank(blanked, start, end)
    rest = blanked  # without any date, partial year or quarter + its year
    found = {int(y) for y in _YEAR.findall(blanked)}
    found |= {2000 + int(y) for y in _SHORT_FY.findall(blanked)}
    found |= {*dates.date_years, *dates.year_ends}
    partial = _partials(question, dates)
    for start, end, _, _ in partial:
        rest = _blank(rest, start, end)
    quarters = []
    for match in _SHORT_QUARTER.finditer(question):
        quarters.append(f"Q{match.group(1)}")
        found.add(2000 + int(match.group(2)))
        rest = _blank(rest, match.start(), match.end())
    for pattern, period in _QUARTERS:
        for match in pattern.finditer(question):
            quarters.append(period or f"Q{next(g for g in match.groups() if g)}")
            tail = _QUARTER_YEAR_TAIL.match(question, match.end())
            rest = _blank(rest, match.start(), tail.end() if tail else match.end())
    other_year = bool(_YEAR.search(rest) or _SHORT_FY.search(rest))
    return _Wording(
        years=tuple(sorted(y for y in found if _MIN_YEAR <= y <= _MAX_YEAR)),
        quarters=tuple(dict.fromkeys(quarters)),
        partial=tuple(dict.fromkeys(q or n for _, _, n, q in partial)),
        partial_named=tuple(dict.fromkeys(n for _, _, n, _ in partial)),
        partial_dated=bool(partial) and all(q for *_, q in partial),
        dated=tuple(dict.fromkeys(dates.dated)),
        date_years=tuple(dict.fromkeys(dates.date_years)),
        year_ends=tuple(dict.fromkeys(dates.year_ends)),
        filed_months=tuple(dict.fromkeys(dates.filed)),
        full_year=bool(_FULL_YEAR.search(question)),
        other_year=other_year or bool(_WHOLE_YEAR.search(question)),
        fiscal=bool(_FISCAL.search(question)),
    )


def rule_plan(
    question: str,
    corpora: Mapping[str, CorpusProfile],
    notes: tuple[str, ...] = (),
    today: date | None = None,
    *,
    layer1: bool = False,
) -> QueryPlan:
    """Language, years, periods, filing months, forms, topics and recency
    from patterns; relative years against `today`. With `layer1`, also
    single-company layer-1 fact kinds from keywords (no cohort or ranking)."""

    relative = read_relative(question, today)
    words = _read_periods(relative.text)
    periods = [*words.quarters, *words.partial]
    if words.year_ends or (words.partial and words.other_year):
        periods.append("FY")
    from_dates = not periods and bool(words.dated)
    if from_dates:
        periods = list(words.dated)
    elif not periods and words.full_year:
        periods = ["FY"]
    asked = _named_forms(question)
    years, kept = _filed_scope(
        words.years, tuple(dict.fromkeys(periods)), words.filed_months, asked, words
    )
    filed = _with_months(words.filed_months, relative)
    forms = {f for p in corpora.values() for f in p.forms}
    topics = tuple(dict.fromkeys(t for rx, t in _TOPIC_WORDS if rx.search(question)))
    language = _question_language(question)
    # Dates' periods are calendar ones; otherwise a plain year or part of
    # it is, a named quarter, fiscal year or year end is not.
    named_year = bool(words.year_ends) or (words.full_year and "FY" in kept)
    return QueryPlan(
        question=question,
        language=language,
        corpora=tuple(corpora),
        texts={},
        fiscal_years=years,
        fiscal_periods=kept,
        calendar=bool(years)
        and not relative.offsets
        and (
            from_dates
            or (words.partial_dated and not words.quarters)
            or (bool(relative.years) and not words.fiscal)
            or not (words.fiscal or words.quarters or named_year)
        ),
        forms=_known(asked, forms),
        topics=topics,
        wants_latest=not (years or kept or filed or relative.offsets)
        and bool(_LATEST.search(question)),
        filed_months=filed,
        fiscal_offsets=relative.offsets,
        company_facts=_rule_facts(question, asked) if layer1 else (),
        source="rules",
        notes=(*notes, "rules: no layer-1 cohort or ranking") if layer1 else notes,
    )


# Layer-1 fact kinds named by keywords (rules fallback).
_FACT_WORDS = (
    ("auditors", re.compile(r"\baudit(s|ed|or|ors|ing firm| firm)\b|kiểm toán",
                            re.IGNORECASE)),
    ("exchanges", re.compile(r"(?<!foreign )\bexchanges?\b(?! rate| commission)|"
                             r"\blisted on\b|niêm yết", re.IGNORECASE)),
    ("segments", re.compile(r"\bsegments?\b|phân khúc|mảng kinh doanh",
                            re.IGNORECASE)),
    ("products", re.compile(r"\bproduct lines?\b|\bproducts?\b|sản phẩm",
                            re.IGNORECASE)),
    ("geographies", re.compile(r"\bgeograph\w*|\bcountr(y|ies)\b|\bregions?\b|"
                               r"khu vực|quốc gia", re.IGNORECASE)),
)  # fmt: skip
_ITEM_WORDS = re.compile(r"\bitem\s+(\d\.\d{2})\b", re.IGNORECASE)


def _rule_facts(question: str, forms: tuple[str, ...]) -> tuple[FactAsk, ...]:
    """Fact kinds the question's keywords name, all values; 8-K item codes
    only in a question about an 8-K."""

    facts = [FactAsk(kind) for kind, words in _FACT_WORDS if words.search(question)]
    if "8-K" in forms or _EVENT_TOPIC.search(question):
        codes = (item_code(m.group(1)) or "" for m in _ITEM_WORDS.finditer(question))
        if items := tuple(dict.fromkeys(c for c in codes if c in EVENT_ITEMS)):
            facts.append(FactAsk("events_8k", items))
    return tuple(facts)


# Relative time, read against today, only in a question naming no year of
# its own. "This year" / "năm nay" is today's year and "last year", "a year
# earlier", "năm ngoái" the one before: written into the question, so the
# rules above read "the end of June this year" as a date, and a month
# without a year takes the one year so written ("its August 8-K this
# year"). "This fiscal year" and "last fiscal year" depend on each
# company's calendar (Constellation's fiscal 2027 runs March 2026-February
# 2027): offsets the retriever resolves. "Two months ago" / "hai tháng
# trước" searches filings of that month and its neighbours, in any question.
_THIS_YEAR = re.compile(
    r"\b(this|current)\s+year\b|\bnăm\s+nay\b|\bnăm\s+hiện\s+tại\b", re.IGNORECASE
)
# "Last year" asks a year; the others are comparison bases, a year before
# the asked one ("this year's Q2 vs the year-ago quarter").
_LAST_YEAR = re.compile(r"\b(last|previous)\s+year\b|\bnăm\s+ngoái\b", re.IGNORECASE)
_YEAR_BEFORE = re.compile(
    r"\bprior\s+year\b|\ba\s+year\s+(earlier|ago|before)\b|\bthe\s+year\s+before\b|"
    r"\byear[\s-]+ago\b|\bnăm\s+trước(\s+đó)?\b(?!\s+khi)",
    re.IGNORECASE,
)
# Right before a relative year that is only the comparison base.
_COMPARED_BEFORE = re.compile(
    r"\b(compar\w*(\s+(with|to))?|versus|vs\.?|than|from|against|so\s+với|"
    r"cùng\s+kỳ|same\s+(quarter|period|month))\s+(the\s+)?(same\s+\w+\s+)?$",
    re.IGNORECASE,
)
_THIS_FISCAL = re.compile(
    r"\b(this|current)\s+fiscal\s+year\b|"
    r"\bnăm\s+tài\s+chính\s+(này|nay|hiện\s+tại)\b",
    re.IGNORECASE,
)
_LAST_FISCAL = re.compile(
    r"\b(last|previous|prior|latest|most\s+recent)\s+(completed\s+)?fiscal\s+year\b|"
    r"\bfiscal\s+year\s+that\s+(just\s+)?ended\b|"
    r"\bnăm\s+tài\s+chính\s+(vừa\s+rồi|vừa\s+qua|trước|vừa\s+kết\s+thúc|gần\s+nhất)\b",
    re.IGNORECASE,
)
_COUNT_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "một": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "sáu": 6,
}  # fmt: skip
_COUNT = r"(\d{1,2}|a|an|one|two|three|four|five|six|một|hai|ba|bốn|tư|năm|sáu)"
_MONTHS_AGO = re.compile(
    rf"\b{_COUNT}\s+months?\s+ago\b|\blast\s+month\b(?!\s+of)|"
    rf"\b{_COUNT}\s+tháng\s+trước\b(?!\s+đó)|"
    rf"\bcách\s+đây\s+(?:khoảng\s+)?{_COUNT}\s+tháng\b|"
    r"(?:^|(?<=[,.;:?!(]\s)|(?<=\btrong\s)|(?<=\bvào\s))tháng\s+trước\b(?!\s+đó)",
    re.IGNORECASE,
)
_EXPLICIT_YEAR = re.compile(
    rf"{_YEAR.pattern}|\bfy\s?'?\d{{2}}\b|\b[1-4]q'?\d{{2}}\b|'\d{{2}}\b|"
    r"(?<![\d/])\d{1,2}/\d{1,2}/\d{2}(?![\d/])",
    re.IGNORECASE,
)
# A capitalized month name without a day, year or "quarter" after it, or
# "tháng 8" without a year.
_YEARLESS_MONTH = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|"
    r"November|December)\b(?!\s*(?:\d{1,2}(?![\d-])|\d{4}|,\s*\d|of\s+\d|quarter))|"
    r"\b[tT]háng\s+\d{1,2}\b(?!\s*(?:[/-]|năm\b))"
)


@dataclass(frozen=True)
class Relative:
    """A question's relative time: its text with calendar years written in,
    the years so written, fiscal-year offsets and the months searched."""

    text: str
    years: tuple[int, ...] = ()
    offsets: tuple[int, ...] = ()
    months: tuple[str, ...] = ()


def read_relative(question: str, today: date | None) -> Relative:
    if today is None:
        return Relative(question)
    months = _months_ago(question, today)
    if _EXPLICIT_YEAR.search(question):
        return Relative(question, months=months)
    this_fiscal = bool(_THIS_FISCAL.search(question))
    if this_fiscal or _LAST_FISCAL.search(question):
        anchor = 0 if this_fiscal else -1
        rest = _LAST_FISCAL.sub(" ", _THIS_FISCAL.sub(" ", question))
        before = _LAST_YEAR.search(rest) or _YEAR_BEFORE.search(rest)
        offsets = {anchor, *((anchor - 1,) if before else ())}
        return Relative(question, offsets=tuple(sorted(offsets)), months=months)
    if _LATEST.search(question):
        # "latest 10-K vs the prior year": the newest filing, not a year.
        return Relative(question, months=months)
    # The asked year: "this year", else a "last year" that is no comparison
    # base; the comparison words then mean the year before it.
    if _THIS_YEAR.search(question):
        asked = today.year
    elif any(not _compared(question, m) for m in _LAST_YEAR.finditer(question)):
        asked = today.year - 1
    else:
        return Relative(question, months=months)
    text = _THIS_YEAR.sub(lambda m: _year_text(m.group(), today.year), question)
    text = _LAST_YEAR.sub(lambda m: _year_text(m.group(), today.year - 1), text)
    text = _YEAR_BEFORE.sub(lambda m: _year_text(m.group(), asked - 1), text)
    found = {int(y) for y in _YEAR.findall(text)}
    if found == {asked}:
        text = _YEARLESS_MONTH.sub(lambda m: _month_text(m, asked), text)
    return Relative(text, years=tuple(sorted(found)), months=months)


def _compared(question: str, match: re.Match[str]) -> bool:
    return bool(_COMPARED_BEFORE.search(question[: match.start()]))


def _year_text(phrase: str, year: int) -> str:
    """The year in place of a relative phrase, in the phrase's language."""

    return f"năm {year}" if phrase.lower().startswith("năm") else str(year)


def _month_text(match: re.Match[str], year: int) -> str:
    """A yearless month with the year; not "May" the verb ("May Apple ...")."""

    month, text = match.group(), match.string
    if month == "May" and (
        re.search(r"(^|[.?!]\s*)$", text[: match.start()])
        or re.match(r"\s+[A-Z]", text[match.end() :])
    ):
        return month
    return (
        f"{month} năm {year}"
        if month.lower().startswith("tháng")
        else f"{month} {year}"
    )


def _months_ago(question: str, today: date) -> tuple[str, ...]:
    """Months of "N months ago" and the one on each side (filings come late)."""

    found: list[str] = []
    for match in _MONTHS_AGO.finditer(question):
        count = next((g for g in match.groups() if g), "1").lower()
        back = int(count) if count.isdigit() else _COUNT_WORDS.get(count, 1)
        for step in (back + 1, back, back - 1):
            index = today.year * 12 + today.month - 1 - step
            found.append(f"{index // 12:04d}-{index % 12 + 1:02d}")
    return tuple(dict.fromkeys(found))


def _with_months(filed: tuple[str, ...], relative: Relative) -> tuple[str, ...]:
    """Filing months plus months counted back from today."""

    return tuple(dict.fromkeys([*filed, *relative.months]))


# Forms a question names, by number or by name.
_NAMED_FORMS = (
    (re.compile(r"\b10-?ks?\b|\bannual\s+(reports?|filings?)\b|"
                r"báo\s+cáo(\s+tài\s+chính)?\s+(thường\s+niên|năm)\b", re.IGNORECASE),
     "10-K"),
    (re.compile(r"\b10-?qs?\b|\bquarterly\s+(reports?|filings?)\b|"
                r"báo\s+cáo(\s+tài\s+chính)?\s+qu[ýí]\b", re.IGNORECASE), "10-Q"),
    # An earnings release is an 8-K exhibit.
    (re.compile(r"\b8-?ks?\b|\bcurrent\s+reports?\b|\b(press|earnings)\s+releases?\b|"
                r"báo\s+cáo\s+(hiện\s+hành|bất\s+thường)\b|thông\s+cáo",
                re.IGNORECASE), "8-K"),
)  # fmt: skip


def _named_forms(question: str) -> tuple[str, ...]:
    """In order of mention."""

    found = sorted(
        (match.start(), form)
        for pattern, form in _NAMED_FORMS
        if (match := pattern.search(question))
    )
    return tuple(form for _, form in found)


# A change over a range ("CAGR from fiscal 2021 to fiscal 2025", "how much
# did debt grow between 2023 and 2025") needs its two ends, not every year
# between (1 of 8 slots per year, the ends crowded out); "each year from
# 2021 to 2025", "annually", "the trend" keep them all.
_CAGR = re.compile(
    r"\bcagr\b|\bcompound(ed)?\b|tăng\s+trưởng\s+kép|bình\s+quân\s+(mỗi|hằng|hàng)\s+năm",
    re.IGNORECASE,
)
_CHANGE = re.compile(
    r"\b(grow|grew|growth|increas|ris[ei]|rose|chang|declin|fall|fell|drop)\w*|"
    r"\btăng\b|\bgiảm\b|thay\s+đổi",
    re.IGNORECASE,
)
_EVERY_YEAR = re.compile(
    r"\b(each|every)\s+(of\s+|fiscal\s+)?(year\b)?|\bper\s+year\b|"
    r"\byear[\s-]+(by|over)[\s-]+year\b|\byoy\b|\bannual(ly)?\b|\btrend|"
    r"\btừng\s+năm\b|\bmỗi\s+năm\b|\bhằng\s+năm\b|\bhàng\s+năm\b|các\s+năm",
    re.IGNORECASE,
)
# One amount over the range: "how much did it grow from A to B".
_ONE_AMOUNT = re.compile(
    r"\bhow\s+much\b|\bby\s+(how\s+much|what)\b|\bwhat\s+(was\s+the\s+)?"
    r"(percent|percentage|change|growth|increase|decrease)\b|\bbao\s+nhiêu\b|"
    r"\bmấy\s+phần\s+trăm\b",
    re.IGNORECASE,
)


def _endpoints(
    question: str, years: set[int], words: _Wording, notes: list[str]
) -> set[int]:
    written = set(words.years)
    if len(years) <= 2 or len(written) != 2 or not years >= written:
        return years
    one_change = (
        _CHANGE.search(question)
        and _ONE_AMOUNT.search(question)
        and not _EVERY_YEAR.search(question)
    )
    if not (_CAGR.search(question) or one_change):
        return years
    notes.append(f"a change over a range: its end years {sorted(written)}")
    return written
