"""Question -> cited passages: the retrieval steps wired together.

1. Read the question once (`query.analyze_query`): language, search text per
   corpus language, corpora, companies, periods, forms, topics.
2. Companies -> `cik` from each corpus's directory. A company the corpus does
   not hold is reported; when every named company is missing, the corpus is
   not searched (other companies' passages would answer the wrong question).
3. Hybrid search per corpus (and per company for comparisons), filters
   relaxed step by step when too few chunks match: period, then form; the
   company filter is never dropped.
4. Same-text candidates collapse (`dedup`).
5. Rerank with the cross-encoder; without one, or when it fails (the
   reranker is then skipped for the rest of the session), RRF order stays.
6. Without a year in the question, a small bonus for newer filings
   (larger when the user asks for the latest).
7. Top k, at least an equal share per compared company, grown into passages
   within a token budget (`expand`).
8. When the question asks for metrics of named companies and a metric table
   is given, their exact XBRL values go before the text passages (`metrics`).
8b. When the question asks for layer-1 facts (auditors, segments, 8-K
   items…) of named companies, or for a cohort or ranking, and a layer-1
   graph is given, those passages go after the metric passages
   (`graph_facts`).
9. When the question asks for relations (customers, suppliers, officers…)
   and a graph store is given, one passage per relation kind and company
   from the graph goes after the layer-1 passages (`relations`).
Without text search (`Retriever.text_search = False`), steps 3-7 are skipped: companies
and the plan are still resolved and steps 8-9 still run.
Online, Qdrant, the model servers, the metric table and layer-1 graph (read
from Gold once) and the graph store are read.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from typing import Any

from qdrant_client import QdrantClient, models

from src.data_pipeline.transforms.native_rag.context import embedded_text
from src.llm import ChatModel, EmbeddingModel, LLMError, LLMResponseError, Reranker
from src.rag_engine.indexing.qdrant_store import CollectionSettings, search_params
from src.rag_engine.indexing.sparse import query_vector
from src.rag_engine.retrieval.companies import Company, CompanyIndex
from src.rag_engine.retrieval.corpora import CORPORA, CorpusProfile
from src.rag_engine.retrieval.dedup import dedupe
from src.rag_engine.retrieval.expand import ExpandSettings, Passage, expand
from src.rag_engine.retrieval.graph_facts import Layer1Graph, Layer1Request
from src.rag_engine.retrieval.metrics import MetricRequest, MetricTable
from src.rag_engine.retrieval.query import QueryPlan, analyze_query
from src.rag_engine.retrieval.relations import (
    GraphStore,
    GraphVocabulary,
    RelationRequest,
    risk_codes,
)
from src.rag_engine.retrieval.relations import passages as relation_passages
from src.rag_engine.retrieval.search import (
    Hit,
    HybridQuery,
    SearchFilter,
    Window,
    first_payload,
    hybrid_search,
    period_windows,
    qdrant_filter,
    yearless_windows,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

# "Latest" covers the last annual report and the quarters after it.
LATEST_DAYS = timedelta(days=400)
_QUARTER_INDEX = {"Q1": 1, "Q2": 2, "Q3": 3, "FY": 4}


@dataclass(frozen=True)
class RetrieverSettings:
    prefetch: int = 100
    candidates: int = 50
    top_k: int = 8
    context_tokens: int = 6000
    # Fewer fused chunks than this under a filter relaxes it.
    min_results: int = 8
    neighbor_window: int = 1
    small_section_chunks: int = 4
    # Recency bonus on scores scaled to [0, 1] when no period is asked.
    recency_weight: float = 0.05
    latest_weight: float = 0.25
    # Comparisons: at least this many selected chunks per company, and the
    # context budget grows with top_k up to this factor.
    per_company: int = 2
    max_budget_factor: float = 2.0
    # A failed reranker is skipped for this long, then tried again.
    rerank_cooldown_s: float = 120.0


@dataclass(frozen=True)
class Target:
    """A corpus as this retriever reads it."""

    profile: CorpusProfile
    collection: str
    companies: CompanyIndex
    params: models.SearchParams


@dataclass(frozen=True)
class _Search:
    target: Target
    text: str
    # Filters tried in order until enough chunks match.
    ladder: list[SearchFilter]


@dataclass
class _Planned:
    searches: list[_Search] = field(default_factory=list)
    filters: dict[str, list[str]] = field(default_factory=dict)
    companies: list[dict[str, str]] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Candidate:
    corpus: str
    hit: Hit
    rerank_score: float | None = None
    final_score: float = 0.0


@dataclass(frozen=True)
class SearchUsed:
    """A search as run: the filter left after relaxation (for eval)."""

    corpus: str
    collection: str
    filter: SearchFilter


@dataclass
class RetrievalResult:
    question: str
    plan: QueryPlan
    passages: list[Passage]
    # Every candidate after ranking (chunk IDs, best first), for eval.
    ranking: list[dict[str, Any]]
    companies: list[dict[str, str]]
    unresolved_companies: list[str]
    filters: dict[str, list[str]]
    notes: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    searches: list[SearchUsed] = field(default_factory=list)
    # A configured reranker was not applied (failed or cooling down).
    rerank_skipped: bool = False

    @property
    def context_tokens(self) -> int:
        return sum(p.tokens for p in self.passages)


def _collection_of(client: QdrantClient, alias: str) -> str | None:
    aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
    if alias in aliases:
        return aliases[alias]
    return alias if client.collection_exists(alias) else None


def _params(client: QdrantClient, collection: str) -> models.SearchParams:
    config = client.get_collection(collection).config
    large = config.quantization_config is not None
    return search_params(CollectionSettings(dimensions=0, large=large))


@dataclass(frozen=True)
class Models:
    """Model servers retrieval calls, and the metric table, graph store and
    layer-1 graph it reads; only the embedder is required."""

    embedder: EmbeddingModel
    chat: ChatModel | None = None
    reranker: Reranker | None = None
    metrics: MetricTable | None = None
    graph: GraphStore | None = None
    layer1: Layer1Graph | None = None


class Retriever:
    def __init__(
        self,
        client: QdrantClient,
        servers: Models,
        corpora: Mapping[str, CorpusProfile] = CORPORA,
        settings: RetrieverSettings | None = None,
        today: date | None = None,
    ) -> None:
        self.client = client
        self.metrics = servers.metrics
        self.graph = servers.graph
        self.layer1 = servers.layer1
        # False (`--no-text`): no chunk search, rerank or expansion, only the
        # structured passages. Set after construction, not a settings field,
        # so stored settings (eval --resume) stay unchanged.
        self.text_search = True
        # Read once: the risk codes the query model may ask the graph for.
        self.vocabulary = (
            GraphVocabulary(risk_codes(self.graph)) if self.graph is not None else None
        )
        self.embedder = servers.embedder
        self.chat = servers.chat
        self.reranker = servers.reranker
        self._rerank_retry_at = 0.0
        self.settings = settings or RetrieverSettings()
        self.today = today
        self.notes: list[str] = []
        self.targets: dict[str, Target] = {}
        for name, profile in corpora.items():
            collection = _collection_of(client, profile.alias)
            if collection is None:
                self.notes.append(f"{name}: no collection or alias {profile.alias}")
                continue
            companies = CompanyIndex.from_qdrant(client, collection)
            if not len(companies):
                self.notes.append(f"{name}: empty company directory")
            self.targets[name] = Target(
                profile, collection, companies, _params(client, collection)
            )
        if not self.targets:
            raise ValueError(f"no corpus to search: {'; '.join(self.notes)}")
        # First ticker per CIK from the company directories (layer-1 names;
        # universe profiles win inside the graph).
        self._tickers: dict[str, str] = {}
        for target in self.targets.values():
            for company in target.companies.companies:
                if company.tickers:
                    self._tickers.setdefault(company.cik, company.tickers[0])

    def retrieve(self, question: str) -> RetrievalResult:
        timings: dict[str, float] = {}
        started = time.perf_counter()
        profiles = {name: t.profile for name, t in self.targets.items()}
        today = self.today or datetime.now(UTC).date()
        plan = analyze_query(
            question,
            profiles,
            self.chat,
            today,
            metrics=self.metrics is not None,
            graph=self.vocabulary,
            layer1=self.layer1 is not None,
        )
        timings["analyze_s"] = time.perf_counter() - started
        notes = [*plan.notes]
        plan = self._offset_years(plan, today, notes)
        mark = time.perf_counter()
        planned = self._plan_searches(plan, notes)
        timings["filters_s"] = time.perf_counter() - mark
        if self.text_search:
            candidates, selected, passages, used, rerank_skipped, pre_rank = (
                self._text_passages(plan, planned, notes, timings)
            )
        else:
            notes.append("text search off: structured passages only")
            candidates, selected, passages, used = [], [], [], []
            rerank_skipped, pre_rank = False, {}
        mark = time.perf_counter()
        metric_passages = self._metric_passages(plan, planned.companies, notes)
        timings["metrics_s"] = time.perf_counter() - mark
        mark = time.perf_counter()
        layer1_passages = self._layer1_passages(plan, planned.companies, notes)
        timings["layer1_s"] = time.perf_counter() - mark
        mark = time.perf_counter()
        graph_passages = self._graph_passages(plan, planned.companies, notes)
        timings["graph_s"] = time.perf_counter() - mark
        passages = metric_passages + layer1_passages + graph_passages + passages
        timings["total_s"] = time.perf_counter() - started
        result = RetrievalResult(
            question=question,
            plan=plan,
            passages=passages,
            ranking=_ranking(candidates, pre_rank, {c.hit.point_id for c in selected}),
            companies=planned.companies,
            unresolved_companies=planned.unresolved,
            filters=planned.filters,
            notes=[*self.notes, *notes],
            timings={k: round(v, 3) for k, v in timings.items()},
            searches=used,
            rerank_skipped=rerank_skipped,
        )
        logger.info(
            "retrieval_completed",
            source=plan.source,
            corpora=list(plan.corpora),
            candidates=len(candidates),
            passages=len(passages),
            context_tokens=result.context_tokens,
            **result.timings,
        )
        return result

    def _text_passages(
        self,
        plan: QueryPlan,
        planned: _Planned,
        notes: list[str],
        timings: dict[str, float],
    ) -> tuple[
        list[Candidate],
        list[Candidate],
        list[Passage],
        list[SearchUsed],
        bool,
        dict[str, int],
    ]:
        """Steps 3-7: candidates (ranked), the selected ones, their passages,
        the searches as run, whether the reranker was skipped, and each
        candidate's fused rank before rerank."""

        candidates, period_kept, used = self._candidates(
            plan, planned.searches, notes, timings
        )
        pre_rank = {c.hit.point_id: i for i, c in enumerate(candidates)}
        mark = time.perf_counter()
        candidates, rerank_skipped = self._rerank(plan, candidates, notes)
        timings["rerank_s"] = time.perf_counter() - mark
        rule = YearRule(
            calendar=plan.calendar,
            quarters=bool(plan.fiscal_periods) and "FY" not in plan.fiscal_periods,
            windows=tuple(
                w for search in planned.searches for w in search.ladder[0].windows
            ),
        )
        candidates = self._recency(plan, candidates, rule, period_kept=period_kept)
        ciks = [r["cik"] for r in planned.companies]
        top_k = (
            max(self.settings.top_k, self.settings.per_company * len(ciks))
            if len(ciks) >= 2
            else self.settings.top_k
        )
        selected = _select(candidates, top_k, ciks, plan.fiscal_years, rule)
        mark = time.perf_counter()
        budget = int(
            self.settings.context_tokens
            * min(top_k / self.settings.top_k, self.settings.max_budget_factor)
        )
        passages = self._expand(selected, budget)
        timings["expand_s"] = time.perf_counter() - mark
        return candidates, selected, passages, used, rerank_skipped, pre_rank

    def _layer1_passages(
        self, plan: QueryPlan, companies: Sequence[dict[str, str]], notes: list[str]
    ) -> list[Passage]:
        if self.layer1 is None or not (
            plan.company_facts or plan.cohort or plan.rank_order != "none"
        ):
            return []
        named = dict.fromkeys((c["cik"], c["company_name"]) for c in companies)
        passages, layer1_notes = self.layer1.passages(
            Layer1Request(
                companies=tuple(named),
                facts=plan.company_facts,
                cohort=plan.cohort,
                metrics=plan.metrics,
                fiscal_years=plan.fiscal_years,
                fiscal_periods=plan.fiscal_periods,
                calendar=plan.calendar,
                filed_months=plan.filed_months,
                rank_order=plan.rank_order,
                rank_basis=plan.rank_basis,
                rank_limit=plan.rank_limit,
            ),
            self.metrics,
            self._tickers,
        )
        notes += layer1_notes
        return passages

    def _metric_passages(
        self, plan: QueryPlan, companies: Sequence[dict[str, str]], notes: list[str]
    ) -> list[Passage]:
        if self.metrics is None or not plan.metrics or not companies:
            return []
        named = dict.fromkeys((c["cik"], c["company_name"]) for c in companies)
        passages, metric_notes = self.metrics.passages(
            MetricRequest(
                companies=tuple(named),
                metrics=plan.metrics,
                fiscal_years=plan.fiscal_years,
                fiscal_periods=plan.fiscal_periods,
                calendar=plan.calendar,
            )
        )
        notes += metric_notes
        return passages

    def _graph_passages(
        self, plan: QueryPlan, companies: Sequence[dict[str, str]], notes: list[str]
    ) -> list[Passage]:
        if self.graph is None or not plan.relations:
            return []
        named = dict.fromkeys((c["cik"], c["company_name"]) for c in companies)
        passages, graph_notes = relation_passages(
            self.graph,
            RelationRequest(
                relations=plan.relations,
                companies=tuple(named),
                risk_codes=plan.risk_codes,
                sic_codes=plan.sic_codes,
            ),
        )
        notes += graph_notes
        return passages

    def _offset_years(
        self, plan: QueryPlan, today: date, notes: list[str]
    ) -> QueryPlan:
        """Fiscal-year offsets ("this fiscal year", "last fiscal year") as
        years of each named company's current fiscal year, else today's."""

        if not plan.fiscal_offsets:
            return plan
        current: set[int] = set()
        for name in plan.corpora:
            target = self.targets[name]
            for company in self._companies(target, plan)[0]:
                year = self._current_fiscal_year(target, company.cik, today)
                if year is not None:
                    current.add(year)
        current = current or {today.year}
        years = {y + o for y in current for o in plan.fiscal_offsets}
        notes.append(
            f"fiscal years {sorted(years)} for offsets {list(plan.fiscal_offsets)}"
        )
        return replace(
            plan,
            fiscal_years=tuple(sorted({*plan.fiscal_years, *years})),
            calendar=False,
        )

    def _current_fiscal_year(self, target: Target, cik: str, today: date) -> int | None:
        """The fiscal year holding `today`: from the newest 10-K/10-Q filed
        by then, counting the quarters since its period end (a 10-K ends
        its year)."""

        payload = first_payload(
            self.client,
            target.collection,
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="cik", match=models.MatchValue(value=cik)
                    ),
                    models.FieldCondition(
                        key="form", match=models.MatchAny(any=["10-K", "10-Q"])
                    ),
                    models.FieldCondition(
                        key="filing_date", range=models.DatetimeRange(lte=today)
                    ),
                ]
            ),
            ["fiscal_year", "fiscal_period", "period_end_date"],
            models.OrderBy(key="filing_date", direction=models.Direction.DESC),
        )
        if not payload or not payload.get("fiscal_year"):
            return None
        quarter = _QUARTER_INDEX.get(str(payload.get("fiscal_period")))
        end = payload.get("period_end_date")
        if quarter is None or not end:
            return None
        days = (today - date.fromisoformat(str(end)[:10])).days
        # Quarters run 90-92 days; the one after the period end holds day 1.
        holding = quarter + 1 + max(days - 1, 0) // 92
        return int(payload["fiscal_year"]) + (holding - 1) // 4

    def _plan_searches(self, plan: QueryPlan, notes: list[str]) -> _Planned:
        planned = _Planned()
        for name in plan.corpora:
            target = self.targets[name]
            companies, missing = self._companies(target, plan)
            planned.unresolved += missing
            planned.companies += [
                {"corpus": name, "cik": c.cik, "company_name": c.company_name}
                for c in companies
            ]
            if missing and not companies:
                # Only companies this corpus does not hold: another company's
                # passages would answer the wrong question.
                notes.append(f"{name}: not searched, no named company is in it")
                planned.filters[name] = []
                continue
            if not self.text_search:
                planned.filters[name] = _describe(plan, companies, None)
                continue
            ladders = self._scopes(target, plan, companies)
            planned.searches += [
                _Search(target, plan.text_for(target.profile.language), ladder)
                for ladder in ladders
            ]
            planned.filters[name] = _describe(plan, companies, ladders[0][0].since)
        if planned.unresolved:
            notes.append(
                f"companies not in the corpus: {', '.join(planned.unresolved)}"
            )
        return planned

    def _candidates(
        self,
        plan: QueryPlan,
        searches: list[_Search],
        notes: list[str],
        timings: dict[str, float],
    ) -> tuple[list[Candidate], bool, list[SearchUsed]]:
        """Embed each distinct search text once, search, collapse same texts
        (fused order). Also whether every search kept its period filter, and
        the filter each search ended with."""

        mark = time.perf_counter()
        texts = list(dict.fromkeys(s.text for s in searches))
        vectors = (
            dict(zip(texts, self.embedder.embed_queries(texts), strict=True))
            if texts
            else {}
        )
        timings["embed_s"] = time.perf_counter() - mark
        mark = time.perf_counter()
        candidates: list[Candidate] = []
        # Comparisons share the candidates (the reranker cost follows them).
        per_search = max(
            self.settings.candidates // max(len(searches), 1), self.settings.top_k
        )
        period_kept = True
        used: list[SearchUsed] = []
        for search in searches:
            hits, relaxed, kept, scope = self._search(
                search, vectors[search.text], plan, per_search
            )
            used.append(
                SearchUsed(search.target.profile.name, search.target.collection, scope)
            )
            period_kept = period_kept and kept
            if relaxed:
                notes.append(relaxed)
            candidates += [Candidate(search.target.profile.name, h) for h in hits]
        unique, removed = dedupe(
            [c.hit for c in candidates],
            prefer_newest=not (plan.fiscal_years and period_kept),
        )
        corpus_of = {c.hit.point_id: c.corpus for c in candidates}
        if removed:
            notes.append(f"{removed} same-text candidates collapsed")
        timings["search_s"] = time.perf_counter() - mark
        return (
            [Candidate(corpus_of[h.point_id], h) for h in unique],
            period_kept,
            used,
        )

    def _companies(
        self, target: Target, plan: QueryPlan
    ) -> tuple[list[Company], list[str]]:
        if plan.source == "rules":
            return target.companies.find_in_text(plan.question), []
        return target.companies.resolve_in_question(
            plan.question, ((m.name, m.ticker) for m in plan.companies)
        )

    def _scopes(
        self, target: Target, plan: QueryPlan, companies: Sequence[Company]
    ) -> list[list[SearchFilter]]:
        """One relaxation ladder per search: one search per company when
        several are compared (each gets its share of candidates)."""

        groups = (
            [[c.cik] for c in companies]
            if len(companies) > 1
            else [[c.cik for c in companies]]
        )
        forms = tuple(f for f in plan.forms if f in target.profile.forms)
        ladders = []
        for ciks in groups:
            asked = SearchFilter(
                tuple(ciks),
                forms,
                plan.fiscal_years,
                plan.fiscal_periods,
                calendar=plan.calendar,
                filed_months=plan.filed_months,
            )
            events = "8-K" in forms or "8k_event" in plan.topics
            full = replace(
                asked,
                windows=period_windows(
                    self.client, target.collection, ciks, asked, events=events
                )
                if plan.fiscal_years
                else yearless_windows(
                    self.client, target.collection, ciks, asked, events=events
                ),
                since=self._since(target, plan, ciks, forms),
            )
            ladder = [full]
            if full.has_period:
                ladder.append(full.without_period())
            if forms:
                ladder.append(ladder[-1].without_forms())
            ladders.append(ladder)
        return ladders

    def _since(
        self,
        target: Target,
        plan: QueryPlan,
        ciks: Sequence[str],
        forms: Sequence[str],
    ) -> date | None:
        """For the latest information: the newest filing of the asked form
        (or the newest earnings release) of the companies; otherwise filings
        of the last LATEST_DAYS before their latest filing."""

        if not plan.wants_latest or plan.fiscal_years or plan.fiscal_periods:
            return None
        if forms or "ex99" in plan.topics:
            # An earnings release is an EX-99 of an 8-K: its topic, not the
            # newest 8-K of any kind (a debt offering), decides.
            ex99 = "ex99" in plan.topics and (not forms or "8-K" in forms)
            wanted = () if ex99 else forms
            newest = self._newest(target, ciks, wanted)
            if newest is not None:
                return newest
        latest = [
            c.latest_filing_date
            for c in target.companies.companies
            if c.latest_filing_date and (not ciks or c.cik in ciks)
        ]
        return (
            min(latest) - LATEST_DAYS
            if ciks and latest
            else (max(latest) - LATEST_DAYS if latest else None)
        )

    def _newest(
        self, target: Target, ciks: Sequence[str], forms: Sequence[str]
    ) -> date | None:
        """Filing date of the oldest among each company's newest filing of
        `forms`, or with none of an EX-99 exhibit."""

        found: list[date] = []
        scopes: list[str | None] = list(ciks) or [None]
        for cik in scopes:
            must: list[models.Condition] = []
            if cik:
                must.append(
                    models.FieldCondition(key="cik", match=models.MatchValue(value=cik))
                )
            must.append(
                models.FieldCondition(
                    key="form", match=models.MatchAny(any=list(forms))
                )
                if forms
                else models.FieldCondition(
                    key="section_topic", match=models.MatchValue(value="ex99")
                )
            )
            payload = first_payload(
                self.client,
                target.collection,
                models.Filter(must=must),
                ["filing_date"],
                models.OrderBy(key="filing_date", direction=models.Direction.DESC),
            )
            if payload:
                found.append(date.fromisoformat(str(payload["filing_date"])[:10]))
        return min(found) if found else None

    def _search(
        self, search: _Search, dense: Sequence[float], plan: QueryPlan, limit: int
    ) -> tuple[list[Hit], str | None, bool, SearchFilter]:
        target, ladder = search.target, search.ladder
        sparse = query_vector(search.text)
        for step, scope in enumerate(ladder):  # never empty
            hits = hybrid_search(
                self.client,
                target.collection,
                HybridQuery(
                    dense,
                    sparse,
                    qdrant_filter(scope),
                    topics=[t for t in plan.topics if t in target.profile.topics],
                    prefetch=self.settings.prefetch,
                    limit=limit,
                    params=target.params,
                ),
            )
            if len(hits) >= self.settings.min_results or step == len(ladder) - 1:
                break
        kept = scope.has_period or not ladder[0].has_period
        if step == 0:
            return hits, None, kept, scope
        dropped = _dropped(ladder[0], scope)
        note = (
            f"{target.profile.name} {','.join(scope.ciks) or 'all'}: "
            f"{dropped} filter dropped ({len(hits)} chunks)"
        )
        return hits, note, kept, scope

    def _rerank(
        self, plan: QueryPlan, candidates: list[Candidate], notes: list[str]
    ) -> tuple[list[Candidate], bool]:
        """Candidates by rerank score (fused order without a reranker); also
        whether a configured reranker was skipped (failed or cooling)."""

        cooling = time.monotonic() < self._rerank_retry_at
        if self.reranker is None or cooling or not candidates:
            if self.reranker is None or cooling:
                notes.append(
                    "reranker cooling down after a failure: fused order"
                    if cooling
                    else "no reranker: fused order"
                )
            fused = [replace(c, final_score=c.hit.score) for c in candidates]
            return fused, self.reranker is not None and cooling
        scored: list[Candidate] = []
        try:
            for corpus in dict.fromkeys(c.corpus for c in candidates):
                group = [c for c in candidates if c.corpus == corpus]
                profile = self.targets[corpus].profile
                documents = [
                    embedded_text(
                        str(c.hit.payload["context"]), str(c.hit.payload["text"])
                    )
                    for c in group
                ]
                query = plan.text_for(profile.language)
                for result in self.reranker.rerank(query, documents):
                    if not 0 <= result.index < len(group):
                        raise LLMResponseError(
                            f"rerank index {result.index} out of {len(group)}"
                        )
                    candidate = group[result.index]
                    scored.append(
                        replace(
                            candidate,
                            rerank_score=round(result.score, 6),
                            final_score=result.score,
                        )
                    )
        except LLMError as error:
            cooldown = self.settings.rerank_cooldown_s
            notes.append(
                f"reranker failed, skipped for {cooldown:.0f} s ({error})"[:300]
            )
            logger.warning("retrieval_rerank_failed", error=str(error)[:300])
            self._rerank_retry_at = time.monotonic() + cooldown
            return [replace(c, final_score=c.hit.score) for c in candidates], True
        # Candidates a `top_n` reranker left out rank below every scored one.
        reranked = {c.hit.point_id for c in scored}
        floor = min((c.final_score for c in scored), default=0.0) - 1.0
        scored += [
            replace(c, final_score=floor - i / len(candidates))
            for i, c in enumerate(
                c for c in candidates if c.hit.point_id not in reranked
            )
        ]
        scored.sort(key=lambda c: -c.final_score)
        return scored, False

    def _recency(
        self,
        plan: QueryPlan,
        candidates: list[Candidate],
        rule: YearRule,
        *,
        period_kept: bool,
    ) -> list[Candidate]:
        """Scores scaled to [0, 1] plus a small time bonus: without a year,
        for newer filings; with a year whose filter had to be dropped (no
        such filing), for filings closest to it. Nothing when the year
        filter held."""

        if (plan.fiscal_years and period_kept) or len(candidates) < 2:
            return candidates
        weight = (
            self.settings.latest_weight
            if plan.wants_latest
            else self.settings.recency_weight
        )
        scored = [c.final_score for c in candidates if c.rerank_score is not None]
        scores = scored or [c.final_score for c in candidates]
        if weight <= 0:
            return candidates
        bonus = (
            _closeness(candidates, plan.fiscal_years, rule)
            if plan.fiscal_years
            else _newness(candidates)
        )
        low, high = min(scores), max(scores)
        adjusted = [
            replace(
                c,
                final_score=(c.final_score - low) / (high - low or 1.0)
                + weight * bonus[c.hit.point_id],
            )
            for c in candidates
        ]
        adjusted.sort(key=lambda c: -c.final_score)
        return adjusted

    def _expand(self, selected: list[Candidate], budget_tokens: int) -> list[Passage]:
        if not selected:
            return []
        order = {c.hit.point_id: i for i, c in enumerate(selected, start=1)}
        passages: list[Passage] = []
        for corpus in dict.fromkeys(c.corpus for c in selected):
            group = [c for c in selected if c.corpus == corpus]
            budget = budget_tokens * len(group) // len(selected)
            found = expand(
                self.client,
                self.targets[corpus].collection,
                [c.hit for c in group],
                ExpandSettings(
                    budget_tokens=budget,
                    window=self.settings.neighbor_window,
                    small_section_chunks=self.settings.small_section_chunks,
                ),
            )
            by_chunk = {c.hit.chunk_id: c for c in group}
            for passage in found:
                best = min(
                    order[by_chunk[i].hit.point_id] for i in passage.hit_chunk_ids
                )
                score = by_chunk[passage.hit_chunk_ids[0]].final_score
                passages.append(replace(passage, rank=best, score=round(score, 6)))
        passages.sort(key=lambda p: p.rank)
        return passages


def _ranking(
    candidates: Sequence[Candidate], pre_rank: Mapping[str, int], selected: set[str]
) -> list[dict[str, Any]]:
    """Candidates best first, with their position in the fused order before
    rerank (`pre_rank`) and whether they are among the delivered top k."""

    return [
        {
            "chunk_id": c.hit.chunk_id,
            "duplicate_chunk_ids": list(c.hit.duplicates),
            "corpus": c.corpus,
            "fused_score": round(c.hit.score, 6),
            "rerank_score": c.rerank_score,
            "score": round(c.final_score, 6),
            "pre_rank": pre_rank[c.hit.point_id],
            "selected": c.hit.point_id in selected,
        }
        for c in candidates
    ]


def _newness(candidates: Sequence[Candidate]) -> dict[str, float]:
    """1 for the newest filing date among the candidates, 0 for the oldest."""

    dates = sorted({str(c.hit.payload.get("filing_date") or "") for c in candidates})
    rank = {d: i / max(len(dates) - 1, 1) for i, d in enumerate(dates)}
    return {
        c.hit.point_id: rank[str(c.hit.payload.get("filing_date") or "")]
        for c in candidates
    }


@dataclass(frozen=True)
class YearRule:
    """How a candidate's year is read for year quotas and closeness."""

    calendar: bool = False
    quarters: bool = False
    windows: tuple[Window, ...] = ()


def _year_of(candidate: Candidate, rule: YearRule) -> int:
    """Fiscal year; for calendar plans the calendar year of the period end
    (`calendar_period`: a full year ends 15 Jun Y-14 Jun Y+1, a quarter
    within 45 days of its end); an 8-K: the asked year whose 8-K window holds
    its filing date (a results release belongs to the year it reports), else
    its filing year."""

    payload = candidate.hit.payload
    end = payload.get("period_end_date")
    if rule.calendar and end and payload.get("fiscal_year"):
        day = date.fromisoformat(str(end)[:10])
        if rule.quarters:
            return (day - timedelta(days=45)).year
        return day.year if (day.month, day.day) >= (6, 15) else day.year - 1
    year = payload.get("fiscal_year")
    if year:
        return int(year)
    filed = date.fromisoformat(str(payload["filing_date"])[:10])
    for window in rule.windows:
        if (
            window.year is not None
            and window.cik in (None, payload.get("cik"))
            and window.start <= filed <= window.end
        ):
            return window.year
    return filed.year


def _closeness(
    candidates: Sequence[Candidate], years: Sequence[int], rule: YearRule
) -> dict[str, float]:
    """1 for filings of the asked year closest to what exists, falling to 0
    for the farthest."""

    distance = {
        c.hit.point_id: min(abs(_year_of(c, rule) - y) for y in years)
        for c in candidates
    }
    far = max(distance.values()) or 1
    return {point: 1 - d / far for point, d in distance.items()}


def _select(
    candidates: list[Candidate],
    top_k: int,
    ciks: list[str],
    years: Sequence[int],
    rule: YearRule,
) -> list[Candidate]:
    """Best `top_k`; when several companies are compared (else several
    years asked), each company (year) first gets `top_k // n` of its own best
    chunks, when it has them."""

    if len(ciks) >= 2:
        groups: list[object] = list(ciks)

        def key(c: Candidate) -> object:
            return c.hit.payload.get("cik")
    elif len(years) >= 2:
        groups = list(years)

        def key(c: Candidate) -> object:
            return _year_of(c, rule)
    else:
        return candidates[:top_k]
    share = max(top_k // len(groups), 1)
    chosen: list[Candidate] = []
    for group in groups:
        chosen += [c for c in candidates if key(c) == group][:share]
    ids = {c.hit.point_id for c in chosen}
    chosen += [c for c in candidates if c.hit.point_id not in ids][
        : max(top_k - len(chosen), 0)
    ]
    rank = {c.hit.point_id: i for i, c in enumerate(candidates)}
    # More groups than slots: the best-ranked shares win.
    return sorted(chosen, key=lambda c: rank[c.hit.point_id])[:top_k]


def _dropped(full: SearchFilter, relaxed: SearchFilter) -> str:
    dropped = []
    if full.has_period and not relaxed.has_period:
        dropped.append("recency" if full.since else "period")
    dropped += ["form"] if full.forms and not relaxed.forms else []
    return " and ".join(dropped)


def _describe(
    plan: QueryPlan, companies: Sequence[Company], since: date | None
) -> list[str]:
    found = [f"cik {', '.join(c.cik for c in companies)}"] if companies else []
    if plan.fiscal_years or plan.fiscal_periods:
        found.append("calendar periods" if plan.calendar else "fiscal periods")
    if since:
        found.append(f"latest: filed since {since.isoformat()}")
    if plan.fiscal_years:
        found.append(f"fiscal_year {', '.join(map(str, plan.fiscal_years))}")
    if plan.fiscal_periods:
        found.append(f"fiscal_period {', '.join(plan.fiscal_periods)}")
    if plan.filed_months:
        found.append(f"filed in {', '.join(plan.filed_months)}")
    if plan.forms:
        found.append(f"form {', '.join(plan.forms)}")
    if plan.topics:
        found.append(f"boost topics {', '.join(plan.topics)}")
    return found
