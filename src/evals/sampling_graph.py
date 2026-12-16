"""Sample graph eval tasks (`--plan v2graph`) from Gold layer 1.

Every template enumerates candidates in a deterministic order and keeps those
`answer_for` accepts, holding only what picking needs (the answer is
recomputed for picked candidates: `answer_for` is deterministic); picks per template quota take the least-used value of
each coverage dimension within the question type, ties broken by
`rank(seed, json.dumps(params, sort_keys=True))`. A company names at most
MAX_ANCHOR_USES tasks, a cohort scopes at most MAX_COHORT_USES. Shortfalls
refill from the same type's other templates; `relative_time` candidates come
first until the aim is met. No chunks or Silver are read.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from src.evals.graph_data import (
    Directory,
    GraphTables,
    company_directory,
    newest_fy,
    read_graph_tables,
)
from src.evals.graph_templates import (
    MAX_ANCHOR_USES,
    MAX_COHORT_USES,
    TEMPLATES,
    Template,
    answer_for,
    quarter_ready,
)
from src.evals.sampling import (
    GRAPH_TYPE_QUOTAS,
    PERSONAS,
    SMALL_DECILE,
    SMALL_UNIVERSE,
    Picker,
    SampleSettings,
    _styles,
    relabel,
)
from src.evals.testset import EvalTask, GraphAnswer, QuestionType
from src.rag_engine.layer1_terms import fiscal_label
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Coverage dimensions of a candidate (Picker narrows them in this order).
GRAPH_DIMS = ("sector", "size_decile", "fiscal_year", "topic", "cohort_kind", "size")
_SIZE_BUCKETS = ((1, "1"), (3, "2-3"), (7, "4-7"))
_FISCAL_TEMPLATES = frozenset(
    {"member_first_seen", "member_last_seen", "auditor_change"}
)


@dataclass(frozen=True)
class GraphCandidate:
    """An accepted candidate without its answer (memory: one per candidate)."""

    template: Template
    params: dict[str, str]  # as the template enumerated them (the pick key)
    named: tuple[str, ...]  # CIKs the question names
    dims: tuple[str, ...]
    relative: bool  # relative-time eligible against `as_of`

    @property
    def key(self) -> str:
        return json.dumps(self.params, sort_keys=True)


@dataclass(frozen=True)
class PickedGraph:
    """A picked candidate with its recomputed answer."""

    candidate: GraphCandidate
    answer: GraphAnswer

    @property
    def template(self) -> Template:
        return self.candidate.template


def with_answer(
    candidate: GraphCandidate, tables: GraphTables, directory: Directory
) -> PickedGraph:
    answer = answer_for(tables, directory, candidate.template.name, candidate.params)
    if answer is None:  # answer_for is deterministic: accepted once, accepted again
        raise ValueError(f"graph candidate no longer answers: {candidate.key}")
    return PickedGraph(candidate, answer)


def named_ciks(answer: GraphAnswer) -> tuple[str, ...]:
    """Companies the question names: the anchor or company, or the ranked list."""

    params = answer.params
    if "ciks" in params:
        return tuple(params["ciks"].split("|"))
    return (params["cik"],) if "cik" in params else ()


def _scaled[K: str](weights: Mapping[K, int], total: int) -> dict[K, int]:
    """Quotas summing to `total`, proportional to `weights` (largest remainder)."""

    weight = sum(weights.values())
    exact = {name: total * count / weight for name, count in weights.items()}
    quotas = {name: int(value) for name, value in exact.items()}
    for name in sorted(weights, key=lambda n: quotas[n] - exact[n])[
        : total - sum(quotas.values())
    ]:
        quotas[name] += 1
    return quotas


def template_quotas(total: int) -> dict[str, int]:
    """Per-template quotas: type quotas scaled to `total`, then template
    quotas scaled within each type (exactly R5 at 120)."""

    types = _scaled(GRAPH_TYPE_QUOTAS, total)
    quotas: dict[str, int] = {}
    for qtype, count in types.items():
        weights = {t.name: t.quota for t in TEMPLATES.values() if t.qtype == qtype}
        quotas |= _scaled(weights, count)
    return quotas


# --- periods and tags --------------------------------------------------------------------


def _previous_quarter(day: date) -> str:
    index = day.year * 4 + (day.month - 1) // 3 - 1
    return f"{index // 4}-Q{index % 4 + 1}"


def relative_eligible(
    tables: GraphTables, answer: GraphAnswer, as_of: date | None
) -> bool:
    """R18: a single company's asked FY is its newest, one before `as_of`'s
    fiscal year; a cohort's FY is `as_of.year - 1` and every cohort company's
    newest; an 8-K quarter is the one before `as_of`'s and covered."""

    if as_of is None:
        return False
    params = answer.params
    if "quarter" in params:
        quarter = params["quarter"]
        return quarter == _previous_quarter(as_of) and quarter_ready(tables, quarter)
    if "fiscal_year" not in params or params.get("fiscal_period", "FY") != "FY":
        return False
    fy = int(params["fiscal_year"])
    named = named_ciks(answer)
    if "cohort" in params:
        ciks = {c.cik for c in answer.cohort} | set(named)
        return fy == as_of.year - 1 and all(newest_fy(tables, c) == fy for c in ciks)
    for cik in named:
        company = tables.companies[cik]
        current = fiscal_label(as_of, company.fy_end_month, company.fy_offset)[0]
        if newest_fy(tables, cik) != fy or fy != current - 1:
            return False
    return bool(named)


def _companies_of(answer: GraphAnswer) -> set[str]:
    answers = {i.company.cik for i in answer.answers if i.company is not None}
    return answers | {c.cik for c in answer.cohort} | set(named_ciks(answer))


def graph_tags(
    picked: PickedGraph, tables: GraphTables, directory: Directory
) -> tuple[str, ...]:
    candidate, answer = picked.candidate, picked.answer
    params = answer.params
    tags = ["graph", "layer1"]
    if answer.shape == "set":
        tags.append("set_answer")
    if "cohort" in params:
        tags.append("cohort")
    if candidate.template.qtype == "multi_hop":
        tags.append("two_hop")
    if answer.shape == "series":
        tags.append("series")
    companies = _companies_of(answer)
    fiscal = "fiscal_year" in params or answer.template in _FISCAL_TEMPLATES
    if fiscal and any(
        c in tables.companies and tables.companies[c].fy_end_month != 12
        for c in companies
    ):
        tags.append("fiscal_calendar")
    if candidate.relative:
        tags.append("relative_time")
    if "quarter" in params:
        tags.append("calendar_period")
    named = set(candidate.named) | {
        i.company.cik for i in answer.answers if i.company is not None
    }
    if len(directory.deciles) >= SMALL_UNIVERSE and any(
        directory.deciles.get(c, 0) >= SMALL_DECILE for c in named
    ):
        tags.append("small_company")
    if answer.template in ("member_first_seen", "member_last_seen"):
        tags.append("first_seen")
    return tuple(tags)


# --- candidates ----------------------------------------------------------------------------


def _size(answer: GraphAnswer) -> str:
    count = len(answer.answers)
    return next((name for top, name in _SIZE_BUCKETS if count <= top), "8-15")


def _dims(
    template: Template, answer: GraphAnswer, named: Sequence[str], directory: Directory
) -> tuple[str, ...]:
    params = answer.params
    cohort = params.get("cohort", "")
    kind, _, value = cohort.partition(":")
    if named:
        sector = directory.refs[named[0]].sector or "unknown"
        decile = str(directory.deciles.get(named[0], "-"))
    else:
        sector, decile = (value if kind == "sector" else "cohort"), "-"
    year = params.get("fiscal_year") or params.get("quarter", "")[:4] or "-"
    topic = params.get("metric") or params.get("item") or template.edge or "-"
    return (sector, decile, year, topic, kind or "-", _size(answer))


def graph_candidates(
    tables: GraphTables, directory: Directory, as_of: date | None
) -> dict[str, list[GraphCandidate]]:
    """Accepted candidates per template, in sorted-params order."""

    found: dict[str, list[GraphCandidate]] = {}
    for name in sorted(TEMPLATES):
        template = TEMPLATES[name]
        params_list = sorted(
            template.candidates(tables, directory),
            key=lambda p: json.dumps(p, sort_keys=True),
        )
        kept: list[GraphCandidate] = []
        for params in params_list:
            answer = answer_for(tables, directory, name, params)
            if answer is None:
                continue
            named = named_ciks(answer)
            kept.append(
                GraphCandidate(
                    template,
                    params,
                    named,
                    _dims(template, answer, named, directory),
                    relative_eligible(tables, answer, as_of),
                )
            )
        logger.info("eval_graph_candidates", template=name, candidates=len(kept))
        found[name] = kept
    return found


# --- picking -------------------------------------------------------------------------------


@dataclass
class GraphPicker:
    """Template picks with caps on companies, cohorts and template limits."""

    picker: Picker
    relative_needed: int = 0

    def __post_init__(self) -> None:
        self.anchors: Counter[str] = Counter()
        self.cohorts: Counter[str] = Counter()
        self.limits: Counter[tuple[str, str, str]] = Counter()
        self.taken: set[tuple[str, str]] = set()
        self.picked: list[GraphCandidate] = []

    def allowed(self, candidate: GraphCandidate, quota: int) -> bool:
        template, params = candidate.template, candidate.params
        if (template.name, candidate.key) in self.taken:
            return False
        if any(self.anchors[c] >= MAX_ANCHOR_USES for c in candidate.named):
            return False
        cohort = params.get("cohort")
        if cohort is not None and self.cohorts[cohort] >= MAX_COHORT_USES:
            return False
        if template.limit is not None:
            param, value, share = template.limit
            if params.get(param) == value:
                cap = max(1, round(quota * share))
                return self.limits[(template.name, param, value)] < cap
        return True

    def take(self, candidates: Sequence[GraphCandidate], count: int, quota: int) -> int:
        """Pick up to `count` of `candidates`; returns how many."""

        taken = 0
        while taken < count:
            live = [c for c in candidates if self.allowed(c, quota)]
            if not live:
                break
            fresh = [c for c in live if c.relative] if self.relative_needed > 0 else []
            pool = fresh or live
            qtype = pool[0].template.qtype
            choice = self.picker.narrow(
                ((c.dims, c) for c in pool), GRAPH_DIMS, qtype, lambda c: c.key
            )[1]
            self.picker.add(qtype, GRAPH_DIMS, choice.dims)
            self._record(choice)
            taken += 1
        return taken

    def _record(self, choice: GraphCandidate) -> None:
        self.taken.add((choice.template.name, choice.key))
        self.anchors.update(choice.named)
        if "cohort" in choice.params:
            self.cohorts[choice.params["cohort"]] += 1
        if choice.template.limit is not None:
            param, value, _ = choice.template.limit
            if choice.params.get(param) == value:
                self.limits[(choice.template.name, param, value)] += 1
        if choice.relative:
            self.relative_needed -= 1
        self.picked.append(choice)


def pick_graph(
    candidates: Mapping[str, Sequence[GraphCandidate]],
    quotas: Mapping[str, int],
    seed: int,
    relative: int,
) -> list[GraphCandidate]:
    """Picks per template quota (templates in name order), then each type's
    shortfall refilled from its templates in quota order; logs shortfalls."""

    picker = GraphPicker(Picker(seed), relative_needed=relative)
    got: Counter[str] = Counter()
    for name in sorted(quotas):
        got[name] = picker.take(candidates.get(name, ()), quotas[name], quotas[name])
    by_type: dict[QuestionType, list[str]] = defaultdict(list)
    for name in quotas:
        by_type[TEMPLATES[name].qtype].append(name)
    for names in by_type.values():
        short = sum(quotas[n] for n in names) - sum(got[n] for n in names)
        for name in sorted(names, key=lambda n: (-quotas[n], n)):
            if short <= 0:
                break
            extra = picker.take(candidates.get(name, ()), short, quotas[name])
            got[name] += extra
            short -= extra
    shortfall = {n: f"{got[n]}/{q}" for n, q in sorted(quotas.items()) if got[n] < q}
    types = {
        qtype: sum(got[n] for n in names) - sum(quotas[n] for n in names)
        for qtype, names in by_type.items()
    }
    if shortfall:
        logger.warning(
            "eval_sampling_shortfall",
            templates=shortfall,
            types={q: n for q, n in types.items() if n < 0},
        )
    if relative:
        tagged = sum(c.relative for c in picker.picked)
        log = logger.info if tagged >= relative else logger.warning
        log("eval_sampling_relative_time", tasks=tagged, wanted=relative)
    return picker.picked


# --- assembly ------------------------------------------------------------------------------


def graph_cell(picked: PickedGraph, directory: Directory) -> dict[str, str]:
    answer, params = picked.answer, picked.answer.params
    named = picked.candidate.named
    cohort = params.get("cohort", "")
    sectors = dict.fromkeys(directory.refs[c].sector or "unknown" for c in named)
    if cohort.startswith("sector:"):
        sectors = {cohort.removeprefix("sector:"): None}
    period = params.get("fiscal_period") or ("FY" if "fiscal_year" in params else "")
    cell = {
        "template": answer.template,
        "shape": answer.shape,
        "cik": "|".join(named),
        "cohort": cohort,
        "sector": "|".join(sectors),
        "size_decile": "|".join(
            str(directory.deciles[c]) for c in named if c in directory.deciles
        ),
        "fiscal_year": params.get("fiscal_year", ""),
        "fiscal_period": params.get("quarter") or period,
        "metric": params.get("metric", ""),
        "edge": picked.template.edge or "",
        "item_code": params.get("item", ""),
        "answer_size": str(len(answer.answers)),
    }
    return {key: value for key, value in cell.items() if value}


def _interleave(picked: Sequence[GraphCandidate]) -> list[GraphCandidate]:
    queues: dict[str, list[GraphCandidate]] = defaultdict(list)
    for candidate in picked:
        queues[candidate.template.qtype].append(candidate)
    ordered: list[GraphCandidate] = []
    while any(queues.values()):
        for qtype in GRAPH_TYPE_QUOTAS:
            if queues[qtype]:
                ordered.append(queues[qtype].pop(0))
    return ordered


def assemble_graph(
    picked: Sequence[GraphCandidate], tables: GraphTables, directory: Directory
) -> list[EvalTask]:
    """EvalTasks in type rotation, personas and mention styles rotated per type."""

    types = list(GRAPH_TYPE_QUOTAS)
    seen: Counter[str] = Counter()
    tasks: list[EvalTask] = []
    for number, candidate in enumerate(_interleave(picked), start=1):
        full = with_answer(candidate, tables, directory)
        qtype = candidate.template.qtype
        j = seen[qtype] + types.index(qtype)
        seen[qtype] += 1
        companies = tuple(directory.refs[c] for c in candidate.named)
        styles = _styles(companies)
        tasks.append(
            EvalTask(
                task_id=f"g{number:04d}",
                question_type=qtype,
                data_kind="graph",
                persona=PERSONAS[j % len(PERSONAS)],
                mention_style=styles[(j + j // len(PERSONAS)) % len(styles)],
                companies=companies,
                hint=candidate.template.hint(full.answer, directory),
                cell=graph_cell(full, directory),
                tags=graph_tags(full, tables, directory),
                graph=full.answer,
            )
        )
    return tasks


def sample_graph_tasks(
    data_dir: Path, gold_dir: Path, settings: SampleSettings
) -> list[EvalTask]:
    """Graph tasks from the layer-1 Gold at `gold_dir` and the universe of
    `settings.bronze_dir` (default `<data_dir>/bronze/sec_filings`)."""

    tables = read_graph_tables(gold_dir)
    directory = company_directory(
        tables, settings.bronze_dir or data_dir / "bronze" / "sec_filings"
    )
    return sample_from_tables(tables, directory, settings)


def sample_from_tables(
    tables: GraphTables, directory: Directory, settings: SampleSettings
) -> list[EvalTask]:
    candidates = graph_candidates(tables, directory, settings.as_of)
    picked = pick_graph(
        candidates,
        template_quotas(settings.total),
        settings.seed,
        settings.relative_wanted() if settings.as_of is not None else 0,
    )
    return relabel(
        assemble_graph(picked, tables, directory), settings.task_prefix, settings.split
    )
