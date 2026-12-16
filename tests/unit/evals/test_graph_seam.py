"""Seam: ideal layer-1 retrieval per template -> graph_match covers every item."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import cache
from typing import Any

import pytest

from src.evals.graph_data import Directory, GraphTables
from src.evals.graph_match import coverage
from src.evals.graph_templates import TEMPLATES, answer_for, country_name
from src.rag_engine.retrieval.graph_facts import (
    CohortFilter,
    FactAsk,
    Layer1Graph,
    Layer1Request,
)
from src.rag_engine.retrieval.metrics import MetricRequest, MetricTable
from tests.unit.evals.graph_world import (
    profiles,
    world_directory,
    world_rows,
    world_tables,
)

pytestmark = pytest.mark.unit

KIND = {"Segment": "segments", "Product": "products", "Geography": "geographies"}


@cache
def world() -> tuple[GraphTables, Directory, Layer1Graph, MetricTable]:
    rows = world_rows()
    tables = world_tables()
    return (
        tables,
        world_directory(tables),
        Layer1Graph.from_rows(rows, profiles=profiles()),
        MetricTable.from_rows(rows["metric_values"]),
    )


class _Plan:
    """The plan a perfect query model would write for one sampled question."""

    def __init__(self, tables: GraphTables, p: dict[str, Any]) -> None:
        self.tables, self.p = tables, p
        self.years = (int(p["fiscal_year"]),) if "fiscal_year" in p else ()

    def named(self, *ciks: str) -> tuple[tuple[str, str], ...]:
        return tuple((cik, self.tables.companies[cik].company_name) for cik in ciks)

    def cohort(self, *more: CohortFilter) -> tuple[CohortFilter, ...]:
        kind, _, value = str(self.p.get("cohort", "")).partition(":")
        if not kind:
            return more
        return (
            CohortFilter("sector" if kind == "sector" else "industry", (value,)),
            *more,
        )

    def member_ask(self) -> FactAsk:
        member = self.tables.members[self.p["member_id"]]
        return FactAsk(KIND[member.label], (member.display_name,))

    def auditor(self) -> CohortFilter:
        name = self.tables.members[self.p["auditor"]].display_name
        return CohortFilter("auditors", (name,))

    def country(self) -> CohortFilter:
        return CohortFilter("geographies", (country_name(self.p["country"]),))

    def by_quarter(self) -> dict[str, Any]:
        quarter = self.p["quarter"]
        return {
            "fiscal_years": (int(quarter[:4]),),
            "fiscal_periods": (f"Q{quarter[-1]}",),
            "calendar": True,
        }

    def facts(self, *asks: FactAsk, **more: Any) -> Layer1Request:
        return Layer1Request(self.named(self.p["cik"]), asks, **more)

    def members_of(self, kind: str) -> Layer1Request:
        return self.facts(FactAsk(kind), metrics=("revenue",), fiscal_years=self.years)

    def member_value(self) -> Layer1Request:
        period = self.p["fiscal_period"]
        return self.facts(
            self.member_ask(),
            metrics=("revenue",),
            fiscal_years=self.years,
            fiscal_periods=() if period == "FY" else (period,),
        )

    def in_cohort(self, *more: CohortFilter) -> Layer1Request:
        return Layer1Request(cohort=self.cohort(*more), fiscal_years=self.years)

    def cohort_top(self) -> Layer1Request:
        return Layer1Request(
            cohort=self.cohort(),
            metrics=(self.p["metric"],),
            fiscal_years=self.years,
            rank_order="highest" if self.p["order"] == "desc" else "lowest",
            rank_limit=int(self.p["k"]),
        )

    def named_ranking(self) -> Layer1Request:
        return Layer1Request(
            self.named(*self.p["ciks"].split("|")),
            metrics=(self.p["metric"],),
            fiscal_years=self.years,
        )

    def peers(self) -> Layer1Request:
        name = self.tables.companies[self.p["cik"]].company_name
        return Layer1Request(
            self.named(self.p["cik"]),
            cohort=self.cohort(CohortFilter("auditors", (), name)),
            fiscal_years=self.years,
        )

    def filter_then_rank(self) -> Layer1Request:
        return Layer1Request(
            cohort=self.cohort(self.country()),
            metrics=("revenue",),
            fiscal_years=self.years,
            rank_order="highest",
            rank_basis="member_value",
            rank_limit=1,
        )

    def trend(self) -> Layer1Request:
        fy = int(self.p["fiscal_year"])
        return self.facts(
            metrics=(self.p["metric"],), fiscal_years=(fy - 2, fy - 1, fy)
        )


PLANS: dict[str, Callable[[_Plan], Layer1Request]] = {
    "auditor_of": lambda x: x.facts(FactAsk("auditors"), fiscal_years=x.years),
    "exchanges_of": lambda x: x.facts(FactAsk("exchanges")),
    "segments_of": lambda x: x.members_of("segments"),
    "products_of": lambda x: x.members_of("products"),
    "geographies_of": lambda x: x.members_of("geographies"),
    "member_value": _Plan.member_value,
    "filed_items": lambda x: x.facts(FactAsk("events_8k"), **x.by_quarter()),
    "companies_in_country": lambda x: x.in_cohort(x.country()),
    "companies_by_auditor": lambda x: x.in_cohort(x.auditor()),
    "companies_on_exchange": lambda x: x.in_cohort(
        CohortFilter("exchanges", (x.p["exchange"].removeprefix("exchange:"),))
    ),
    "companies_filed_item": lambda x: Layer1Request(
        cohort=x.cohort(CohortFilter("events_8k", (x.p["item"],))), **x.by_quarter()
    ),
    "cohort_top": _Plan.cohort_top,
    "named_ranking": _Plan.named_ranking,
    "shared_auditor_peers": _Plan.peers,
    "auditor_and_country": lambda x: x.in_cohort(x.auditor(), x.country()),
    "filter_then_rank": _Plan.filter_then_rank,
    "metric_trend": _Plan.trend,
    "member_first_seen": lambda x: x.facts(x.member_ask()),
    "member_last_seen": lambda x: x.facts(x.member_ask()),
    "auditor_change": lambda x: x.facts(FactAsk("auditors")),
}


def test_every_template_has_a_plan() -> None:
    assert sorted(PLANS) == sorted(TEMPLATES)


def _misses(template: str, *, calendar: bool = False) -> tuple[int, list[Any]]:
    """(answers checked, missed items); `calendar` re-reads FY years as
    calendar years and keeps only items of December year-end companies."""

    tables, directory, graph, metrics = world()
    checked, missed = 0, []
    for params in TEMPLATES[template].candidates(tables, directory):
        answer = answer_for(tables, directory, template, params)
        if answer is None:
            continue
        request = PLANS[template](_Plan(tables, params))
        if calendar:
            if request.calendar or not request.fiscal_years:
                continue
            request = replace(request, calendar=True)
        passages, _ = graph.passages(request, metrics)
        if request.companies and request.metrics:
            found, _ = metrics.passages(
                MetricRequest(
                    request.companies,
                    request.metrics,
                    request.fiscal_years,
                    request.fiscal_periods,
                    request.calendar,
                )
            )
            passages = found + passages
        dicts = [p.as_dict() for p in passages]
        checked += 1
        for item, ok in zip(answer.items, coverage(dicts, answer), strict=True):
            december = (
                item.company is not None
                and tables.companies[item.company.cik].fy_end_month == 12
            )
            if not ok and (december or not calendar):
                missed.append((params, item.kind, item.label))
    return checked, missed


@pytest.mark.parametrize("template", sorted(TEMPLATES))
def test_ideal_retrieval_covers_every_item(template: str) -> None:
    checked, missed = _misses(template)
    assert checked > 0
    assert missed == []


@pytest.mark.parametrize("template", sorted(TEMPLATES))
def test_calendar_labels_cover_december_year_ends(template: str) -> None:
    # "in 2024" read as calendar: lines print CY2024, the item says FY2024.
    assert _misses(template, calendar=True)[1] == []
