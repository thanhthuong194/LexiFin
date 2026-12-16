from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from src.evals import sampling_graph
from src.evals.graph_data import Directory
from src.evals.graph_templates import MAX_ANCHOR_USES, MAX_COHORT_USES, TEMPLATES
from src.evals.sampling import (
    GRAPH_TYPE_QUOTAS,
    PLANS,
    SampleSettings,
    min_relative,
    sample_tasks,
)
from src.evals.sampling_graph import (
    GraphCandidate,
    PickedGraph,
    graph_candidates,
    graph_tags,
    pick_graph,
    relative_eligible,
    sample_from_tables,
    template_quotas,
    with_answer,
)
from src.evals.testset import EvalTask, jsonl_line
from tests.unit.evals.graph_world import (
    AS_OF,
    S1,
    U1,
    world_bronze,
    world_directory,
    world_gold,
    world_tables,
)

pytestmark = pytest.mark.unit

TABLES = world_tables()
DIRECTORY = world_directory(TABLES)
SETTINGS = SampleSettings(
    total=120, seed=3, plan_id="v2graph", as_of=AS_OF, task_prefix="g"
)
CANDIDATES = graph_candidates(TABLES, DIRECTORY, AS_OF)


def sample(seed: int = 3, relative: int | None = None) -> list[EvalTask]:
    settings = replace(SETTINGS, seed=seed, min_relative=relative)
    return sample_from_tables(TABLES, DIRECTORY, settings)


def candidate(template: str, **params: str) -> GraphCandidate:
    return next(c for c in CANDIDATES[template] if c.params == params)


def full(template: str, **params: str) -> PickedGraph:
    return with_answer(candidate(template, **params), TABLES, DIRECTORY)


def test_v2graph_quotas_sum_to_120_and_type_counts() -> None:
    assert PLANS["v2graph"] == GRAPH_TYPE_QUOTAS
    assert sum(GRAPH_TYPE_QUOTAS.values()) == 120
    assert min_relative(120, "v2graph") == 15
    quotas = template_quotas(120)
    assert quotas == {name: t.quota for name, t in TEMPLATES.items()}
    small = template_quotas(12)
    assert sum(small.values()) == 12
    assert all(small[name] <= quotas[name] for name in quotas)


def test_deterministic_for_seed_and_differs_across_seeds() -> None:
    first = [jsonl_line(t) for t in sample()]
    assert first == [jsonl_line(t) for t in sample()]
    assert first != [jsonl_line(t) for t in sample(4)]


# sha256 of the seed-3 tasks (one jsonl line each) as sampled when candidates
# still held their full answers: picking on the light fields and recomputing
# answers for the picked ones must give the same tasks (hints name the
# auditor of auditor-cohort templates since 2026-12-16).
SEED_3_DIGEST = "0848de76cdfbc9ea361359c562812f036defdb5a9222f0c81bda15d7c5642072"


def test_candidates_hold_no_answer_and_tasks_unchanged() -> None:
    assert "answer" not in GraphCandidate.__dataclass_fields__
    lines = "".join(jsonl_line(t) + "\n" for t in sample())
    assert hashlib.sha256(lines.encode()).hexdigest() == SEED_3_DIGEST


def test_picker_spreads_sectors_deciles_caps_anchor_and_cohort() -> None:
    tasks = sample()
    named = Counter(c.cik for t in tasks for c in t.companies)
    assert max(named.values()) <= MAX_ANCHOR_USES
    used = Counter(
        t.graph.params["cohort"]
        for t in tasks
        if t.graph and "cohort" in t.graph.params
    )
    assert max(used.values()) <= MAX_COHORT_USES
    keys = [
        (t.graph.template, tuple(sorted(t.graph.params.items())))
        for t in tasks
        if t.graph
    ]
    assert len(keys) == len(set(keys))
    sectors = Counter(
        t.cell.get("sector") for t in tasks if t.question_type == "relation"
    )
    assert len(sectors) >= 2
    asc = [t for t in tasks if t.graph and t.graph.order == "asc"]
    assert len(asc) <= round(TEMPLATES["cohort_top"].quota * 0.25)


def test_shortfall_refills_same_type_and_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    # caps off: the 14-company world cannot fill 120 tasks under them
    monkeypatch.setattr(sampling_graph, "MAX_ANCHOR_USES", 99)
    monkeypatch.setattr(sampling_graph, "MAX_COHORT_USES", 99)
    events: dict[str, dict[str, dict[str, object]]] = {}

    def warning(event: str, **fields: dict[str, object]) -> None:
        events[event] = fields

    monkeypatch.setattr(sampling_graph.logger, "warning", warning)
    candidates = dict(CANDIDATES)
    candidates["auditor_change"] = []  # rare: refilled by metric_trend
    picked = pick_graph(candidates, template_quotas(120), 3, 0)
    temporal = [c for c in picked if c.template.qtype == "temporal_change"]
    assert len(temporal) == 20
    assert sum(c.template.name == "metric_trend" for c in temporal) > 8
    shortfall = events["eval_sampling_shortfall"]
    assert "auditor_change" in shortfall["templates"]
    assert "temporal_change" not in shortfall["types"]


def test_tags() -> None:
    peers = full(
        "companies_in_country",
        cohort="sector:Utilities",
        fiscal_year="2024",
        country="CA",
    )
    tags = graph_tags(peers, TABLES, DIRECTORY)
    assert tags[:2] == ("graph", "layer1")
    assert {"set_answer", "cohort"} <= set(tags)
    assert "fiscal_calendar" not in tags
    hop = full("auditor_and_country", cohort="sector:Information Technology",
                    fiscal_year="2024", auditor="auditor:pcaob:42", country="JP")  # fmt: skip
    assert {"two_hop", "fiscal_calendar"} <= set(graph_tags(hop, TABLES, DIRECTORY))
    trend = full("metric_trend", cik=U1, metric="revenue", fiscal_year="2025")
    trend_tags = graph_tags(trend, TABLES, DIRECTORY)
    assert {"series", "relative_time"} <= set(trend_tags)
    quarter = full(
        "companies_filed_item",
        cohort="sector:Utilities",
        quarter="2026-Q3",
        item="5.02",
    )
    assert {"calendar_period", "relative_time"} <= set(
        graph_tags(quarter, TABLES, DIRECTORY)
    )
    seen = full("member_first_seen", cik=S1, member_id=f"{S1}:Product:automotive")
    assert {"first_seen", "fiscal_calendar"} <= set(graph_tags(seen, TABLES, DIRECTORY))
    padded = Directory(
        DIRECTORY.refs,
        {**{f"{n:010d}": 1 for n in range(60)}, **DIRECTORY.deciles, U1: 9},
        DIRECTORY.display,
    )
    assert "small_company" in graph_tags(trend, TABLES, padded)
    assert "small_company" not in trend_tags  # universe under 50


def test_relative_time_aim() -> None:
    trend = full("metric_trend", cik=U1, metric="revenue", fiscal_year="2025")
    assert relative_eligible(TABLES, trend.answer, AS_OF)
    assert not relative_eligible(TABLES, trend.answer, None)
    old = full("metric_trend", cik=U1, metric="revenue", fiscal_year="2024")
    assert not relative_eligible(TABLES, old.answer, AS_OF)
    s1 = full("metric_trend", cik=S1, metric="revenue", fiscal_year="2026")
    assert relative_eligible(TABLES, s1.answer, AS_OF)  # FY ends January
    aimed = sum("relative_time" in t.tags for t in sample(relative=40))
    plain = sum("relative_time" in t.tags for t in sample(relative=0))
    assert aimed >= 40 > plain or aimed > plain


def test_assembled_tasks_validate_and_jsonl_round_trip(tmp_path: Path) -> None:
    tasks = sample()
    assert 30 <= len(tasks) < 120  # company and cohort caps bind on 14 companies
    assert [t.task_id for t in tasks[:3]] == ["g0001", "g0002", "g0003"]
    present = [q for q in GRAPH_TYPE_QUOTAS if any(t.question_type == q for t in tasks)]
    assert [t.question_type for t in tasks[: len(present)]] == present  # rotation
    for task in tasks:
        assert task.graph is not None and task.data_kind == "graph"
        assert task.hint and task.cell["template"] == task.graph.template
        assert "  " not in task.hint and "()" not in task.hint  # no blank name
        assert EvalTask.model_validate_json(jsonl_line(task)) == task
        if (
            "cohort" in task.graph.params
            and task.graph.template != "shared_auditor_peers"
        ):
            assert task.companies == () and task.mention_style == "name"
    gold, bronze = world_gold(tmp_path), world_bronze(tmp_path)
    settings = replace(SETTINGS, total=20, bronze_dir=bronze)
    from_gold, version = sample_tasks(tmp_path / "silver", gold, settings)
    assert version is None
    assert 0 < len(from_gold) <= 20
    assert all(t.graph is not None for t in from_gold)
