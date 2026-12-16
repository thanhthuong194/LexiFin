from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.evals.testset import (
    AnswerItem,
    CompanyRef,
    EvalQuestion,
    EvalTask,
    ExpectedFilters,
    GraphAnswer,
    GraphRow,
    jsonl_line,
    read_jsonl,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
TRACKED: tuple[tuple[str, type[EvalTask | EvalQuestion]], ...] = (
    ("evals/sets/v1.2/questions.jsonl", EvalQuestion),
    ("evals/sets/v2/questions.jsonl", EvalQuestion),
    ("evals/sets/v2/tasks.jsonl", EvalTask),
    ("evals/sets/v2/extra/tasks.jsonl", EvalTask),
)
APPLE = CompanyRef(cik="0000320193", name="Apple Inc.")
ROW = GraphRow(table="members", key={"member_id": "auditor:pcaob:42"})


def graph(**changes: Any) -> GraphAnswer:
    fields: dict[str, Any] = {
        "template": "auditor_of",
        "params": {"cik": APPLE.cik, "fiscal_year": "2024"},
        "shape": "value",
        "items": (AnswerItem(kind="auditor", label="Ernst & Young LLP", rows=(0,)),),
        "rows": (ROW,),
    }
    return GraphAnswer(**(fields | changes))


def company(label: str, value: str | None = "1", row: int = 0) -> AnswerItem:
    return AnswerItem(kind="company", label=label, value=value, rows=(row,))


def graph_task(**changes: Any) -> EvalTask:
    fields: dict[str, Any] = {
        "task_id": "g0001",
        "question_type": "relation",
        "data_kind": "graph",
        "persona": "equity analyst",
        "mention_style": "name",
        "companies": (APPLE,),
        "graph": graph(),
    }
    return EvalTask(**(fields | changes))


@pytest.mark.parametrize(("path", "model"), TRACKED)
def test_tracked_sets_round_trip_byte_identical(
    path: str, model: type[EvalTask | EvalQuestion]
) -> None:
    file = ROOT / path
    lines = [line for line in file.read_text(encoding="utf-8").splitlines() if line]
    rows = read_jsonl(file, model)
    assert [jsonl_line(row) for row in rows] == lines


def test_graph_task_needs_no_passages_but_a_graph() -> None:
    assert graph_task().passages == ()
    with pytest.raises(ValidationError, match="passages or a graph"):
        graph_task(graph=None, data_kind="text")
    with pytest.raises(ValidationError, match="only they, carry a graph"):
        graph_task(data_kind="text")
    with pytest.raises(ValidationError, match="no passages"):
        graph_task(question_type="fact")
    ranking = graph(
        template="named_ranking",
        shape="ranking",
        order="desc",
        items=(company("A"), company("B")),
    )
    assert graph_task(question_type="ranking", graph=ranking).computed is None


def test_graph_answer_shape_validators() -> None:
    with pytest.raises(ValidationError, match="ranking, and only ranking"):
        graph(shape="ranking", items=(company("A"), company("B")))
    with pytest.raises(ValidationError, match="ranking, and only ranking"):
        graph(order="desc")
    with pytest.raises(ValidationError, match="company items with values"):
        graph(shape="ranking", order="asc", items=(company("A"), company("B", None)))
    with pytest.raises(ValidationError, match="series, and only series"):
        graph(shape="series", items=(company("A"), company("B")))
    amounts = tuple(
        AnswerItem(kind="amount", label=v, value=v, period=f"FY{y}", rows=(0,))
        for v, y in (("1", 2023), ("2", 2024))
    )
    assert graph(shape="series", change="100", items=amounts).change == "100"
    with pytest.raises(ValidationError, match="exactly one non-hop"):
        graph(items=(company("A"), company("B")))
    hop = AnswerItem(kind="auditor", label="EY", hop=True, rows=(0,))
    assert graph(items=(hop, company("A"))).answers == (company("A"),)
    with pytest.raises(ValidationError, match="non-hop item"):
        graph(items=(hop,))
    with pytest.raises(ValidationError, match="rows within"):
        graph(items=(company("A", row=1),))
    with pytest.raises(ValidationError, match="rows within"):
        graph(items=(AnswerItem(kind="auditor", label="EY"),))
    with pytest.raises(ValidationError, match="distractors carry no rows"):
        graph(distractors=(company("B"),))
    value_row = GraphRow(table="metric_values", key={"cik": APPLE.cik})
    period = AnswerItem(kind="period", label="FY2023", value="FY2023", rows=(1, 0))
    with pytest.raises(ValidationError, match="member's row"):
        graph(items=(period,), rows=(ROW, value_row))
    assert graph(items=(period,), rows=(value_row, ROW)).shape == "value"


def _question(**changes: Any) -> EvalQuestion:
    fields: dict[str, Any] = {
        "id": "q1",
        "task_id": "g0001",
        "source": "graph",
        "question_en": "Who audits Apple?",
        "question_vi": "Ai kiểm toán Apple?",
        "reference_answer": "Ernst & Young LLP.",
        "answerable": True,
        "question_type": "relation",
        "data_kind": "graph",
        "persona": "equity analyst",
        "mention_style": "name",
        "evidence_groups": (),
        "expected": ExpectedFilters(ciks=(APPLE.cik,)),
        "graph": graph(),
    }
    return EvalQuestion(**(fields | changes))


def test_question_answerable_with_graph_only() -> None:
    assert _question().evidence_blocks == frozenset()
    with pytest.raises(ValidationError, match="only they, have evidence"):
        _question(graph=None)
    with pytest.raises(ValidationError, match="source graph"):
        _question(source="passage")


def test_graph_field_omitted_at_none() -> None:
    task = graph_task()
    assert '"graph":' in jsonl_line(task)
    plain = _question(graph=None, answerable=False, source="passage")
    assert '"graph":' not in jsonl_line(plain)
    assert EvalTask.model_validate_json(jsonl_line(task)) == task
