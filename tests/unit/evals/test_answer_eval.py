from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from src.data_pipeline.storage.bronze import sha256_file
from src.evals.answer_eval import (
    Steps,
    collect,
    compare_answers,
    failed_metrics,
    is_vietnamese,
    rejudge,
    retrieval_split,
    row_metrics,
    stored_passage,
    to_retry,
    write_outputs,
)
from src.evals.answer_judge import Judgment
from src.evals.graph_templates import TEMPLATES, answer_for
from src.evals.retrieval_eval import Groups, load_rows, pending, resume_rows
from src.evals.testset import (
    EvalQuestion,
    ExpectedFilters,
    Language,
    jsonl_line,
    write_jsonl,
)
from src.llm import LLMProviderError
from src.rag_engine.generation.answer import Answer
from src.rag_engine.retrieval.expand import Passage
from src.rag_engine.retrieval.graph_facts import COHORT_HEAD, COHORT_TAIL, LAYER1_CORPUS
from src.rag_engine.retrieval.query import QueryPlan
from src.rag_engine.retrieval.retriever import RetrievalResult
from tests.unit.evals.graph_world import U1, W1, world_directory, world_tables

pytestmark = pytest.mark.unit

GOOGL = "0001652044"
FACT = {
    "fact_id": "f1", "concept": "CostOfRevenue", "value": "33712000000",
    "unit": "iso4217:USD", "decimals": "-6", "period_start": "2024-01-01",
    "period_end": "2024-03-31", "instant": None, "block_id": "b0",
    "cell_id": None, "block_ids": ["b0"],
}  # fmt: skip
CONFIG: dict[str, Any] = {
    "label": "base",
    "languages": ["en", "vi"],
    "today": "2026-11-01",
    "questions": {"path": "q.jsonl", "sha256": "0" * 64, "count": 3},
    "models": {"generator": "fake"},
    "judge": True,
}
MSFT, AAPL = "0000789019", "0000320193"
COMPANIES = [
    {"cik": GOOGL, "name": "Alphabet Inc.", "tickers": ["GOOGL"]},
    {"cik": MSFT, "name": "Microsoft Corp", "tickers": ["MSFT"]},
    {"cik": AAPL, "name": "Apple Inc.", "tickers": ["AAPL"], "former_names": ["Apple Computer"]},
]  # fmt: skip


def make_question(
    qid: str,
    question_type: str = "numeric",
    reference: str = "Cost of revenues was $33,712 million in Q1 2024.",
) -> EvalQuestion:
    answerable = question_type != "unanswerable"
    return EvalQuestion.model_validate(
        {
            "id": qid,
            "task_id": f"t-{qid}",
            "question_en": f"What was it, {qid}?",
            "question_vi": f"Đó là bao nhiêu, {qid}?",
            "reference_answer": reference,
            "answerable": answerable,
            "question_type": question_type,
            "data_kind": "xbrl" if answerable else "none",
            "persona": "analyst",
            "mention_style": "name",
            "evidence_groups": [[{"block_id": "b0", "quote": "x"}]]
            if answerable
            else [],
            "fact": FACT if question_type == "numeric" else None,
            "expected": {"ciks": [GOOGL]},
        }
    )


def make_passage(
    rank: int, chunk: str, text: str = "Cost of revenues 33,712"
) -> Passage:
    return Passage(
        rank=rank, score=1.0, chunk_ids=(chunk,), hit_chunk_ids=(chunk,),
        context="Alphabet 10-Q", text=text, tokens=5, corpus="sec_filings",
        company_name="Alphabet Inc.", cik=GOOGL, form="10-Q", document_type="10-Q",
        fiscal_year=2024, fiscal_period="Q1", filing_date="2024-04-25",
        section_title="Income statement", sec_url="https://example.invalid",
    )  # fmt: skip


def retrieved(
    passages: Sequence[Passage] = (), *, rerank_skipped: bool = False
) -> RetrievalResult:
    plan = QueryPlan("q", "en", ("sec_filings",), {}, source="llm")
    ranking = [
        {"chunk_id": p.hit_chunk_ids[0], "duplicate_chunk_ids": ["dup"]}
        for p in passages
    ]
    return RetrievalResult(
        question="q",
        plan=plan,
        passages=list(passages),
        ranking=ranking,
        companies=[],
        unresolved_companies=[],
        filters={},
        rerank_skipped=rerank_skipped,
    )


def answer(
    text: str, citations: Sequence[int] = (1,), *, refused: bool = False
) -> Answer:
    return Answer(text=text, citations=list(citations), insufficient=refused)


def judgment(verdict: str = "correct", faithful: bool | None = True) -> Judgment:
    return Judgment.model_validate(
        {
            "correctness": verdict,
            "correctness_reason": f"judged {verdict}",
            "faithful": faithful,
            "unsupported": [],
            "faithfulness_reason": None,
        }
    )


class Fakes:
    """Queued retrieval results, answers and judgments; an exception in a
    queue is raised instead."""

    def __init__(
        self,
        results: list[RetrievalResult | Exception],
        answers: list[Answer | Exception],
        judgments: list[Judgment | Exception] | None = None,
    ) -> None:
        self.results, self.answers, self.judgments = results, answers, judgments
        self.judged: list[tuple[str, str, Answer, list[Passage]]] = []

    @staticmethod
    def _next[T](queue: list[T | Exception]) -> T:
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def retrieve(self, _question: str) -> RetrievalResult:
        return self._next(self.results)

    def generate(self, _q: str, _p: Sequence[Passage], _l: Language) -> Answer:
        return self._next(self.answers)

    def judge(
        self, question: str, reference: str, given: Answer, passages: Sequence[Passage]
    ) -> Judgment:
        self.judged.append((question, reference, given, list(passages)))
        assert self.judgments is not None
        return self._next(self.judgments)

    def steps(self) -> Steps:
        judge = self.judge if self.judgments is not None else None
        return Steps(self.retrieve, self.generate, judge, query_model=True)


def run_rows(
    fakes: Fakes,
    pairs: Sequence[tuple[EvalQuestion, Language]],
    path: Path,
    relevance: dict[str, Groups] | None = None,
) -> list[dict[str, Any]]:
    groups = relevance or {q.id: [frozenset({"c1"})] for q, _ in pairs}
    collect(fakes.steps(), pairs, groups, path)
    return load_rows(path)


def test_metrics_of_a_cited_numeric_answer(tmp_path: Path) -> None:
    q = make_question("q1")
    fakes = Fakes(
        [retrieved([make_passage(1, "c9"), make_passage(2, "c1")])] * 2,
        [
            answer("Cost of revenues was $33.7 billion [2].", [2]),
            answer("Giá vốn là 33,7 tỷ USD [1].", [1]),
        ],
    )
    en, vi = run_rows(fakes, [(q, "en"), (q, "vi")], tmp_path / "a.jsonl")
    assert en["metrics"] == {
        "answer.value": 1.0,
        "answer.order": None,
        "answer.refusal": None,
        "answer.false_refusal": 0.0,
        "answer.cited": 1.0,
        "answer.citation_evidence": 1.0,
        "answer.language": 1.0,
    }
    assert en["retrieval"]["groups_found"] == [True]
    assert en["passages"][1]["evidence_groups"] == [0]
    assert en["passages"][0]["duplicate_chunk_ids"] == ["dup"]
    # Cites passage 1, which holds no evidence chunk.
    assert vi["metrics"]["answer.value"] == 1.0
    assert vi["metrics"]["answer.citation_evidence"] == 0.0
    assert failed_metrics(vi["metrics"]) == ["answer.citation_evidence"]


def test_metrics_by_question_kind() -> None:
    passages: list[dict[str, Any]] = [{"evidence_groups": []}]

    def metrics(q: EvalQuestion, given: Answer, language: str = "en") -> dict[str, Any]:
        row = {"language": language, "passages": passages, "answer": given.model_dump()}
        return row_metrics(q, row)

    refusal = answer("The filings do not say.", [], refused=True)
    unanswerable = metrics(
        make_question("u", "unanswerable", "Not in filings."), refusal
    )
    assert unanswerable["answer.refusal"] == 1.0
    assert unanswerable["answer.cited"] is None
    assert unanswerable["answer.value"] is None
    refused = metrics(make_question("q"), refusal)
    assert refused["answer.false_refusal"] == 1.0 and refused["answer.value"] is None
    assert failed_metrics(refused) == ["answer.false_refusal"]
    # Facts in any sign; references stated more precisely.
    outflow = metrics(make_question("q"), answer("Chi phí là (33.712) triệu USD [1]."))
    assert outflow["answer.value"] == 1.0
    rounded = make_question("t3", "table_lookup", "About $33.7 billion remained.")
    assert (
        metrics(rounded, answer("$33,712 million remained [1]."))["answer.value"] == 1.0
    )
    assert (
        metrics(rounded, answer("$33,812 million remained [1]."))["answer.value"] == 0.0
    )
    no_amount = make_question("t", "table_lookup", "Bradford L. Smith (age 64).")
    assert metrics(no_amount, answer("Smith, 64 [1]."))["answer.value"] is None
    lookup = make_question("t2", "table_lookup", "Net income was 56.6% of revenue.")
    assert metrics(lookup, answer("It was 56.6% [1]."))["answer.value"] == 1.0
    # A share count is not the asked value unless the question asks how many.
    price = make_question(
        "t4",
        "table_lookup",
        "It repurchased 3,046 shares at an average price of $53.80.",
    )
    assert metrics(price, answer("The price was $53.80 [1]."))["answer.value"] == 1.0
    assert metrics(price, answer("It bought 3,046 shares [1]."))["answer.value"] == 0.0
    count = EvalQuestion.model_validate(
        price.model_dump() | {"question_en": "How many shares did it buy back?"}
    )
    assert metrics(count, answer("It bought 3,046 shares [1]."))["answer.value"] == 1.0
    # A citation marker is not a stated value.
    assert metrics(lookup, answer("Not stated [56]."))["answer.value"] == 0.0
    wrong_language = metrics(make_question("q"), answer("$33,712 million [1]."), "vi")
    assert wrong_language["answer.language"] == 0.0
    uncited = metrics(make_question("q"), answer("$33,712 million.", []))
    assert uncited["answer.cited"] == 0.0


def test_is_vietnamese() -> None:
    assert is_vietnamese("Doanh thu của Alphabet là 80 tỷ USD.")
    assert not is_vietnamese("Revenue was $80 billion.")
    assert not is_vietnamese(
        "Nestlé reported revenue of CHF 93 billion in its annual report."
    )


def test_errors_and_degraded_rows_are_retried(tmp_path: Path) -> None:
    q1, q2 = make_question("q1"), make_question("q2")
    path = tmp_path / "answers.jsonl"
    fakes = Fakes(
        [
            OSError("qdrant down"),
            retrieved([make_passage(1, "c1")]),
            retrieved([make_passage(1, "c1")]),
            retrieved([make_passage(1, "c1")], rerank_skipped=True),
        ],
        [
            LLMProviderError("generator down"),
            answer("$33,712 million [1]."),
            answer("$33,712 million [1]."),
        ],
        [LLMProviderError("judge down"), judgment()],
    )
    pairs: list[tuple[EvalQuestion, Language]] = [
        (q1, "en"), (q1, "vi"), (q2, "en"), (q2, "vi"),
    ]  # fmt: skip
    failed, no_answer, unjudged, skipped = run_rows(fakes, pairs, path)
    assert failed["error"] == "OSError: qdrant down" and "answer" not in failed
    assert no_answer["degraded"] == ["generation failed"]
    assert no_answer["answer"] is None and no_answer["metrics"] == {}
    assert unjudged["degraded"] == ["judge failed"]
    assert unjudged["judge_error"] == "LLMProviderError: judge down"
    assert unjudged["metrics"]["answer.value"] == 1.0
    assert skipped["degraded"] == ["reranker skipped"]
    assert skipped["judgment"]["correctness"] == "correct"
    kept = resume_rows(path)
    assert kept == [] and pending([q1, q2], ["en", "vi"], kept) == pairs


def test_rejudge_stored_answers(tmp_path: Path) -> None:
    q, q2 = make_question("q1"), make_question("q2")
    source = tmp_path / "source.jsonl"
    rows = run_rows(
        Fakes(
            [
                retrieved([make_passage(1, "c1")]),
                OSError("down"),
                retrieved([make_passage(1, "c1")], rerank_skipped=True),
                retrieved([make_passage(1, "c1")], rerank_skipped=True),
            ],
            [answer("$33,712 million [1].")] * 3,
            [LLMProviderError("judge down"), judgment(), judgment()],
        ),
        [(q, "en"), (q, "vi"), (q2, "en"), (q2, "vi")],
        source,
    )
    fakes = Fakes(
        [], [], [judgment("partial", faithful=False), judgment(), LLMProviderError("x")]
    )
    run_dir = tmp_path / "rejudged"
    run_dir.mkdir()
    rejudge(fakes.judge, [q, q2], rows, run_dir / "answers.jsonl")
    judged, copied, kept_degraded, failed = load_rows(run_dir / "answers.jsonl")
    question, reference, given, passages = fakes.judged[0]
    assert (question, reference) == (q.question_en, q.reference_answer)
    assert given.text == "$33,712 million [1]."
    assert passages == [make_passage(1, "c1")]
    assert judged["degraded"] == [] and judged["judge_error"] is None
    assert judged["metrics"]["judge.partial"] == 1.0
    assert judged["metrics"]["judge.faithful"] == 0.0
    assert copied == rows[1]
    assert kept_degraded["degraded"] == ["reranker skipped"]
    assert failed["degraded"] == ["reranker skipped", "judge failed"]
    # Only judge failures count in a rejudge run.
    rows = [judged, copied, kept_degraded, failed]
    assert [to_retry(r, rejudged=True) for r in rows] == [False, False, False, True]
    assert [to_retry(r) for r in rows] == [False, True, True, True]
    write_outputs(run_dir, CONFIG | {"rejudged_from": "src_run"}, [q, q2])
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "to retry 1" in report and "## Judge errors" in report
    assert (
        "- q2 (vi): ['reranker skipped', 'judge failed'] LLMProviderError: x" in report
    )
    assert stored_passage(json.loads(json.dumps(rows[0]["passages"][0]))) == (
        make_passage(1, "c1")
    )


def test_report_and_scores(tmp_path: Path) -> None:
    numeric = make_question("q1")
    unanswerable = make_question("q2", "unanswerable", "The filings lack it.")
    fakes = Fakes(
        [
            retrieved([make_passage(1, "c1")]),
            retrieved([make_passage(1, "c9")]),
            retrieved([make_passage(1, "c9")]),
        ],
        [
            answer("Cost of revenues was $33,712 million [1]."),
            answer("Chi phí là 30 tỷ USD [1]."),
            answer("The filings do not say.", [], refused=True),
        ],
        [judgment(), judgment("incorrect", faithful=False), judgment(faithful=None)],
    )
    pairs: list[tuple[EvalQuestion, Language]] = [
        (numeric, "en"), (numeric, "vi"), (unanswerable, "en"),
    ]  # fmt: skip
    collect(
        fakes.steps(), pairs, {"q1": [frozenset({"c1"})]}, tmp_path / "answers.jsonl"
    )
    scored = write_outputs(tmp_path, CONFIG, [numeric, unanswerable])
    assert [retrieval_split(s.row) for s in scored] == ["found", "missed", None]
    scores = json.loads((tmp_path / "scores.json").read_text(encoding="utf-8"))
    assert scores["en"]["answer.refusal"] == 1.0
    assert scores["en"]["judge.correct"] == 1.0
    assert scores["vi"]["judge.incorrect"] == 1.0
    assert scores["all"]["answer.value"] == 0.5
    assert scores["by_retrieval"]["en"] == {
        "found": scores["by_retrieval"]["en"]["found"],
        "missed": {},
    }
    assert scores["by_retrieval"]["vi"]["missed"]["answer.value"] == 0.0
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "| answer.value | 1.000 (1) | 0.000 (1) | 0.500 (2) |" in report
    assert "- **q1** (vi, numeric, evidence missed): answer.value" in report
    assert "judge.correct, judge.faithful" in report
    assert "  - answer: Chi phí là 30 tỷ USD [1]." in report
    assert "  - judge: judged incorrect" in report
    assert "q2" not in report.split("## Failing rows")[1]


def computed_question(question_type: str, computed: dict[str, Any]) -> EvalQuestion:
    base = make_question("c", "fact", "Revenue grew 12.3% in fiscal 2024.")
    return EvalQuestion.model_validate(
        base.model_dump()
        | {
            "question_type": question_type,
            "computed": {"operands": [FACT], "unit": None} | computed,
            "companies": COMPANIES,
        }
    )


def test_computed_order_and_false_premise_metrics() -> None:
    passages: list[dict[str, Any]] = [{"evidence_groups": [0]}]

    def metric(q: EvalQuestion, text: str, key: str, asked: str = "Rank them") -> Any:
        row = {
            "language": "en",
            "question": asked,
            "passages": passages,
            "answer": answer(text).model_dump(),
        }
        return row_metrics(q, row)[key]

    growth = computed_question(
        "calc", {"operation": "growth", "value": "12.3456", "unit": "percent"}
    )
    assert metric(growth, "It grew 12.3% [1].", "answer.value") == 1.0
    assert metric(growth, "Tăng 12,35% [1].", "answer.value") == 1.0
    # An answer may round the percent coarser, never wrongly.
    assert metric(growth, "It grew 12% [1].", "answer.value") == 1.0
    assert metric(growth, "It grew 13% [1].", "answer.value") == 0.0
    assert metric(growth, "It grew 12.5% [1].", "answer.value") == 0.0
    assert metric(growth, "It fell 12.3% [1].", "answer.value") == 0.0
    assert metric(growth, "It moved 12.3% [1].", "answer.value") == 0.0
    assert metric(growth, "It grew 12.3% [1].", "answer.order") is None
    ranking = computed_question(
        "ranking", {"operation": "ranking", "value": None, "order": [MSFT, AAPL, GOOGL]}
    )
    first = "MSFT led, then Apple, then Alphabet [1]."
    reverse = "Alphabet, Apple Computer, Microsoft [1]."
    assert metric(ranking, first, "answer.order") == 1.0
    assert metric(ranking, reverse, "answer.order") == 0.0
    assert metric(ranking, reverse, "answer.order", "Which is lowest?") == 1.0
    assert metric(ranking, "Apple, Microsoft, Alphabet [1].", "answer.order") == 0.0
    assert metric(ranking, "Microsoft then Apple [1].", "answer.order") == 0.0
    assert metric(ranking, "MSFT [1].", "answer.value") is None
    computed_premise = computed_question(
        "false_premise", {"operation": "growth", "value": "12.3456", "unit": "percent"}
    )
    assert metric(computed_premise, "It rose 12.3% [1].", "answer.value") == 1.0
    denial_only = "No, it did not fall: 12.3% [1]."
    assert metric(computed_premise, denial_only, "answer.value") == 0.0
    premise = make_question(
        "p", "fact", "Revenue did not fall; it rose to $33,712 million."
    )
    premise = EvalQuestion.model_validate(
        premise.model_dump() | {"question_type": "false_premise", "fact": None}
    )
    assert metric(premise, "No, it rose to $33.7 billion [1].", "answer.value") == 1.0
    assert metric(premise, "It fell to $33.7 billion [1].", "answer.value") == 0.0
    assert metric(premise, "No, it rose to $30 billion [1].", "answer.value") == 0.0
    direction = EvalQuestion.model_validate(
        premise.model_dump() | {"reference_answer": "The CEO did not leave."}
    )
    assert metric(direction, "Không, CEO vẫn tại vị [1].", "answer.value") == 1.0


def test_report_breakdowns_by_type_and_tag(tmp_path: Path) -> None:
    ranking = computed_question(
        "ranking", {"operation": "ranking", "value": None, "order": [MSFT, AAPL, GOOGL]}
    )
    ranking = EvalQuestion.model_validate(
        ranking.model_dump() | {"tags": ["graph"], "split": "dev"}
    )
    fakes = Fakes(
        [retrieved([make_passage(1, "c1")])],
        [answer("Microsoft, Apple, Alphabet [1].")],
        [judgment()],
    )
    collect(
        fakes.steps(),
        [(ranking, "en")],
        {"c": [frozenset({"c1"})]},
        tmp_path / "answers.jsonl",
    )
    write_outputs(tmp_path, CONFIG | {"languages": ["en"], "split": "dev"}, [ranking])
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "| answer.order | 1.000 (1) | 1.000 (1) |" in report
    assert "### question_type" in report and "| ranking | 1 |" in report
    assert "### tag" in report and "| graph | 1 |" in report
    assert "; split dev;" in report


# Graph questions (B §4.2)

GRAPH_TABLES = world_tables()
GRAPH_DIRECTORY = world_directory(GRAPH_TABLES)


def graph_question(qid: str, template: str, **params: str) -> EvalQuestion:
    graph = answer_for(GRAPH_TABLES, GRAPH_DIRECTORY, template, params)
    assert graph is not None
    return EvalQuestion(
        id=qid,
        task_id=f"t-{qid}",
        source="graph",
        question_en=f"Graph question {qid}?",
        question_vi=f"Câu hỏi đồ thị {qid}?",
        reference_answer="See items.",
        answerable=True,
        question_type=TEMPLATES[template].qtype,
        data_kind="graph",
        persona="analyst",
        mention_style="name",
        evidence_groups=(),
        expected=ExpectedFilters(),
        cell={"template": template},
        graph=graph,
    )


COUNTRY_Q = graph_question(
    "g1",
    "companies_in_country",
    cohort="sector:Utilities",
    fiscal_year="2024",
    country="CA",
)


def graph_metrics_of(q: EvalQuestion, text: str) -> dict[str, float | None]:
    row = {
        "language": "en",
        "question": q.question_en,
        "passages": [{"evidence_groups": []}],
        "answer": answer(text).model_dump(),
    }
    return row_metrics(q, row)


def test_graph_row_metrics_per_shape() -> None:
    found = graph_metrics_of(COUNTRY_Q, "Alpha Power and Gamma Energy [1].")
    assert found["answer.item_recall"] == pytest.approx(1 / 3)
    assert found["answer.set_precision"] == 0.5
    assert found["answer.set_f1"] == pytest.approx(0.4)
    assert found["answer.exact"] == 0.0
    assert found["answer.value"] is None and found["answer.order"] is None
    top = graph_question(
        "g2",
        "cohort_top",
        cohort="sector:Utilities",
        fiscal_year="2024",
        metric="revenue",
        k="3",
        order="desc",
    )
    ranked = graph_metrics_of(top, "Zeta Light, Epsilon Grid, Delta Utilities [1].")
    assert ranked["answer.order"] == 1.0 and ranked["answer.exact"] == 1.0
    assert ranked["answer.set_f1"] is None
    swapped = graph_metrics_of(top, "Epsilon Grid, Zeta Light, Delta Utilities [1].")
    assert swapped["answer.order"] == 0.0 and swapped["answer.item_recall"] == 1.0
    auditor = graph_question("g3", "auditor_of", cik=W1, fiscal_year="2024")
    value = graph_metrics_of(auditor, "Deloitte & Touche LLP [1].")
    assert value["answer.exact"] == 1.0 and value["answer.set_precision"] is None
    trend = graph_question(
        "g4", "metric_trend", cik=U1, metric="revenue", fiscal_year="2025"
    )
    series = graph_metrics_of(
        trend, "Revenue rose: $121.0B (FY2023), $133.1B (FY2024), $146.4B (FY2025) [1]."
    )
    assert series["answer.exact"] == 1.0 and series["answer.item_recall"] == 1.0
    refusal = Answer(text="Not stated.", citations=[], insufficient=True)
    row = {"language": "en", "passages": [], "answer": refusal.model_dump()}
    refused = row_metrics(COUNTRY_Q, row)
    assert refused["answer.false_refusal"] == 1.0
    assert "answer.exact" not in refused


def layer1_passage(rank: int, text: str) -> Passage:
    return Passage(
        rank=rank, score=0.0, chunk_ids=(), hit_chunk_ids=("graph",), context="Companies",
        text=text, tokens=5, corpus=LAYER1_CORPUS, company_name="companies", cik="",
        form="XBRL", document_type="XBRL graph", fiscal_year=None,
        fiscal_period=None, filing_date="", section_title="cohort", sec_url="",
    )  # fmt: skip


def test_graph_groups_found_from_coverage(tmp_path: Path) -> None:
    header = " | ".join([*COHORT_HEAD, "geographies: Canada", *COHORT_TAIL])
    line = "Alpha Power (APW) | 4911 | Utilities | Canada [Geography] | FY2024 | –"
    cohort = layer1_passage(2, f"conditions: …\n{header}\n{line}")
    fakes = Fakes(
        [retrieved([make_passage(1, "c1"), cohort])],
        [answer("Alpha Power [2].", [2])],
    )
    (row,) = run_rows(fakes, [(COUNTRY_Q, "en")], tmp_path / "a.jsonl", {})
    assert row["retrieval"]["groups_found"] == [True, False, False]
    assert [p["evidence_groups"] for p in row["passages"]] == [[], [0]]
    assert row["metrics"]["answer.citation_evidence"] == 1.0
    assert retrieval_split(row) == "missed"


def test_graph_report_and_compare(tmp_path: Path) -> None:
    questions = tmp_path / "questions.jsonl"
    numeric = make_question("q1")
    write_jsonl(questions, [jsonl_line(numeric), jsonl_line(COUNTRY_Q)])
    config = CONFIG | {"languages": ["en"]}
    config["questions"] = {
        "path": str(questions),
        "sha256": sha256_file(questions),
        "count": 2,
    }
    texts = ("Alpha Power [1].", "Alpha Power, Beta Electric and Zeta Light [1].")
    for name, text in zip(("a", "b"), texts, strict=True):
        run_dir = tmp_path / name
        run_dir.mkdir()
        (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        fakes = Fakes(
            [retrieved([make_passage(1, "c1")])] * 2,
            [answer("Cost of revenues was $33,712 million [1]."), answer(text)],
        )
        pairs: list[tuple[EvalQuestion, Language]] = [
            (numeric, "en"),
            (COUNTRY_Q, "en"),
        ]
        collect(
            fakes.steps(), pairs, {"q1": [frozenset({"c1"})]}, run_dir / "answers.jsonl"
        )
        write_outputs(run_dir, config, [numeric, COUNTRY_Q])
    report = (tmp_path / "b" / "report.md").read_text(encoding="utf-8")
    assert "| answer.exact | 1.000 (1) | 1.000 (1) |" in report
    assert "### template" in report and "| companies_in_country | 1 |" in report
    plain = tmp_path / "plain"
    plain.mkdir()
    fakes = Fakes(
        [retrieved([make_passage(1, "c1")])], [answer("$33,712 million [1].")]
    )
    collect(
        fakes.steps(),
        [(numeric, "en")],
        {"q1": [frozenset({"c1"})]},
        plain / "answers.jsonl",
    )
    write_outputs(plain, config, [numeric])
    text = (plain / "report.md").read_text(encoding="utf-8")
    assert "answer.exact" not in text and "### template" not in text
    compared = compare_answers([tmp_path / "a", tmp_path / "b"])
    assert "| answer.exact | 0.000 (1) | 1.000 (1); Δ +1.000, p 1.000 |" in compared
    assert "### companies_in_country" in compared and "### aggregation" in compared
    questions.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="changed since"):
        compare_answers([tmp_path / "a", tmp_path / "b"])
