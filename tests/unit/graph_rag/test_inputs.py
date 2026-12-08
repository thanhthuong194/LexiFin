from __future__ import annotations

from datetime import date
from typing import Any

from src.data_pipeline.transforms.graph_rag.inputs import text_units
from src.data_pipeline.transforms.graph_rag.schema import load_schema


def _row(chunk: str, filing: str, day: int, **overrides: Any) -> dict[str, Any]:
    row = {
        "chunk_id": chunk,
        "filing_id": filing,
        "cik": "0000000001",
        "company_name": "Acme Corp",
        "form": "10-K",
        "filing_date": date(2025, 1, day),
        "fiscal_year": 2024,
        "fiscal_period": "FY",
        "section_topic": "risk_factors",
        "section_title": "Item 1A. Risk Factors",
        "chunk_kind": "text",
        "text": "We depend on a few suppliers.",
    }
    return row | overrides


def test_repeated_text_is_one_unit_with_every_chunk() -> None:
    rows = [
        _row("q:1", "q", 20, form="10-Q"),
        _row("k:1", "k", 5),
        _row("k:2", "k", 5),
    ]
    [unit] = text_units(rows, load_schema())
    # Context from the earliest filing; every carrier kept for citation.
    assert unit.form == "10-K"
    assert unit.chunk_ids == ["q:1", "k:1", "k:2"]
    assert unit.filing_ids == ["q", "k"]


def test_same_text_of_two_filers_stays_apart() -> None:
    rows = [_row("a:1", "a", 1), _row("b:1", "b", 1, cik="0000000002")]
    assert len(text_units(rows, load_schema())) == 2


def test_filtered_sections_need_a_keyword() -> None:
    rows = [
        _row("n:1", "k", 1, section_topic="financial_statements"),
        _row(
            "n:2",
            "k",
            1,
            section_topic="financial_statements",
            text="Transactions with related parties were $5 million.",
        ),
        _row("t:1", "k", 1, chunk_kind="table"),
        _row("o:1", "k", 1, section_topic="controls"),
    ]
    assert [u.chunk_ids for u in text_units(rows, load_schema())] == [["n:2"]]
