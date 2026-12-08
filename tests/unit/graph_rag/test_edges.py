from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from src.data_pipeline.transforms.graph_rag.edges import build_edges, claim_support
from src.data_pipeline.transforms.graph_rag.schema import load_schema

TSMC = "ent:company:tsmc"
NVDA = "cik:0001045810"
AMD = "cik:0000002488"


def _claim(claim_id: str, text: str, filed: date, **extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "claim_id": claim_id,
        "cik": NVDA.removeprefix("cik:"),
        "text_sha256": text,
        "verdict": "relation",
        "relation": "SUPPLIER_OF",
        "subject_text": "TSMC",
        "subject_type": "Company",
        "subject_entity_id": None,
        "object_text": "we",
        "object_type": "Company",
        "object_entity_id": NVDA,
        "qualifiers_json": "{}",
        "screen_score": None,
        "llm_called": True,
        "verified": None,
        "reject_reason": None,
        "chunk_ids": [f"{claim_id}-chunk", f"{claim_id}-chunk2"],
        "filing_ids": [f"filing-{filed.year}"],
        "filing_date": filed,
    }
    return row | extra


MAPPING = {TSMC: TSMC, NVDA: NVDA, AMD: AMD}


def test_claim_support_rule() -> None:
    day = date(2025, 1, 1)
    assert claim_support(_claim("a", "t", day, verified=True)) == 0.9
    assert claim_support(_claim("a", "t", day, verified=False)) == 0.0
    assert claim_support(_claim("a", "t", day)) == 0.7
    assert claim_support(_claim("a", "t", day, llm_called=False)) == 0.9
    assert (
        claim_support(_claim("a", "t", day, llm_called=False, screen_score=0.95)) == 0.7
    )
    assert (
        claim_support(_claim("a", "t", day, llm_called=False, screen_score=0.5)) == 0.5
    )
    assert claim_support(_claim("a", "t", day, verdict="other")) == 0.0


def test_one_edge_aggregates_claims() -> None:
    claims = [
        _claim("c1", "text1", date(2023, 2, 1), verified=True),
        _claim("c2", "text1", date(2024, 2, 1)),  # same text: counts once
        _claim("c3", "text2", date(2025, 2, 1), qualifiers_json='{"what": "wafers"}'),
        _claim("c4", "text3", date(2026, 2, 1), verified=False),
        _claim("c5", "text4", date(2026, 3, 1), verdict="rejected", reject_reason="x"),
    ]
    [edge] = build_edges(claims, MAPPING, schema=load_schema())

    assert (edge["subject_id"], edge["relation"], edge["object_id"]) == (
        TSMC,
        "SUPPLIER_OF",
        NVDA,
    )
    assert (edge["first_seen"], edge["last_seen"]) == (
        date(2023, 2, 1),
        date(2025, 2, 1),
    )
    assert (edge["filings"], edge["texts"]) == (3, 2)
    assert edge["confidence"] == pytest.approx(1 - 0.1 * 0.3)
    assert (edge["best_claim_id"], edge["best_chunk_id"]) == ("c1", "c1-chunk")
    assert edge["qualifiers_json"] == '{"what": "wafers"}'


def test_symmetric_relation_stored_once_and_self_loops_dropped() -> None:
    day = date(2025, 1, 1)
    competes = {"relation": "COMPETES_WITH", "subject_type": "Company"}
    claims = [
        _claim(
            "c1", "t1", day, subject_entity_id=NVDA, object_entity_id=AMD, **competes
        ),
        _claim(
            "c2", "t2", day, subject_entity_id=AMD, object_entity_id=NVDA, **competes
        ),
        _claim(
            "c3", "t3", day, subject_entity_id=NVDA, object_entity_id=NVDA, **competes
        ),
    ]
    [edge] = build_edges(claims, MAPPING, schema=load_schema())

    assert (edge["subject_id"], edge["object_id"]) == (AMD, NVDA)
    assert edge["texts"] == 2
