from __future__ import annotations

from typing import Any

from src.data_pipeline.quality.graph_rag.layer2_audit import (
    audit_layer2,
    coverage_markdown,
)
from src.data_pipeline.quality.native_rag.audit import AuditReport
from src.data_pipeline.transforms.graph_rag.schema import load_schema

TEXT = "Our largest customer, Walmart Inc., accounted for 12% of revenue."
NVDA = "cik:0001045810"
WMT = "cik:0000104169"


def _claim(claim_id: str, **extra: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "claim_id": claim_id,
        "text_sha256": "t1",
        "verdict": "relation",
        "relation": "CUSTOMER_OF",
        "subject_type": "Company",
        "object_type": "Company",
        "quote": "Walmart  Inc., accounted for 12%",
        "reject_reason": None,
        "section_topic": "business",
    }
    return row | extra


def _tables() -> dict[str, list[dict[str, Any]]]:
    return {
        "claims": [
            _claim("c1"),
            _claim("c2", verdict="other", relation=None, quote="largest customer"),
            _claim("c3", verdict="rejected", quote="not there", reject_reason="quote"),
            _claim("c4", verdict="none", relation=None, quote=None),
        ],
        "entities": [
            {"entity_id": NVDA, "node_type": "Company"},
            {"entity_id": WMT, "node_type": "Company"},
        ],
        "entity_aliases": [{"entity_id": WMT, "alias": "Walmart Inc."}],
        "edges": [
            {
                "subject_id": WMT,
                "relation": "CUSTOMER_OF",
                "object_id": NVDA,
                "best_claim_id": "c1",
            }
        ],
    }


def _failed(tables: dict[str, list[dict[str, Any]]]) -> set[str]:
    report = audit_layer2(tables, load_schema(), {"t1": TEXT}.get)
    return {check.name for check in report.checks if check.status == "FAIL"}


def test_clean_rows_pass() -> None:
    assert _failed(_tables()) == set()


def test_each_check_fails() -> None:
    tables = _tables()
    tables["entity_aliases"] *= 2
    tables["claims"].append(_claim("c5", quote="Costco"))
    tables["claims"].append(_claim("c6", relation="OFFICER_OF"))
    tables["edges"].append(
        {
            "subject_id": NVDA,
            "relation": "OFFERS",
            "object_id": WMT,
            "best_claim_id": "c9",
        }
    )
    assert _failed(tables) == {
        "keys_unique.entity_aliases",
        "claims.quote_in_text",
        "domain_range",
        "edges.have_claim",
    }


def test_coverage_report() -> None:
    report = coverage_markdown(_tables()["claims"])

    assert "| CUSTOMER_OF | business | 1 |" in report
    assert "OTHER share of relation + OTHER verdicts: 50.0% (1/2)" in report
    assert "| quote | 1 |" in report


def test_report_text_lists_checks_samples_and_status() -> None:
    report = AuditReport()
    report.add("keys", [], "0 duplicates")
    report.add("orphans", ["a", "b"], "2 orphans", warn=True)
    assert report.text().splitlines() == [
        "PASS keys: 0 duplicates",
        "WARN orphans: 2 orphans",
        "       a",
        "       b",
        "audit: WARN",
    ]
