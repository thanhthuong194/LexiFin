from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from src.rag_engine.retrieval.relations import (
    HEADER,
    MAX_ROWS,
    RELATIONS,
    TEMPLATES,
    RelationRequest,
    passages,
    risk_codes,
    sic_codes,
)

pytestmark = pytest.mark.unit

ACME = ("0000000001", "Acme")
BOLT = ("0000000002", "Bolt")


def edge(
    subject: str, relation: str, obj: str, chunk: str = "c1", confidence: float = 0.9
) -> dict[str, Any]:
    return {
        "subject_name": subject,
        "relation": relation,
        "object_name": obj,
        "first_seen": "2023-01-31",
        "last_seen": "2025-01-31",
        "filings": 3,
        "confidence": confidence,
        "best_chunk_id": chunk,
    }


class FakeStore:
    def __init__(self, rows: Mapping[str, list[dict[str, Any]]]) -> None:
        self.rows = rows
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def run(self, template: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        assert template in TEMPLATES
        self.calls.append((template, dict(params)))
        return self.rows.get(template, [])[: params.get("limit")]


def test_every_kind_has_a_template() -> None:
    assert set(RELATIONS) <= set(TEMPLATES)
    for name in RELATIONS:
        assert "$limit" in TEMPLATES[name] and "layer = 2" in TEMPLATES[name]


def test_suppliers_passage_cites_best_chunks() -> None:
    store = FakeStore(
        {
            "suppliers_of": [
                edge("Bolt", "SUPPLIER_OF", "Acme", "c1"),
                edge("Acme", "CUSTOMER_OF", "Volt", "c2", 0.75),
                edge("Zap", "SUPPLIER_OF", "Acme", "c1"),
            ]
        }
    )
    found, notes = passages(store, RelationRequest(("suppliers_of",), (ACME,)))
    assert store.calls == [
        ("suppliers_of", {"company_id": f"cik:{ACME[0]}", "limit": MAX_ROWS + 1})
    ]
    (passage,) = found
    assert passage.corpus == "graph" and passage.cik == ACME[0]
    assert passage.chunk_ids == ("c1", "c2") and passage.hit_chunk_ids == ()
    assert passage.context == "Acme | graph: suppliers_of"
    assert passage.text.splitlines() == [
        HEADER,
        "Bolt | SUPPLIER_OF | Acme | 2023-01-31 | 2025-01-31 | 3 | 0.90",
        "Acme | CUSTOMER_OF | Volt | 2023-01-31 | 2025-01-31 | 3 | 0.75",
        "Zap | SUPPLIER_OF | Acme | 2023-01-31 | 2025-01-31 | 3 | 0.90",
    ]
    assert notes == []


def test_pairs_need_two_companies_and_lines_are_shared() -> None:
    store = FakeStore({"customers_of": [edge("X", "CUSTOMER_OF", "Acme")] * 40})
    request = RelationRequest(
        ("customers_of", "people_at_both"), (ACME, BOLT), sic_codes=("3674",)
    )
    found, notes = passages(store, request)
    # Three calls (two companies, one pair) share MAX_ROWS.
    share = MAX_ROWS // 3
    assert [c[1] for c in store.calls] == [
        {"company_id": f"cik:{ACME[0]}", "limit": share + 1},
        {"company_id": f"cik:{BOLT[0]}", "limit": share + 1},
        {
            "company_id": f"cik:{ACME[0]}",
            "other_id": f"cik:{BOLT[0]}",
            "limit": share + 1,
        },
    ]
    assert len(found) == 2 and all(len(p.text.splitlines()) == share + 1 for p in found)
    assert notes == [
        f"Acme: graph customers_of lines cut to {share}",
        f"Bolt: graph customers_of lines cut to {share}",
        "Acme and Bolt: no graph people_at_both edges",
    ]
    _, notes = passages(store, RelationRequest(("shared_suppliers",), (ACME,)))
    assert notes == ["shared_suppliers: needs two companies"]


def test_exposed_to_risk_filters_by_codes_companies_and_sic() -> None:
    store = FakeStore({"exposed_to_risk": [edge("Acme", "EXPOSED_TO", "ops.supply")]})
    request = RelationRequest(
        ("exposed_to_risk",), (), risk_codes=("ops.supply",), sic_codes=("367",)
    )
    (passage,), _ = passages(store, request)
    assert store.calls[0][1] == {
        "risk_codes": ["ops.supply"],
        "company_ids": [],
        "sic_codes": ["367"],
        "limit": MAX_ROWS + 1,
    }
    assert passage.company_name == "companies" and passage.cik == ""
    _, notes = passages(store, RelationRequest(("exposed_to_risk",), (ACME,)))
    assert notes == ["exposed_to_risk: no known risk code asked"]


def test_risk_and_sic_codes() -> None:
    store = FakeStore({"risk_codes": [{"code": "a.b"}, {"code": None}]})
    assert risk_codes(store) == ("a.b",)
    assert sic_codes(["3674", " 60 ", "36a", "1", "3674"]) == ("3674", "60")
