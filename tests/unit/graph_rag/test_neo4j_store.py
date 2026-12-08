from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

from src.data_pipeline.contracts.graph_rag.layer1 import (
    COMPANIES_SCHEMA,
    COMPANY_MEMBERS_SCHEMA,
    MEMBERS_SCHEMA,
)
from src.data_pipeline.contracts.graph_rag.layer2 import EDGES_SCHEMA, ENTITIES_SCHEMA
from src.data_pipeline.storage.graph_rag.layer1 import LAYER1_TABLES
from src.data_pipeline.storage.graph_rag.layer2 import LAYER2_REBUILT
from src.data_pipeline.storage.iceberg import open_gold_catalog
from src.rag_engine.graph import neo4j_store
from src.rag_engine.graph.neo4j_store import (
    CLEAR,
    CONSTRAINTS,
    load_company_members,
    load_edges,
    load_entities,
    load_gold,
)

pytestmark = pytest.mark.unit

ACME, BOLT = "0000000001", "0000000002"


class _Result:
    def __init__(self, count: int) -> None:
        self.count = count

    def single(self) -> dict[str, int]:
        return {"n": self.count}

    def consume(self) -> None:
        return None


class FakeSession:
    """Records every statement; a batch "merges" all its rows."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def run(self, query: str, parameters: dict[str, Any] | None = None) -> _Result:
        self.calls.append((query, parameters or {}))
        return _Result(len((parameters or {}).get("rows", [])))

    def queries(self, needle: str) -> list[tuple[str, dict[str, Any]]]:
        return [(q, p) for q, p in self.calls if needle in q]


def company(cik: str, name: str) -> dict[str, Any]:
    return {
        "cik": cik,
        "company_name": name,
        "sic": "3674",
        "sic_description": "Semiconductors",
        "state_of_incorporation": "DE",
        "is_universe": True,
        "fiscal_year_end_month": 12,
        "fiscal_year_offset": 0,
    }


def member(member_id: str, label: str) -> dict[str, Any]:
    return {
        "member_id": member_id,
        "cik": ACME,
        "label": label,
        "axis": "srt:ProductOrServiceAxis",
        "vocabulary": "extension",
        "display_name": member_id.rsplit(":", 1)[1],
        "role": "entity",
        "local_names": ["WidgetMember"],
    }


def edge(subject: str, relation: str, obj: str) -> dict[str, Any]:
    return {
        "subject_id": subject,
        "relation": relation,
        "object_id": obj,
        "first_seen": date(2023, 1, 31),
        "last_seen": date(2025, 1, 31),
        "filings": 3,
        "texts": 2,
        "confidence": 0.9,
        "best_claim_id": "claim",
        "best_chunk_id": "chunk-1",
        "qualifiers_json": "{}",
    }


def _write(
    gold: Path, tables: dict[str, tuple[pa.Schema, list[dict[str, Any]]]]
) -> None:
    specs = {t.name: t.spec for t in (*LAYER1_TABLES, *LAYER2_REBUILT)}
    with open_gold_catalog(gold) as catalog:
        for name, (schema, rows) in tables.items():
            table, _ = specs[name].open(catalog, gold)
            table.append(pa.Table.from_pylist(rows, schema=schema))


def test_entities_and_edges_group_by_label_and_type() -> None:
    session = FakeSession()
    rows: list[dict[str, Any]] = [
        {
            "entity_id": f"cik:{BOLT}",
            "node_type": "Company",
            "name": "Bolt",
            "cik": BOLT,
        },
        {
            "entity_id": "ent:Person:jane",
            "node_type": "Person",
            "name": "Jane",
            "cik": None,
        },
        {
            "entity_id": "ent:Company:x",
            "node_type": "Company",
            "name": "X",
            "cik": None,
        },
    ]
    assert load_entities(session, rows) == 3
    queries = [q for q, _ in session.calls]
    assert "SET n:`Company`" in queries[0] and "SET n:`Person`" in queries[1]
    assert [len(p["rows"]) for _, p in session.calls] == [2, 1]
    # An existing node (a company, a layer-1 member) keeps its name.
    assert "coalesce(n.name, row.name)" in queries[0]

    session = FakeSession()
    load_edges(
        session,
        [
            edge(f"cik:{ACME}", "SUPPLIER_OF", f"cik:{BOLT}"),
            edge(f"cik:{ACME}", "COMPETES_WITH", f"cik:{BOLT}"),
        ],
    )
    (query, params), _ = session.calls
    assert "MERGE (s)-[r:`SUPPLIER_OF` {layer: 2}]->(o)" in query
    assert params["rows"][0]["best_chunk_id"] == "chunk-1"
    assert params["rows"][0]["first_seen"] == date(2023, 1, 31)


def test_layer1_edges_use_company_node_ids() -> None:
    session = FakeSession()
    load_company_members(
        session,
        [
            {
                "cik": ACME,
                "member_id": f"{ACME}:Segment:cloud",
                "edge": "HAS_SEGMENT",
                "first_period_end": date(2023, 12, 31),
                "last_period_end": date(2024, 12, 31),
                "filings": 2,
            }
        ],
    )
    ((query, params),) = session.calls
    assert "MERGE (c)-[r:`HAS_SEGMENT` {layer: 1}]->(m)" in query
    assert params["rows"][0]["company_id"] == f"cik:{ACME}"


def test_bad_identifier_is_refused() -> None:
    with pytest.raises(ValueError, match="relationship type"):
        load_edges(FakeSession(), [edge("a", "CUSTOMER_OF`]->() DETACH DELETE", "b")])


def test_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(neo4j_store, "BATCH", 2)
    session = FakeSession()
    rows: list[dict[str, Any]] = [
        {
            "entity_id": f"ent:Company:{i}",
            "node_type": "Company",
            "name": str(i),
            "cik": None,
        }
        for i in range(5)
    ]
    assert load_entities(session, rows) == 5
    assert [len(p["rows"]) for _, p in session.calls] == [2, 2, 1]


def test_load_gold_loads_existing_tables_and_skips_the_rest(tmp_path: Path) -> None:
    widget = f"{ACME}:Product:widget"
    _write(
        tmp_path,
        {
            "companies": (
                COMPANIES_SCHEMA,
                [company(ACME, "Acme"), company(BOLT, "Bolt")],
            ),
            "members": (MEMBERS_SCHEMA, [member(widget, "Product")]),
            "company_members": (
                COMPANY_MEMBERS_SCHEMA,
                [
                    {
                        "cik": ACME,
                        "member_id": widget,
                        "edge": "SELLS",
                        "first_period_end": date(2023, 12, 31),
                        "last_period_end": date(2024, 12, 31),
                        "filings": 2,
                    }
                ],
            ),
        },
    )
    session = FakeSession()
    summary = load_gold(session, tmp_path, replace=True)
    assert summary.rows == {"companies": 2, "members": 1, "company_members": 1}
    assert summary.skipped == ["graph_rag.entities", "graph_rag.edges"]
    queries = [q for q, _ in session.calls]
    assert queries[: len(CONSTRAINTS) + 1] == [*CONSTRAINTS, CLEAR]
    ((_, companies),) = session.queries("SET n:Company")
    assert [r["id"] for r in companies["rows"]] == [f"cik:{ACME}", f"cik:{BOLT}"]
    assert companies["rows"][0]["sic"] == "3674"
    ((_, members),) = session.queries("SET n:`Product`")
    assert members["rows"][0]["local_names"] == ["WidgetMember"]

    _write(
        tmp_path,
        {
            "entities": (
                ENTITIES_SCHEMA,
                [
                    {
                        "entity_id": f"cik:{BOLT}",
                        "node_type": "Company",
                        "name": "BOLT INC",
                        "cik": BOLT,
                    }
                ],
            ),
            "edges": (
                EDGES_SCHEMA,
                [edge(f"cik:{BOLT}", "CUSTOMER_OF", f"cik:{ACME}")],
            ),
        },
    )
    session = FakeSession()
    summary = load_gold(session, tmp_path)
    assert summary.skipped == [] and summary.rows["edges"] == 1
    assert not session.queries("DETACH DELETE")
    # Companies load before layer-2 entities, which then keep their names.
    order = [q for q, _ in session.calls]
    assert order.index(session.queries("SET n:Company")[0][0]) < order.index(
        session.queries("SET n:`Company`")[0][0]
    )
