"""Neo4j serving copy of the GraphRAG Gold tables (spec §6).

Rebuilt from Gold by `scripts/graph_rag/load_neo4j.py`: idempotent `UNWIND`
+ `MERGE` by ID in batches, so a reload converges instead of duplicating.

Model: every node has label `Entity` and a unique `id`, plus its type label.
- Companies (`graph_rag.companies`): `Company`, id `cik:<10 digits>` (the
  layer-2 entity ID of a registrant, so both layers meet on one node);
  `cik`, `name`, `sic`, `sic_description`, `state_of_incorporation`,
  `is_universe`.
- Layer-1 members (`graph_rag.members`): their `label` (`Segment`,
  `Customer`, `Geography`…), id `member_id`; `name` (display name),
  `member_label`, `axis`, `vocabulary`, `role`, `owner_cik`, `local_names`.
- Layer-2 entities (`graph_rag.entities`): their `node_type`, id
  `entity_id`; a `cik:`, member or `geo:` ID lands on the node above
  (`name`/`cik` kept when already set).
Relationships carry `layer` (part of the `MERGE` key, so a layer-1 and a
layer-2 `ACQUIRED` between the same nodes stay two edges): layer 1 type
`company_members.edge` with `first_period_end`, `last_period_end`,
`filings`; layer 2 type `edges.relation` with `first_seen`, `last_seen`,
`filings`, `texts`, `confidence`, `best_claim_id`, `best_chunk_id`,
`qualifiers_json`. Labels and types are checked identifiers formatted into
the template; every value is a parameter.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv
from neo4j import Driver, GraphDatabase

from src.data_pipeline.storage.iceberg import open_gold_catalog_read_only, scan_batches

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
BATCH = 5_000
_IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_]*")

CONSTRAINTS = (
    "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE",
    "CREATE INDEX company_cik IF NOT EXISTS FOR (n:Company) ON (n.cik)",
    "CREATE INDEX risk_category_name IF NOT EXISTS FOR (n:RiskCategory) ON (n.name)",
)
CLEAR = "MATCH (n:Entity) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS"
COMPANIES = """UNWIND $rows AS row
MERGE (n:Entity {id: row.id})
SET n:Company, n.cik = row.cik, n.name = row.company_name, n.sic = row.sic,
  n.sic_description = row.sic_description,
  n.state_of_incorporation = row.state_of_incorporation,
  n.is_universe = row.is_universe
RETURN count(*) AS n"""
MEMBERS = """UNWIND $rows AS row
MERGE (n:Entity {{id: row.member_id}})
SET n:`{label}`, n.name = row.display_name, n.member_label = row.label,
  n.axis = row.axis, n.vocabulary = row.vocabulary, n.role = row.role,
  n.owner_cik = row.cik, n.local_names = row.local_names
RETURN count(*) AS n"""
COMPANY_MEMBERS = """UNWIND $rows AS row
MATCH (c:Entity {{id: row.company_id}})
MATCH (m:Entity {{id: row.member_id}})
MERGE (c)-[r:`{type}` {{layer: 1}}]->(m)
SET r.first_period_end = row.first_period_end,
  r.last_period_end = row.last_period_end, r.filings = row.filings
RETURN count(*) AS n"""
ENTITIES = """UNWIND $rows AS row
MERGE (n:Entity {{id: row.entity_id}})
SET n:`{label}`, n.name = coalesce(n.name, row.name),
  n.cik = coalesce(n.cik, row.cik)
RETURN count(*) AS n"""
EDGES = """UNWIND $rows AS row
MATCH (s:Entity {{id: row.subject_id}})
MATCH (o:Entity {{id: row.object_id}})
MERGE (s)-[r:`{type}` {{layer: 2}}]->(o)
SET r.first_seen = row.first_seen, r.last_seen = row.last_seen,
  r.filings = row.filings, r.texts = row.texts, r.confidence = row.confidence,
  r.best_claim_id = row.best_claim_id, r.best_chunk_id = row.best_chunk_id,
  r.qualifiers_json = row.qualifiers_json
RETURN count(*) AS n"""


class Session(Protocol):
    def run(self, query: str, parameters: dict[str, Any] | None = None) -> Any:
        """A `neo4j.Result` (auto-commit transaction)."""
        ...


def connect(
    uri: str | None = None, user: str | None = None, password: str | None = None
) -> Driver:
    """A driver for `uri`, `user`, `password`, each defaulting to
    `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` (repository `.env` loaded;
    variables already set win). Checks connectivity."""

    load_dotenv(REPOSITORY_ROOT / ".env", override=False)
    uri = uri or os.environ.get("NEO4J_URI")
    user = user or os.environ.get("NEO4J_USER")
    password = password or os.environ.get("NEO4J_PASSWORD")
    if not uri:
        raise ValueError("no Neo4j URI: pass one or set NEO4J_URI in .env")
    if not user or not password:
        raise ValueError("NEO4J_USER and NEO4J_PASSWORD must be set in .env")
    driver = GraphDatabase.driver(uri, auth=(user, password))
    driver.verify_connectivity()
    return driver


def company_node_id(cik: str) -> str:
    return f"cik:{cik}"


def _identifier(value: str) -> str:
    if not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"not a Neo4j label or relationship type: {value!r}")
    return value


def _count(session: Session, query: str, rows: list[dict[str, Any]]) -> int:
    record = session.run(query, {"rows": rows}).single()
    return int(record["n"]) if record is not None else 0


def ensure_constraints(session: Session) -> None:
    for statement in CONSTRAINTS:
        session.run(statement).consume()


def clear(session: Session) -> None:
    """Delete every `Entity` node and its relationships (before a reload of
    Gold rebuilt from scratch, so removed rows do not linger)."""

    session.run(CLEAR).consume()


def _batches(rows: Iterable[dict[str, Any]]) -> Iterator[list[dict[str, Any]]]:
    batch: list[dict[str, Any]] = []
    for row in rows:
        batch.append(row)
        if len(batch) == BATCH:
            yield batch
            batch = []
    if batch:
        yield batch


def _grouped(
    session: Session,
    rows: Iterable[dict[str, Any]],
    key: str,
    template: str,
    slot: str,
) -> int:
    """Rows sent in batches of one `key` value each, formatted into `slot`."""

    total = 0
    for batch in _batches(rows):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in batch:
            groups[row[key]].append(row)
        for value, group in groups.items():
            query = template.format(**{slot: _identifier(value)})
            total += _count(session, query, group)
    return total


def load_companies(session: Session, rows: Iterable[dict[str, Any]]) -> int:
    total = 0
    for batch in _batches(rows):
        rows_with_id = [r | {"id": company_node_id(r["cik"])} for r in batch]
        total += _count(session, COMPANIES, rows_with_id)
    return total


def load_members(session: Session, rows: Iterable[dict[str, Any]]) -> int:
    return _grouped(session, rows, "label", MEMBERS, "label")


def load_company_members(session: Session, rows: Iterable[dict[str, Any]]) -> int:
    with_ids = (r | {"company_id": company_node_id(r["cik"])} for r in rows)
    return _grouped(session, with_ids, "edge", COMPANY_MEMBERS, "type")


def load_entities(session: Session, rows: Iterable[dict[str, Any]]) -> int:
    return _grouped(session, rows, "node_type", ENTITIES, "label")


def load_edges(session: Session, rows: Iterable[dict[str, Any]]) -> int:
    """Edges merged; an edge whose subject or object node is missing is not."""

    return _grouped(session, rows, "relation", EDGES, "type")


Loader = Callable[[Session, Iterable[dict[str, Any]]], int]
# Gold table, columns read, loader; in load order (nodes before the edges
# that match them, companies before layer-2 entities that keep their names).
LOADS: Sequence[tuple[str, tuple[str, ...], Loader]] = (
    (
        "companies",
        (
            "cik",
            "company_name",
            "sic",
            "sic_description",
            "state_of_incorporation",
            "is_universe",
        ),
        load_companies,
    ),
    (
        "members",
        (
            "member_id",
            "cik",
            "label",
            "axis",
            "vocabulary",
            "display_name",
            "role",
            "local_names",
        ),
        load_members,
    ),
    (
        "company_members",
        ("cik", "member_id", "edge", "first_period_end", "last_period_end", "filings"),
        load_company_members,
    ),
    ("entities", ("entity_id", "node_type", "name", "cik"), load_entities),
    (
        "edges",
        (
            "subject_id",
            "relation",
            "object_id",
            "first_seen",
            "last_seen",
            "filings",
            "texts",
            "confidence",
            "best_claim_id",
            "best_chunk_id",
            "qualifiers_json",
        ),
        load_edges,
    ),
)


@dataclass
class LoadSummary:
    rows: dict[str, int] = field(default_factory=dict)  # table -> rows merged
    skipped: list[str] = field(default_factory=list)  # tables not in Gold


def load_gold(
    session: Session, gold_dir: Path, *, replace: bool = False
) -> LoadSummary:
    """Load every `graph_rag` table of `LOADS` that exists in Gold; the
    others (layer 2 not built yet) are listed in `skipped`."""

    summary = LoadSummary()
    ensure_constraints(session)
    if replace:
        clear(session)
    with open_gold_catalog_read_only(gold_dir) as catalog:
        for name, columns, loader in LOADS:
            identifier = f"graph_rag.{name}"
            if not catalog.table_exists(identifier):
                summary.skipped.append(identifier)
                continue
            table = catalog.load_table(identifier)
            rows = (
                row
                for batch in scan_batches(table, columns, batch_size=BATCH)
                for row in batch.to_pylist()
            )
            summary.rows[name] = loader(session, rows)
    return summary
