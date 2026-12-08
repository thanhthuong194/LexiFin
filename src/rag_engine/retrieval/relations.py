"""Company relations from the Neo4j graph (GraphRAG layer 2) as passages.

When a question asks how named companies relate to others (customers,
suppliers, officers…) and a graph store is given, fixed Cypher templates
(`TEMPLATES`, parameters only, no model-written Cypher) read the layer-2
edges; each (relation kind, company) becomes one passage listing the
counterparties with first/last seen, filings and confidence, citing each
edge's best chunk. Passages go after metric passages and before text ones.
Node and relationship model: `src/rag_engine/graph/neo4j_store.py`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from src.rag_engine.retrieval.expand import Passage

if TYPE_CHECKING:
    from neo4j import Driver

RELATIONS: Mapping[str, str] = {
    "customers_of": "Customers of a named company",
    "suppliers_of": "Suppliers of a named company",
    "competitors_of": "Competitors of a named company",
    "shared_suppliers": "Suppliers two named companies share",
    "acquisitions_of": "Acquisitions and divestitures of a named company",
    "officers_directors_of": "Officers and directors of a named company",
    "people_at_both": "People who are officers or directors at two named companies",
    "related_parties_of": "Related parties of a named company",
    "guarantees_of": "Guarantees a named company gives or receives",
    "investments_of": "Investments of or in a named company",
    "exposed_to_risk": "Companies exposed to a risk code (optionally in an "
    "industry or among named companies)",
}
PAIRS = frozenset({"shared_suppliers", "people_at_both"})
MAX_ROWS = 60
HEADER = "subject | relation | object | first seen | last seen | filings | confidence"
_SIC = re.compile(r"\d{2,4}")

# Relationship types and the condition saying the named company `{x}` is on
# the asked side of edge `{r}`; layer-2 edges only (`layer = 2`).
_CUSTOMERS = (
    "CUSTOMER_OF|SUPPLIER_OF",
    (
        "((type({r}) = 'CUSTOMER_OF' AND endNode({r}) = {x})"
        " OR (type({r}) = 'SUPPLIER_OF' AND startNode({r}) = {x}))"
    ),
)
_SUPPLIERS = (
    "CUSTOMER_OF|SUPPLIER_OF",
    (
        "((type({r}) = 'SUPPLIER_OF' AND endNode({r}) = {x})"
        " OR (type({r}) = 'CUSTOMER_OF' AND startNode({r}) = {x}))"
    ),
)
_OFFICERS = ("OFFICER_OF|DIRECTOR_OF", "endNode({r}) = {x}")
_SINGLE: Mapping[str, tuple[str, str]] = {
    "customers_of": _CUSTOMERS,
    "suppliers_of": _SUPPLIERS,
    "competitors_of": ("COMPETES_WITH", "true"),
    "acquisitions_of": ("ACQUIRED|DIVESTED", "startNode({r}) = {x}"),
    "officers_directors_of": _OFFICERS,
    "related_parties_of": ("RELATED_PARTY_OF", "true"),
    "guarantees_of": ("GUARANTEES", "true"),
    "investments_of": ("INVESTS_IN", "true"),
}
_FIELDS = """startNode({r}).name AS subject_name, type({r}) AS relation,
  endNode({r}).name AS object_name, toString({r}.first_seen) AS first_seen,
  toString({r}.last_seen) AS last_seen, {r}.filings AS filings,
  {r}.confidence AS confidence, {r}.best_chunk_id AS best_chunk_id"""
_ORDER = "ORDER BY confidence DESC, filings DESC, last_seen DESC LIMIT $limit"


def _single(types: str, condition: str) -> str:
    return f"""MATCH (x:Entity {{id: $company_id}})-[r:{types}]-(c)
WHERE r.layer = 2 AND {condition.format(r="r", x="x")}
RETURN {_FIELDS.format(r="r")}
{_ORDER}"""


def _pair(types: str, condition: str) -> str:
    """Counterparties on the asked side of both companies: one row per edge."""

    return f"""MATCH (x:Entity {{id: $company_id}}), (y:Entity {{id: $other_id}})
MATCH (x)-[r:{types}]-(c)-[q:{types}]-(y)
WHERE r.layer = 2 AND q.layer = 2
  AND {condition.format(r="r", x="x")} AND {condition.format(r="q", x="y")}
UNWIND [r, q] AS e
RETURN {_FIELDS.format(r="e")}
{_ORDER}"""


TEMPLATES: Mapping[str, str] = {
    **{name: _single(*shape) for name, shape in _SINGLE.items()},
    "shared_suppliers": _pair(*_SUPPLIERS),
    "people_at_both": _pair(*_OFFICERS),
    "exposed_to_risk": f"""MATCH (x:Company)-[r:EXPOSED_TO]->(k:RiskCategory)
WHERE r.layer = 2 AND k.name IN $risk_codes
  AND (size($company_ids) = 0 OR x.id IN $company_ids)
  AND (size($sic_codes) = 0 OR any(s IN $sic_codes WHERE x.sic STARTS WITH s))
RETURN {_FIELDS.format(r="r")}
{_ORDER}""",
    "risk_codes": "MATCH (k:RiskCategory) RETURN DISTINCT k.name AS code ORDER BY code",
}


class GraphStore(Protocol):
    def run(self, template: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Rows of the named template (`TEMPLATES`) run with `params`."""
        ...


class Neo4jGraph:
    """`GraphStore` reading a Neo4j database (read transactions only)."""

    def __init__(self, driver: Driver, database: str | None = None) -> None:
        self._driver = driver
        self._database = database

    def run(self, template: str, params: Mapping[str, Any]) -> list[dict[str, Any]]:
        with self._driver.session(database=self._database) as session:
            return session.execute_read(
                lambda tx: [r.data() for r in tx.run(TEMPLATES[template], dict(params))]
            )


@dataclass(frozen=True)
class GraphVocabulary:
    """What the query model may ask a configured graph for."""

    risk_codes: tuple[str, ...] = ()


@dataclass(frozen=True)
class RelationRequest:
    relations: tuple[str, ...]  # ids from RELATIONS, in question order
    companies: tuple[tuple[str, str], ...]  # (cik, company_name), resolved
    risk_codes: tuple[str, ...] = ()
    sic_codes: tuple[str, ...] = ()  # SIC prefixes (2-4 digits)


def risk_codes(store: GraphStore) -> tuple[str, ...]:
    """Risk taxonomy codes of the graph's `RiskCategory` nodes."""

    return tuple(str(r["code"]) for r in store.run("risk_codes", {}) if r["code"])


def sic_codes(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(v.strip() for v in values if _SIC.fullmatch(v.strip())))


def _node_id(cik: str) -> str:
    return f"cik:{cik}"


def _line(row: Mapping[str, Any]) -> str:
    confidence = row["confidence"]
    return " | ".join(
        [
            str(row["subject_name"]),
            str(row["relation"]),
            str(row["object_name"]),
            str(row["first_seen"]),
            str(row["last_seen"]),
            str(row["filings"]),
            f"{confidence:.2f}" if confidence is not None else "",
        ]
    )


def _passage(
    name: str, cik: str, kind: str, rows: Sequence[Mapping[str, Any]]
) -> Passage:
    text = "\n".join([HEADER, *(_line(r) for r in rows)])
    chunks = tuple(
        dict.fromkeys(r["best_chunk_id"] for r in rows if r["best_chunk_id"])
    )
    return Passage(
        rank=0,
        score=0.0,
        chunk_ids=chunks,
        hit_chunk_ids=(),
        context=f"{name} | graph: {kind}",
        text=text,
        tokens=len(text) // 4,
        corpus="graph",
        company_name=name,
        cik=cik,
        form="graph",
        document_type="Relation graph",
        fiscal_year=None,
        fiscal_period=None,
        filing_date="",
        section_title=f"{RELATIONS[kind]}, from 10-K/10-Q/8-K text",
        sec_url="",
    )


def _calls(
    request: RelationRequest, kind: str, notes: list[str]
) -> list[tuple[str, str, dict[str, Any]]]:
    """(company name, cik, params) of each template call of one kind."""

    companies = request.companies
    if kind == "exposed_to_risk":
        if not request.risk_codes:
            notes.append("exposed_to_risk: no known risk code asked")
            return []
        names = " and ".join(n for _, n in companies) or "companies"
        params: dict[str, Any] = {
            "risk_codes": list(request.risk_codes),
            "company_ids": [_node_id(c) for c, _ in companies],
            "sic_codes": list(request.sic_codes),
        }
        return [(names, companies[0][0] if len(companies) == 1 else "", params)]
    if kind in PAIRS:
        if len(companies) < 2:
            notes.append(f"{kind}: needs two companies")
            return []
        (x, x_name), (y, y_name) = companies[:2]
        pair = {"company_id": _node_id(x), "other_id": _node_id(y)}
        return [(f"{x_name} and {y_name}", "", pair)]
    if not companies:
        notes.append(f"{kind}: no company resolved")
    return [(n, c, {"company_id": _node_id(c)}) for c, n in companies]


def passages(
    store: GraphStore, request: RelationRequest
) -> tuple[list[Passage], list[str]]:
    """One passage per (relation kind, company or pair) with edges, each
    keeping at most its share of `MAX_ROWS`, and notes (truncation, empty)."""

    notes: list[str] = []
    calls = [
        (kind, call)
        for kind in request.relations
        for call in _calls(request, kind, notes)
    ]
    share = max(1, MAX_ROWS // max(1, len(calls)))
    found = []
    for kind, (name, cik, params) in calls:
        # One row more than the share tells whether lines were cut.
        rows = store.run(kind, params | {"limit": share + 1})
        if len(rows) > share:
            notes.append(f"{name}: graph {kind} lines cut to {share}")
            rows = rows[:share]
        if rows:
            found.append(_passage(name, cik, kind, rows))
        else:
            notes.append(f"{name}: no graph {kind} edges")
    return found, notes
