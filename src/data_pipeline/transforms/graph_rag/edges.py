"""Edges from resolved relation claims (spec step 7).

One row per (subject, relation, object); a symmetric relation is stored once
with the smaller ID as subject; a claim whose two sides resolve to one
entity gives no edge. Support per claim (`claim_support`):

- refuted by verify (`verified` False), rejected or not a relation: none;
- confirmed by verify: 0.9;
- rule-based (no LLM, no screen score, e.g. signature-page officers): 0.9;
- LLM tier, not verified: 0.7;
- screen tier only: its score, capped at 0.7.

A text's support is its best claim's; `confidence` = 1 - prod(1 - p) over
the distinct texts behind the edge.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from src.data_pipeline.transforms.graph_rag.resolution import (
    Claim,
    is_edge_claim,
    mention_key,
)
from src.data_pipeline.transforms.graph_rag.schema import Layer2Schema, load_schema

VERIFIED_P = 0.9
RULE_P = 0.9
LLM_P = 0.7
SCREEN_P_CAP = 0.7


def claim_support(claim: Claim) -> float:
    """p of one claim (module docstring); 0 when it supports nothing."""

    if not is_edge_claim(claim):
        return 0.0
    if claim.get("verified") is True:
        return VERIFIED_P
    if claim.get("llm_called"):
        return LLM_P
    score = claim.get("screen_score")
    if score is None:
        return RULE_P
    return min(float(score), SCREEN_P_CAP)


def build_edges(
    claims: Iterable[Claim],
    mapping: Mapping[str, str],
    *,
    schema: Layer2Schema | None = None,
) -> list[dict[str, Any]]:
    """EDGES_SCHEMA rows from the claims and the key -> entity_id mapping."""

    symmetric = {r.name for r in (schema or load_schema()).relations if r.symmetric}
    groups: dict[tuple[str, str, str], list[tuple[float, Claim]]] = defaultdict(list)
    for claim in claims:
        p = claim_support(claim)
        if p <= 0:
            continue
        subject = mapping[mention_key(claim, "subject")]
        object_ = mapping[mention_key(claim, "object")]
        relation = str(claim["relation"])
        if subject == object_:
            continue
        if relation in symmetric and object_ < subject:
            subject, object_ = object_, subject
        groups[subject, relation, object_].append((p, claim))

    rows = []
    for (subject, relation, object_), supported in sorted(groups.items()):
        per_text: dict[str, float] = {}
        for p, claim in supported:
            text = str(claim["text_sha256"])
            per_text[text] = max(per_text.get(text, 0.0), p)
        _, best = max(
            supported, key=lambda pc: (pc[0], pc[1]["filing_date"], pc[1]["claim_id"])
        )
        _, newest = max(
            supported, key=lambda pc: (pc[1]["filing_date"], pc[0], pc[1]["claim_id"])
        )
        dates = [claim["filing_date"] for _, claim in supported]
        rows.append(
            {
                "subject_id": subject,
                "relation": relation,
                "object_id": object_,
                "first_seen": min(dates),
                "last_seen": max(dates),
                "filings": len({f for _, c in supported for f in c["filing_ids"]}),
                "texts": len(per_text),
                "confidence": 1 - math.prod(1 - p for p in per_text.values()),
                "best_claim_id": best["claim_id"],
                "best_chunk_id": next(iter(best["chunk_ids"]), None),
                "qualifiers_json": newest["qualifiers_json"],
            }
        )
    return rows
