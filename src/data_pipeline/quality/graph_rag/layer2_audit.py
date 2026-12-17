"""Audit of the layer-2 rows, plus a coverage report (spec §5).

FAIL: duplicate keys; a relation or OTHER quote that is not in its text; a
relation claim or edge outside its relation's domain/range; an edge whose
best claim is not a relation claim of that relation. Rows are dicts
(`pyarrow.Table.to_pylist()`).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any

from src.data_pipeline.quality.native_rag.audit import AuditReport
from src.data_pipeline.storage.graph_rag.tables import LAYER2_TABLES
from src.data_pipeline.transforms.graph_rag.schema import Layer2Schema
from src.data_pipeline.transforms.graph_rag.validation import quote_in_text

Row = Mapping[str, Any]
TextLookup = Callable[[str], str | None]  # text_sha256 -> unit text


def _check_keys(tables: Mapping[str, Sequence[Row]], report: AuditReport) -> None:
    for table in LAYER2_TABLES:
        counts = Counter(tuple(row[k] for k in table.key) for row in tables[table.name])
        duplicates = [str(key) for key, n in counts.items() if n > 1]
        report.add(
            f"keys_unique.{table.name}", duplicates, f"key ({', '.join(table.key)})"
        )


def _check_quotes(
    claims: Sequence[Row],
    text_of: TextLookup,
    report: AuditReport,
    scope: Collection[str] | None,
) -> None:
    bad = []
    for claim in claims:
        if claim["verdict"] not in ("relation", "other") or not claim["quote"]:
            continue
        if scope is not None and claim["text_sha256"] not in scope:
            continue
        text = text_of(claim["text_sha256"])
        if text is None or not quote_in_text(claim["quote"], text):
            bad.append(claim["claim_id"])
    report.add(
        "claims.quote_in_text", bad, f"{len(bad)} quotes missing from their text"
    )


def _fits(
    schema: Layer2Schema, relation: str, subject: str | None, object_: str | None
) -> bool:
    return any(
        r.admits(subject, object_) for r in schema.relations if r.name == relation
    )


def _check_domain_range(
    tables: Mapping[str, Sequence[Row]], schema: Layer2Schema, report: AuditReport
) -> None:
    bad = [
        claim["claim_id"]
        for claim in tables["claims"]
        if claim["verdict"] == "relation"
        and not _fits(
            schema, claim["relation"], claim["subject_type"], claim["object_type"]
        )
    ]
    types = {row["entity_id"]: row["node_type"] for row in tables["entities"]}
    bad += [
        f"{e['subject_id']} {e['relation']} {e['object_id']}"
        for e in tables["edges"]
        if not _fits(
            schema, e["relation"], types.get(e["subject_id"]), types.get(e["object_id"])
        )
    ]
    report.add("domain_range", bad, f"{len(bad)} claims or edges outside domain/range")


def _check_edge_claims(
    tables: Mapping[str, Sequence[Row]], report: AuditReport
) -> None:
    relations = {
        claim["claim_id"]: claim["relation"]
        for claim in tables["claims"]
        if claim["verdict"] == "relation"
    }
    bad = [
        f"{e['subject_id']} {e['relation']} {e['object_id']}"
        for e in tables["edges"]
        if relations.get(e["best_claim_id"]) != e["relation"]
    ]
    report.add("edges.have_claim", bad, f"{len(bad)} edges without a supporting claim")


def audit_layer2(
    tables: Mapping[str, Sequence[Row]],
    schema: Layer2Schema,
    text_of: TextLookup,
    *,
    quote_scope: Collection[str] | None = None,
) -> AuditReport:
    """Check the four layer-2 tables, keyed by table name (`claims`, ...).
    `quote_scope`: text hashes whose quotes are checked (None = every claim)."""

    report = AuditReport()
    _check_keys(tables, report)
    _check_quotes(tables["claims"], text_of, report, quote_scope)
    _check_domain_range(tables, schema, report)
    _check_edge_claims(tables, report)
    return report


def _markdown_table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def coverage_markdown(claims: Sequence[Row]) -> str:
    """Claims per relation and section, OTHER share, rejects by reason."""

    verdicts = Counter(claim["verdict"] for claim in claims)
    per_relation = Counter(
        (claim["relation"], claim["section_topic"])
        for claim in claims
        if claim["verdict"] == "relation"
    )
    rejects = Counter(
        claim["reject_reason"] for claim in claims if claim["reject_reason"] is not None
    )
    answered = verdicts["relation"] + verdicts["other"]
    other_share = verdicts["other"] / answered if answered else 0.0
    parts = [
        "# GraphRAG layer 2: coverage",
        _markdown_table(("verdict", "claims"), sorted(verdicts.items())),
        f"OTHER share of relation + OTHER verdicts: {other_share:.1%} ({verdicts['other']}/{answered})",
        "## Relation claims by section",
        _markdown_table(
            ("relation", "section", "claims"),
            [(r, s, n) for (r, s), n in sorted(per_relation.items())],
        ),
        "## Rejects by reason",
        _markdown_table(("reason", "claims"), rejects.most_common()),
    ]
    return "\n\n".join(parts) + "\n"
