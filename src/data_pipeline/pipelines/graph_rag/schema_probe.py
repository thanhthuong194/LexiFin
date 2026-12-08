"""Schema test (layer-2 spec §3.1): open extraction on a stratified sample.

The model lists every relation a text states in its own words (no schema),
then a second call maps each one to a schema relation, `OTHER` or
`NOT_A_RELATION`. The `OTHER` share tests the derived schema on voluntary
text; `OTHER` phrases are clustered so missing types show up; a sample is
written for two annotators, whose agreement is Cohen's kappa.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, create_model

from src.data_pipeline.transforms.graph_rag.inputs import TextUnit
from src.data_pipeline.transforms.graph_rag.schema import Layer2Schema
from src.data_pipeline.transforms.graph_rag.validation import quote_in_text
from src.llm import (
    ChatModel,
    ChatOptions,
    EmbeddingModel,
    LLMError,
    Message,
    generate_structured,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)

OTHER = "OTHER"
NOT_A_RELATION = "NOT_A_RELATION"
LAYER_1 = "LAYER_1"  # already structured in layer 1 (spec §3.1, premise 2)


class OpenRelation(BaseModel):
    subject: str
    subject_type: str
    relation: str = Field(description="The relation in a few words of your own")
    object: str
    object_type: str
    quote: str = Field(description="The exact sentence or clause stating it")


class OpenRelations(BaseModel):
    relations: list[OpenRelation]


_EXTRACT_PROMPT = """You read one passage of an SEC filing by {company} ({form}, \
filed {filing_date}, section "{section}"). "We", "our" and "the Company" mean {company}.

List every relationship the passage states between {company} or another named \
entity and a different identifiable entity (company, government body, person, \
product, place, agreement, lawsuit, or a risk the company faces). Describe each \
relation in a few words of your own; do not use any predefined list. Copy the \
quote exactly from the passage. Skip generic statements that name no entity. \
Return an empty list when the passage states none."""

_MAP_PROMPT = """Map each numbered relation to one schema relation, {layer1} when \
it is already structured in layer 1, {other} when it is a real relation between \
identifiable entities that nothing covers, or {none} when it is not a relation \
between identifiable entities (an amount, an event or a generic group).

A schema relation counts in either direction: "Alphabet owns DeepMind" is \
DeepMind SUBSIDIARY_OF Alphabet, "X joined Apple as CFO" is OFFICER_OF.

Layer 1 already holds: the auditor, stock exchange listings, state of \
incorporation and business address, reportable segments and the products, \
regions and segments of XBRL facts, SEC filings and their exhibits, and \
financial amounts.

Schema relations:
{definitions}"""


@dataclass
class ProbeRow:
    cik: str
    text_sha256: str
    section_topic: str
    form: str
    subject: str
    relation: str
    object: str
    quote: str
    quote_valid: bool
    label: str


def sample_units(units: Sequence[TextUnit], size: int, seed: int) -> list[TextUnit]:
    """About `size` units stratified by section, form and filer.

    Each stratum gets a share proportional to the square root of its size
    (small sections still appear), at least one unit; units inside a stratum
    are picked by a seeded hash, so the sample is stable.
    """

    strata: dict[tuple[str, str, str], list[TextUnit]] = defaultdict(list)
    for unit in units:
        strata[(unit.section_topic, unit.form, unit.cik)].append(unit)
    weights = {key: len(group) ** 0.5 for key, group in strata.items()}
    total = sum(weights.values())
    picked: list[TextUnit] = []
    for key, group in sorted(strata.items()):
        share = max(1, round(size * weights[key] / total))
        group.sort(
            key=lambda u: hashlib.sha256(f"{seed}:{u.text_sha256}".encode()).hexdigest()
        )
        picked.extend(group[:share])
    return picked


def _mapping_model(schema: Layer2Schema) -> type[BaseModel]:
    names = tuple(r.name for r in schema.relations) + (OTHER, LAYER_1, NOT_A_RELATION)
    label = create_model("Label", index=(int, ...), relation=(Literal[names], ...))
    return create_model("Labels", labels=(list[label], ...))  # type: ignore[valid-type]


def _definitions(schema: Layer2Schema) -> str:
    return "\n".join(
        f"- {r.name} ({'/'.join(r.subject)} -> {'/'.join(r.object)}): {r.definition}"
        for r in schema.relations
    )


def probe_unit(chat: ChatModel, schema: Layer2Schema, unit: TextUnit) -> list[ProbeRow]:
    """Open relations of one text, each mapped to a schema label."""

    system = _EXTRACT_PROMPT.format(
        company=unit.company_name,
        form=unit.form,
        filing_date=unit.filing_date,
        section=unit.section_title,
    )
    found, _ = generate_structured(
        chat, [Message.user(unit.text)], OpenRelations, ChatOptions(system=system)
    )
    if not found.relations:
        return []
    numbered = "\n".join(
        f'{i}. {r.subject} | {r.relation} | {r.object} -- "{r.quote}"'
        for i, r in enumerate(found.relations)
    )
    mapped, _ = generate_structured(
        chat,
        [Message.user(numbered)],
        _mapping_model(schema),
        ChatOptions(
            system=_MAP_PROMPT.format(
                other=OTHER,
                layer1=LAYER_1,
                none=NOT_A_RELATION,
                definitions=_definitions(schema),
            )
        ),
    )
    labels = {item.index: item.relation for item in mapped.labels}  # type: ignore[attr-defined]
    return [
        ProbeRow(
            cik=unit.cik,
            text_sha256=unit.text_sha256,
            section_topic=unit.section_topic,
            form=unit.form,
            subject=r.subject,
            relation=r.relation,
            object=r.object,
            quote=r.quote,
            quote_valid=quote_in_text(r.quote, unit.text),
            label=labels.get(i, NOT_A_RELATION),
        )
        for i, r in enumerate(found.relations)
    ]


def probe(
    chat: ChatModel, schema: Layer2Schema, units: Sequence[TextUnit], concurrency: int
) -> tuple[list[ProbeRow], list[str]]:
    """Probe rows of every unit; units whose calls fail are listed, not fatal."""

    def one(unit: TextUnit) -> tuple[TextUnit, list[ProbeRow] | None]:
        try:
            return unit, probe_unit(chat, schema, unit)
        except LLMError as error:
            logger.warning(
                "graph_rag_probe_unit_failed",
                text_sha256=unit.text_sha256,
                error=str(error),
            )
            return unit, None

    rows: list[ProbeRow] = []
    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for unit, result in pool.map(one, units):
            if result is None:
                failed.append(unit.text_sha256)
            else:
                rows.extend(result)
    return rows, failed


def cluster_phrases(
    phrases: Sequence[str],
    embed: Callable[[Sequence[str]], list[list[float]]],
    threshold: float,
) -> list[list[str]]:
    """Phrases grouped by cosine distance (average linkage), largest groups first."""

    if len(phrases) < 2:
        return [list(phrases)] if phrases else []
    from sklearn.cluster import AgglomerativeClustering  # type: ignore[import-untyped]

    model = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=threshold,
    )
    labels = model.fit_predict(embed(phrases))
    groups: dict[int, list[str]] = defaultdict(list)
    for phrase, label in zip(phrases, labels, strict=True):
        groups[int(label)].append(phrase)
    return sorted(groups.values(), key=len, reverse=True)


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> float:
    """Agreement of two annotators beyond chance."""

    if len(first) != len(second) or not first:
        raise ValueError("two label lists of the same non-zero length")
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    counts_a, counts_b = Counter(first), Counter(second)
    expected = sum(counts_a[k] * counts_b[k] for k in counts_a) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


@dataclass
class ProbeResult:
    units: Sequence[TextUnit]
    rows: Sequence[ProbeRow]
    failed: Sequence[str]
    clusters: Sequence[Sequence[str]]


def write_outputs(
    out_dir: Path, result: ProbeResult, *, annotation_size: int, seed: int
) -> dict[str, Any]:
    """`rows.jsonl`, `annotation.csv` (blank columns for two annotators), `report.md`."""

    rows, failed, units, clusters = (
        result.rows,
        result.failed,
        result.units,
        result.clusters,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "rows.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")
    relations = [r for r in rows if r.label not in (NOT_A_RELATION, LAYER_1)]
    sample = random.Random(seed).sample(relations, min(annotation_size, len(relations)))
    with (out_dir / "annotation.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "id",
                "subject",
                "relation",
                "object",
                "quote",
                "model_label",
                "user_label",
                "agent_label",
            ]
        )
        for i, row in enumerate(sample):
            writer.writerow(
                [i, row.subject, row.relation, row.object, row.quote, row.label, "", ""]
            )
    labels = Counter(r.label for r in rows)
    summary = {
        "units": len(units),
        "failed_units": len(failed),
        "relations": len(rows),
        "quote_valid": round(sum(r.quote_valid for r in rows) / len(rows), 3)
        if rows
        else None,
        "other_share": round(labels[OTHER] / len(relations), 3) if relations else None,
        "labels": dict(labels.most_common()),
    }
    lines = [
        "# Layer 2 schema test",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
    ]
    lines += ["## OTHER clusters (largest first)", ""]
    for group in clusters[:30]:
        lines.append(f"- {len(group)}: " + "; ".join(sorted(set(group))[:8]))
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def other_phrases(rows: Sequence[ProbeRow]) -> list[str]:
    return [r.relation for r in rows if r.label == OTHER]


def embed_with(
    embedder: EmbeddingModel,
) -> Callable[[Sequence[str]], list[list[float]]]:
    return lambda texts: embedder.embed_documents(list(texts))
