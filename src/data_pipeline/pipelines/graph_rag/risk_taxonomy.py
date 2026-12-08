"""Draft of the layer-2 risk taxonomy (spec §3.2), for user review.

Risk statements (first sentence of each distinct risk-factor text, the bold
heading in most filings) are sampled per company, embedded and clustered;
`chat.extract` names each cluster from its most central statements, inside
fixed SASB-style groups. Clusters given the same code merge. The output is a
TOML draft plus a review file with examples; the user edits it into
`config/graph_rag_risk_taxonomy.toml`.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import pyarrow.compute as pc
from pydantic import BaseModel, Field

from src.data_pipeline.storage.iceberg import open_gold_catalog_read_only, scan_batches
from src.data_pipeline.transforms.native_rag.sentences import split_sentences
from src.llm import ChatModel, ChatOptions, LLMError, Message, generate_structured
from src.utils.logger import get_logger

logger = get_logger(__name__)

RISK_TOPICS = ("risk_factors", "cybersecurity")
MIN_CHARS, MAX_CHARS = 40, 400
EXAMPLES_PER_CLUSTER = 8
Vectors = npt.NDArray[np.float32]

Group = Literal[
    "macro",
    "geopolitical",
    "competition",
    "operations",
    "technology",
    "cybersecurity_privacy",
    "legal_regulatory",
    "financial",
    "human_capital",
    "environment_climate",
    "reputation",
    "governance_stock",
    "industry_specific",
]
GROUPS: dict[str, str] = {
    "macro": "economic conditions, inflation, interest rates, currency",
    "geopolitical": "trade, tariffs, sanctions, war, political instability",
    "competition": "competitors, pricing pressure, market share, disruption",
    "operations": "supply chain, manufacturing, business interruption, key partners",
    "technology": "IT systems, product innovation, AI, intellectual property",
    "cybersecurity_privacy": "cyberattacks, data breaches, privacy and data protection",
    "legal_regulatory": "laws, regulation, litigation, investigations, compliance",
    "financial": "liquidity, debt, credit, capital, tax, accounting, impairments",
    "human_capital": "key personnel, labor, talent",
    "environment_climate": "climate change, environmental rules, natural disasters, pandemics",
    "reputation": "brand, reputation, ESG expectations",
    "governance_stock": "stock price, ownership, anti-takeover, dividends",
    "industry_specific": "risks specific to one industry (health care, banking, energy, ...)",
}


class ClusterName(BaseModel):
    is_risk: bool = Field(description="False when the statements are not risks")
    group: Group
    code: str = Field(
        description="<group>.<snake_case_name>, e.g. operations.supply_chain"
    )
    title: str
    definition: str = Field(description="One sentence")


_PROMPT = """You name one cluster of risk-factor headings from SEC 10-K/10-Q filings.
Pick the group, then a short snake_case code `<group>.<name>` general enough to \
apply across companies (not company-specific), a title and a one-sentence \
definition. Set is_risk false when the statements are not risks (boilerplate, \
introductions, forward-looking statement notices).

Groups:
{groups}"""


@dataclass
class TaxonomyCode:
    code: str
    group: str
    title: str
    definition: str
    statements: int = 0
    examples: list[str] = field(default_factory=list)


def risk_statement(text: str) -> str | None:
    """The first sentence of a risk text, when it reads like a heading."""

    first = split_sentences(text.strip())[0].strip() if text.strip() else ""
    if first.startswith(("•", "-", "(")) or not MIN_CHARS <= len(first) <= MAX_CHARS:
        return None
    return re.sub(r"\s+", " ", first)


def read_statements(gold_dir: Path, per_company: int, seed: int) -> list[str]:
    """Distinct risk statements, at most `per_company` per filer (seeded pick)."""

    wanted = (pc.field("chunk_kind") == "text") & pc.field("section_topic").isin(
        list(RISK_TOPICS)
    )
    by_company: dict[str, set[str]] = defaultdict(set)
    with open_gold_catalog_read_only(gold_dir) as catalog:
        table = catalog.load_table("native_rag.chunks")
        for batch in scan_batches(
            table, ["cik", "chunk_kind", "section_topic", "text"]
        ):
            for row in batch.filter(wanted).select(["cik", "text"]).to_pylist():
                statement = risk_statement(row["text"])
                if statement is not None:
                    by_company[row["cik"]].add(statement)
    return sample_statements(by_company, per_company, seed)


def sample_statements(
    by_company: dict[str, set[str]], per_company: int, seed: int
) -> list[str]:
    def rank(text: str) -> str:
        return hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()

    picked: set[str] = set()
    for cik in sorted(by_company):
        picked.update(sorted(by_company[cik], key=rank)[:per_company])
    return sorted(picked, key=rank)


def cluster(vectors: Vectors, clusters: int) -> npt.NDArray[np.int64]:
    """Cluster labels (average-linkage cosine) for `clusters` groups."""

    from sklearn.cluster import AgglomerativeClustering  # type: ignore[import-untyped]

    model = AgglomerativeClustering(
        n_clusters=clusters, metric="cosine", linkage="average"
    )
    return np.asarray(model.fit_predict(vectors), dtype=np.int64)


def central(statements: Sequence[str], vectors: Vectors, size: int) -> list[str]:
    """The statements closest to the cluster's mean direction."""

    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    centre = unit.mean(axis=0)
    order = np.argsort(-(unit @ centre))
    return [statements[i] for i in order[:size]]


def name_clusters(
    chat: ChatModel,
    groups: Iterable[tuple[list[str], int]],
) -> tuple[list[TaxonomyCode], list[list[str]]]:
    """Codes named from (central examples, cluster size); same code merges.

    Returns the codes and the example lists of clusters the model judged not
    risks (for the review file).
    """

    system = _PROMPT.format(groups="\n".join(f"- {k}: {v}" for k, v in GROUPS.items()))
    codes: dict[str, TaxonomyCode] = {}
    dropped: list[list[str]] = []
    for examples, size in groups:
        try:
            name, _ = generate_structured(
                chat,
                [Message.user("\n".join(f"- {e}" for e in examples))],
                ClusterName,
                ChatOptions(system=system),
            )
        except LLMError as error:
            logger.warning("graph_rag_risk_cluster_unnamed", error=str(error))
            dropped.append(examples)
            continue
        if not name.is_risk:
            dropped.append(examples)
            continue
        code = _code(name)
        entry = codes.setdefault(
            code, TaxonomyCode(code, name.group, name.title, name.definition)
        )
        entry.statements += size
        entry.examples.extend(examples[: 3 - min(3, len(entry.examples))])
    return sorted(codes.values(), key=lambda c: c.code), dropped


def _code(name: ClusterName) -> str:
    tail = name.code.split(".", 1)[-1]
    return f"{name.group}." + re.sub(r"[^a-z0-9]+", "_", tail.lower()).strip("_")


def draft(
    statements: Sequence[str],
    embed: Callable[[Sequence[str]], list[list[float]]],
    chat: ChatModel,
    clusters: int,
) -> tuple[list[TaxonomyCode], list[list[str]]]:
    vectors = np.asarray(embed(statements), dtype=np.float32)
    labels = cluster(vectors, min(clusters, len(statements)))
    groups = []
    for label in sorted(set(labels.tolist())):
        index = np.flatnonzero(labels == label)
        members = [statements[i] for i in index]
        groups.append(
            (central(members, vectors[index], EXAMPLES_PER_CLUSTER), len(index))
        )
    return name_clusters(chat, groups)


def write_draft(
    out_dir: Path, codes: Sequence[TaxonomyCode], dropped: Sequence[Sequence[str]]
) -> None:
    """`risk_taxonomy_draft.toml` and `risk_taxonomy_review.md` under out_dir."""

    out_dir.mkdir(parents=True, exist_ok=True)
    toml = [
        "# Draft risk taxonomy: review, then copy to config/graph_rag_risk_taxonomy.toml",
        "",
    ]
    for code in codes:
        toml += [
            "[[codes]]",
            f"code = {json.dumps(code.code)}",
            f"group = {json.dumps(code.group)}",
            f"title = {json.dumps(code.title)}",
            f"definition = {json.dumps(code.definition)}",
            "",
        ]
    (out_dir / "risk_taxonomy_draft.toml").write_text("\n".join(toml), encoding="utf-8")
    review = [f"# Risk taxonomy draft: {len(codes)} codes", ""]
    for code in codes:
        review.append(f"## {code.code} ({code.statements} statements)")
        review.append(f"{code.title}: {code.definition}")
        review += [f"- {e}" for e in code.examples]
        review.append("")
    review.append(f"## Not risks ({len(dropped)} clusters)")
    review += [f"- {examples[0]}" for examples in dropped if examples]
    (out_dir / "risk_taxonomy_review.md").write_text(
        "\n".join(review) + "\n", encoding="utf-8"
    )
