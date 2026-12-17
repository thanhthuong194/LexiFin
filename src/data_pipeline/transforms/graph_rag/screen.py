"""Screen tier (layer-2 spec §4 step 4): GLiREL scores pairs in a Kaggle
notebook (notebooks/kaggle/graph_rag_screen.ipynb); confident answers skip
the LLM tier.

Export: one row per mention pair (text items are not screened) with the
window text, both mentions' character spans relative to the window and the
allowed relation names. Scores: one row per pair with the best label over
both directions (`reversed` when it reads object -> subject) and its score;
`relation = "none"` when GLiREL returned nothing.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Literal, NamedTuple

import pyarrow as pa
import pyarrow.parquet as pq

from src.data_pipeline.contracts.graph_rag.layer2 import ClaimDraft, Mention, Pair
from src.data_pipeline.transforms.graph_rag.inputs import TextUnit
from src.data_pipeline.transforms.graph_rag.schema import Layer2Schema, Screen

NONE = "none"
Route = Literal["drop", "keep", "llm"]

EXPORT_SCHEMA = pa.schema(
    [
        pa.field("pair_id", pa.string(), nullable=False),
        pa.field("window", pa.string(), nullable=False),
        pa.field("subject_text", pa.string(), nullable=False),
        pa.field("subject_start", pa.int32(), nullable=False),
        pa.field("subject_end", pa.int32(), nullable=False),
        pa.field("object_text", pa.string(), nullable=False),
        pa.field("object_start", pa.int32(), nullable=False),
        pa.field("object_end", pa.int32(), nullable=False),
        pa.field("allowed", pa.list_(pa.string()), nullable=False),
    ]
)


class ScreenScore(NamedTuple):
    relation: str  # a relation name or "none"
    score: float
    reversed: bool = False


def _span(mention: Mention, start: int, end: int) -> tuple[int, int]:
    if not start <= mention.start < mention.end <= end:
        raise ValueError(f"mention {mention.mention_id} outside window {start}:{end}")
    return mention.start - start, mention.end - start


def screenable(pair: Pair) -> bool:
    """A mention pair with both spans in the text: the screen model scores it.
    Text items and pairs with the implicit filer go to the LLM tier unscored."""

    return (
        pair.item == "pair"
        and pair.object is not None
        and bool(pair.subject.text)
        and bool(pair.object.text)
    )


def unscored(pairs: Iterable[Pair], scores: Mapping[str, ScreenScore]) -> list[str]:
    """IDs of screenable pairs without a score (route() would send them to the
    LLM tier, so scores from an older export would spend LLM calls)."""

    return [p.pair_id for p in pairs if screenable(p) and p.pair_id not in scores]


def export_pairs(
    units_by_key: Mapping[tuple[str, str], TextUnit],
    pairs: Iterable[Pair],
    path: Path,
) -> int:
    """Write the mention pairs to Parquet for the notebook; returns the row count.

    Pairs with the implicit filer (no span in the text) are left out: the
    screen model needs both spans, so they go to the LLM tier unscored."""

    rows: dict[str, list[object]] = {name: [] for name in EXPORT_SCHEMA.names}
    for pair in pairs:
        if not screenable(pair) or pair.object is None:
            continue
        text = units_by_key[(pair.cik, pair.text_sha256)].text
        start, end = pair.window
        subject = _span(pair.subject, start, end)
        obj = _span(pair.object, start, end)
        values = (
            pair.pair_id,
            text[start:end],
            pair.subject.text,
            *subject,
            pair.object.text,
            *obj,
            list(pair.allowed),
        )
        for name, value in zip(EXPORT_SCHEMA.names, values, strict=True):
            rows[name].append(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows, schema=EXPORT_SCHEMA), path)
    return len(rows["pair_id"])


def read_scores(path: Path) -> dict[str, ScreenScore]:
    """pair_id -> best label and score, as written by the notebook."""

    table = pq.read_table(path, columns=["pair_id", "relation", "score", "reversed"])
    return {
        row["pair_id"]: ScreenScore(
            row["relation"], float(row["score"]), bool(row["reversed"])
        )
        for row in table.to_pylist()
    }


def route(
    scores: Mapping[str, ScreenScore],
    pair: Pair,
    thresholds: Screen,
    *,
    schema: Layer2Schema,
    unit_text: str,
) -> tuple[Route, ClaimDraft | None]:
    """Drop (draft `none`), keep (draft with the relation, the window as quote)
    or send to the LLM tier (no draft). Unscored pairs, text items, relations
    needing a qualifier and swaps outside domain/range go to the LLM."""

    score = scores.get(pair.pair_id)
    if score is None or pair.item != "pair" or pair.object is None:
        return "llm", None
    if score.relation == NONE or score.score < thresholds.drop_below:
        return "drop", ClaimDraft(
            pair_id=pair.pair_id,
            verdict="none",
            screen_relation=score.relation,
            screen_score=score.score,
        )
    if score.score < thresholds.keep_above or score.relation not in pair.allowed:
        return "llm", None
    relation = schema.relation(score.relation)
    swapped = score.reversed and not relation.symmetric
    subject, obj = (
        (pair.object, pair.subject) if swapped else (pair.subject, pair.object)
    )
    if relation.qualifiers or not relation.admits(subject.node_type, obj.node_type):
        return "llm", None
    start, end = pair.window
    return "keep", ClaimDraft(
        pair_id=pair.pair_id,
        verdict="relation",
        relation=relation.name,
        quote=unit_text[start:end],
        swapped=swapped,
        screen_relation=score.relation,
        screen_score=score.score,
    )


class Graded(NamedTuple):
    """One screened pair with the LLM tier's verdict on it (calibration)."""

    score: ScreenScore
    llm_relation: str | None  # None: the LLM found no schema relation
    agrees: bool  # same relation, read the same way round


def calibration(
    graded: Iterable[Graded], thresholds: Iterable[float]
) -> list[dict[str, float]]:
    """Per threshold: pairs below it (dropped) and the LLM relations among
    them (lost), pairs at or above it (kept) and the share the LLM agrees with.
    Pick `drop_below` where `lost_share` is small and `keep_above` where
    `kept_agree` is high (spec §4 step 4, phase 3a)."""

    items = list(graded)
    relations = sum(g.llm_relation is not None for g in items)
    rows = []
    for t in thresholds:
        dropped = [g for g in items if g.score.score < t]
        kept = [g for g in items if g.score.score >= t]
        lost = sum(g.llm_relation is not None for g in dropped)
        rows.append(
            {
                "threshold": t,
                "dropped": len(dropped),
                "lost": lost,
                "lost_share": lost / relations if relations else 0.0,
                "kept": len(kept),
                "kept_agree": sum(g.agrees for g in kept) / len(kept) if kept else 1.0,
            }
        )
    return rows
