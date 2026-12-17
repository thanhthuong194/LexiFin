from __future__ import annotations

import dataclasses
import json
import re
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.data_pipeline.pipelines.graph_rag.layer2 import (
    MentionCache,
    MentionCacheMismatch,
    unit_mentions,
)
from src.data_pipeline.transforms.graph_rag.gazetteer import Gazetteer, GazetteerEntry
from src.data_pipeline.transforms.graph_rag.inputs import TextUnit, text_sha256
from src.data_pipeline.transforms.graph_rag.mentions import GlinerNer, find_mentions
from src.data_pipeline.transforms.graph_rag.ner_spans import (
    SPANS_SCHEMA,
    NerSpansError,
    PrecomputedNer,
    export_segments,
)

TEXTS = [
    (
        "We sell to Walmart Inc. in Texas. Tim Cook met Jane Doe in Paris. "
        "The Apple Watch ships from Taiwan. Jane Doe joined in May."
    ),
    "Our supplier Foxconn builds the iPhone in China. Sales grew.",
    "Our supplier Foxconn builds the iPhone in China. Sales grew.",  # duplicate
]
CAPITALIZED = re.compile(r"[A-Z][a-z]+(?: [A-Z][a-z]+)*")
GAZETTEER = Gazetteer([GazetteerEntry("Walmart Inc.", "cik:0000104169", "Company")])


class FakeGliner:
    """GLiNER stand-in: every capitalized run is an organization, its score
    from the text so results depend only on the segment."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def inference(
        self, texts: list[str], labels: list[str], **_: Any
    ) -> list[list[dict[str, Any]]]:
        self.calls.append(texts)
        return [
            [
                {
                    "start": m.start(),
                    "end": m.end(),
                    "label": labels[len(m.group()) % len(labels)],
                    "score": 0.5 + len(m.group()) / 64,
                }
                for m in CAPITALIZED.finditer(text)
            ]
            for text in texts
        ]


def unit(text: str, cik: str = "0000000001") -> TextUnit:
    return TextUnit(
        cik=cik,
        text_sha256=text_sha256(text),
        text=text,
        company_name="Acme Corp",
        form="10-K",
        filing_date=date(2025, 1, 31),
        fiscal_year=2024,
        fiscal_period="FY",
        section_topic="business",
        section_title="Item 1. Business",
    )


def fake_gliner(**kwargs: Any) -> GlinerNer:
    ner = GlinerNer(["Company", "Person", "Geography"], max_words=7, **kwargs)
    ner._model = FakeGliner()
    return ner


def run_spans(segments: Path, out_dir: Path, metadata: dict[bytes, bytes]) -> None:
    """What ner_gliner.py does, with the fake model."""

    rows = pq.read_table(segments).to_pylist()
    meta = {k.decode(): v.decode() for k, v in metadata.items()}
    found = FakeGliner().inference(
        [r["text"] for r in rows], json.loads(meta["labels"])
    )
    out_dir.mkdir()
    table = pa.Table.from_pylist(
        [
            {
                "segment_id": r["segment_id"],
                "segment_sha256": r["segment_sha256"],
                "spans": spans,
            }
            for r, spans in zip(rows, found, strict=True)
        ],
        schema=SPANS_SCHEMA.with_metadata(metadata),
    )
    pq.write_table(table, out_dir / "part-00000.parquet")


@pytest.fixture
def spans_dir(tmp_path: Path) -> Path:
    segments = tmp_path / "segments.parquet"
    assert export_segments(TEXTS, fake_gliner().config, segments) > 2
    metadata = pq.read_schema(segments).metadata
    rows = pq.read_table(segments).to_pylist()
    assert len({r["text_sha256"] for r in rows}) == 2  # duplicate text once
    assert all(r["segment_id"] == f"{r['text_sha256']}:{r['offset']}" for r in rows)
    run_spans(segments, tmp_path / "spans", metadata)
    return tmp_path / "spans"


def test_precomputed_spans_give_the_in_process_mentions(spans_dir: Path) -> None:
    gliner = fake_gliner()
    precomputed = PrecomputedNer(spans_dir, gliner.config, TEXTS)
    for text in TEXTS:
        expected = find_mentions(unit(text), GAZETTEER, gliner)
        assert any(m.source == "ner" for m in expected)
        assert find_mentions(unit(text), GAZETTEER, precomputed) == expected


def test_missing_segment_is_an_error(spans_dir: Path) -> None:
    gliner = fake_gliner()
    with pytest.raises(NerSpansError, match="1 of 1 segments"):
        PrecomputedNer(spans_dir, gliner.config, ["A text never exported."])
    precomputed = PrecomputedNer(spans_dir, gliner.config, TEXTS[:1])
    with pytest.raises(NerSpansError, match="not loaded"):
        precomputed.predict([TEXTS[1]])


def test_other_config_or_changed_segment_is_an_error(
    spans_dir: Path, tmp_path: Path
) -> None:
    config = fake_gliner().config
    with pytest.raises(NerSpansError, match="threshold"):
        PrecomputedNer(spans_dir, dataclasses.replace(config, threshold=0.4), TEXTS)
    with pytest.raises(NerSpansError, match="labels"):
        PrecomputedNer(
            spans_dir, dataclasses.replace(config, labels=("person",)), TEXTS
        )
    [path] = spans_dir.glob("part-*.parquet")
    table = pq.read_table(path)
    hashes = ["0" * 64, *table["segment_sha256"].to_pylist()[1:]]
    field = SPANS_SCHEMA.field("segment_sha256")
    table = table.set_column(1, field, pa.array(hashes))
    pq.write_table(table, path)
    with pytest.raises(NerSpansError, match="text differs"):
        PrecomputedNer(spans_dir, config, TEXTS)


def test_cache_does_not_mix_ner_modes(tmp_path: Path) -> None:
    units = [unit(TEXTS[0])]
    cache = MentionCache(tmp_path)
    unit_mentions(units, GAZETTEER, fake_gliner(), cache)
    unit_mentions(units, GAZETTEER, fake_gliner(), cache)  # same config: fine
    with pytest.raises(MentionCacheMismatch, match="this run uses"):
        unit_mentions(units, GAZETTEER, None, cache)
    with pytest.raises(MentionCacheMismatch, match="threshold"):
        unit_mentions(units, GAZETTEER, fake_gliner(threshold=0.3), cache)
    (tmp_path / "mentions" / "ner.json").unlink()
    with pytest.raises(MentionCacheMismatch, match="has no ner.json"):
        unit_mentions(units, GAZETTEER, fake_gliner(), cache)


def test_gliner_batches_segments_of_all_texts() -> None:
    ner = fake_gliner()
    spans = ner.predict(TEXTS[:2])
    calls: Sequence[list[str]] = ner._model.calls
    assert len(calls) == 1 and len(calls[0]) > 2
    assert all(TEXTS[0][s.start : s.end][0].isupper() for s in spans[0])
