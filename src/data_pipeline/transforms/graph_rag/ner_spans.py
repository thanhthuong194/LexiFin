"""GLiNER off this machine: export NER segments, read precomputed spans.

`export_segments` writes the segments (`ner_segments`) of units still to do,
one row per distinct (text, offset); `scripts/graph_rag/ner_gliner.py` runs
GLiNER on them (Colab GPU) and writes a directory of `part-*.parquet` span
files, one row per processed segment with its spans (an empty list when it
has none, so a missing row means not processed). `PrecomputedNer` serves
those spans as an `NerModel`, with the same offsets as `GlinerNer`. Both
files carry `NerConfig.metadata()`; any difference rejects the spans.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.data_pipeline.transforms.graph_rag.inputs import text_sha256
from src.data_pipeline.transforms.graph_rag.mentions import (
    NerConfig,
    NerSpan,
    ner_segments,
)

SEGMENTS_SCHEMA = pa.schema(
    [
        pa.field("segment_id", pa.string(), nullable=False),
        pa.field("text_sha256", pa.string(), nullable=False),
        pa.field("offset", pa.int32(), nullable=False),
        pa.field("text", pa.string(), nullable=False),
        pa.field("segment_sha256", pa.string(), nullable=False),
    ]
)
SPAN_TYPE = pa.struct(
    [
        pa.field("start", pa.int32(), nullable=False),
        pa.field("end", pa.int32(), nullable=False),
        pa.field("label", pa.string(), nullable=False),
        pa.field("score", pa.float32(), nullable=False),
    ]
)
SPANS_SCHEMA = pa.schema(
    [
        pa.field("segment_id", pa.string(), nullable=False),
        pa.field("segment_sha256", pa.string(), nullable=False),
        pa.field("spans", pa.list_(SPAN_TYPE), nullable=False),
    ]
)
_ROWS_PER_WRITE = 20_000

type Segment = tuple[str, int, str]  # (segment_id, offset, text)


class NerSpansError(RuntimeError):
    """Precomputed spans missing, stale or from another NER config."""


def segments_of(text: str, max_words: int) -> list[Segment]:
    sha = text_sha256(text)
    return [
        (f"{sha}:{offset}", offset, piece)
        for offset, piece in ner_segments(text, max_words)
    ]


def export_segments(texts: Iterable[str], config: NerConfig, path: Path) -> int:
    """Write the segments of distinct texts; returns the segment count."""

    path.parent.mkdir(parents=True, exist_ok=True)
    schema = SEGMENTS_SCHEMA.with_metadata(config.metadata())
    seen: set[str] = set()
    rows: list[dict[str, object]] = []
    count = 0
    with pq.ParquetWriter(path, schema) as writer:
        for text in texts:
            sha = text_sha256(text)
            if sha in seen:
                continue
            seen.add(sha)
            for segment_id, offset, piece in segments_of(text, config.max_words):
                rows.append(
                    {
                        "segment_id": segment_id,
                        "text_sha256": sha,
                        "offset": offset,
                        "text": piece,
                        "segment_sha256": text_sha256(piece),
                    }
                )
            if len(rows) >= _ROWS_PER_WRITE:
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
                count, rows = count + len(rows), []
        if rows:
            writer.write_table(pa.Table.from_pylist(rows, schema=schema))
            count += len(rows)
    return count


def _span_files(directory: Path) -> list[Path]:
    files = sorted(directory.glob("part-*.parquet"))
    if not files:
        raise NerSpansError(f"no part-*.parquet span files in {directory}")
    return files


def _check_file(path: Path, config: NerConfig) -> None:
    schema = pq.read_schema(path)
    if not schema.remove_metadata().equals(SPANS_SCHEMA):
        raise NerSpansError(f"{path}: schema {schema} is not SPANS_SCHEMA")
    raw = schema.metadata or {}
    found = {k.decode(): v.decode() for k, v in raw.items()}
    for key, value in config.metadata().items():
        if found.get(key) != value:
            raise NerSpansError(
                f"{path}: {key}={found.get(key)!r}, this run expects {value!r}"
            )


class PrecomputedNer:
    """Spans from `ner_gliner.py` for the given texts, loaded and checked up
    front (every segment present, same segment hash and config), so a bad
    file stops the run before any mention is cached."""

    def __init__(self, directory: Path, config: NerConfig, texts: Iterable[str]):
        self.config = config
        wanted = {
            segment_id: text_sha256(piece)
            for text in texts
            for segment_id, _, piece in segments_of(text, config.max_words)
        }
        self._spans: dict[str, list[NerSpan]] = {}
        for path in _span_files(directory):
            _check_file(path, config)
            parquet = pq.ParquetFile(path)
            for batch in parquet.iter_batches(use_threads=False):
                for row in batch.to_pylist():
                    expected = wanted.get(row["segment_id"])
                    if expected is None:
                        continue
                    if row["segment_sha256"] != expected:
                        raise NerSpansError(
                            f"{path}: segment {row['segment_id']} text differs"
                        )
                    self._spans[row["segment_id"]] = [
                        NerSpan(
                            s["start"], s["end"], config.node_type(s["label"]),
                            s["score"],
                        )
                        for s in row["spans"]
                    ]  # fmt: skip
        missing = wanted.keys() - self._spans.keys()
        if missing:
            raise NerSpansError(
                f"{len(missing)} of {len(wanted)} segments have no spans in "
                f"{directory} (e.g. {min(missing)}): export and run them again"
            )

    def predict(self, texts: Sequence[str]) -> list[list[NerSpan]]:
        results: list[list[NerSpan]] = []
        for text in texts:
            found: list[NerSpan] = []
            for segment_id, offset, _ in segments_of(text, self.config.max_words):
                spans = self._spans.get(segment_id)
                if spans is None:
                    raise NerSpansError(f"segment {segment_id} was not loaded")
                found += [
                    NerSpan(offset + s.start, offset + s.end, s.node_type, s.score)
                    for s in spans
                ]
            results.append(found)
        return results
