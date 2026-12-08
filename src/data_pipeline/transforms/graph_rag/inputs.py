"""Layer-2 input: the text chunks to extract from, one unit per distinct text.

A 10-Q repeating its 10-K's risk factors, or a filer reusing a paragraph,
gives one unit: extracted once, while every (chunk, filing) carrying the text
is kept for citation. Units are per filer (the same boilerplate in two
companies' filings speaks for two different filers).
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pyarrow.compute as pc

from src.data_pipeline.storage.iceberg import open_gold_catalog_read_only, scan_batches
from src.data_pipeline.transforms.graph_rag.schema import Layer2Schema

CHUNKS_TABLE = "native_rag.chunks"
COLUMNS = (
    "chunk_id",
    "filing_id",
    "cik",
    "company_name",
    "form",
    "filing_date",
    "fiscal_year",
    "fiscal_period",
    "section_topic",
    "section_title",
    "chunk_kind",
    "text",
)


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class TextUnit:
    """A distinct text of one filer; context fields come from its earliest filing."""

    cik: str
    text_sha256: str
    text: str
    company_name: str
    form: str
    filing_date: date
    fiscal_year: int | None
    fiscal_period: str | None
    section_topic: str
    section_title: str
    chunk_ids: list[str] = field(default_factory=list)
    filing_ids: list[str] = field(default_factory=list)

    @property
    def key(self) -> tuple[str, str]:
        return (self.cik, self.text_sha256)


def text_units(
    rows: Iterable[Mapping[str, Any]], schema: Layer2Schema
) -> list[TextUnit]:
    """Selected rows grouped by (cik, text hash), in earliest-filing order."""

    pattern = schema.keyword_pattern()
    filtered = set(schema.sections.filtered)
    core = set(schema.sections.core)
    units: dict[tuple[str, str], TextUnit] = {}
    for row in rows:
        if row["chunk_kind"] != "text":
            continue
        topic = row["section_topic"]
        if topic not in core and not (
            topic in filtered and pattern.search(row["text"])
        ):
            continue
        key = (row["cik"], text_sha256(row["text"]))
        unit = units.get(key)
        if unit is None or row["filing_date"] < unit.filing_date:
            earlier = unit
            unit = TextUnit(
                cik=row["cik"],
                text_sha256=key[1],
                text=row["text"],
                company_name=row["company_name"],
                form=row["form"],
                filing_date=row["filing_date"],
                fiscal_year=row["fiscal_year"],
                fiscal_period=row["fiscal_period"],
                section_topic=topic,
                section_title=row["section_title"],
            )
            if earlier is not None:
                unit.chunk_ids, unit.filing_ids = earlier.chunk_ids, earlier.filing_ids
            units[key] = unit
        unit.chunk_ids.append(row["chunk_id"])
        if row["filing_id"] not in unit.filing_ids:
            unit.filing_ids.append(row["filing_id"])
    return sorted(units.values(), key=lambda u: (u.filing_date, u.cik, u.text_sha256))


def read_text_units(
    gold_dir: Path, schema: Layer2Schema, ciks: Collection[str] | None = None
) -> list[TextUnit]:
    """Text units of Gold `native_rag.chunks`, optionally for some filers only."""

    wanted = pc.field("chunk_kind") == "text"
    if ciks is not None:
        wanted &= pc.field("cik").isin(list(ciks))
    with open_gold_catalog_read_only(gold_dir) as catalog:
        table = catalog.load_table(CHUNKS_TABLE)
        return text_units(_rows(scan_batches(table, list(COLUMNS)), wanted), schema)


def _rows(batches: Iterable[Any], wanted: pc.Expression) -> Iterator[dict[str, Any]]:
    for batch in batches:
        yield from batch.filter(wanted).to_pylist()
