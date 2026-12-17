"""Layer-2 input: the text chunks to extract from, one unit per distinct text.

A 10-Q repeating its 10-K's risk factors, or a filer reusing a paragraph,
gives one unit: extracted once, while every (chunk, filing) carrying the text
is kept for citation. Units are per filer (the same boilerplate in two
companies' filings speaks for two different filers).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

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
FILING_COLUMNS = ("filing_id", "cik", "company_name", "form", "filing_date")
Slice = Literal["all", "latest", "older10k", "rest"]
SLICES: tuple[Slice, ...] = ("all", "latest", "older10k", "rest")
LATEST_8K_DAYS = 365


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


def unit_filter(schema: Layer2Schema) -> Callable[[Mapping[str, Any]], bool]:
    """Whether a chunk row is layer-2 input: a text chunk of a core section, or
    of a filtered section matching some relation keyword."""

    pattern = schema.keyword_pattern()
    filtered = set(schema.sections.filtered)
    core = set(schema.sections.core)

    def keep(row: Mapping[str, Any]) -> bool:
        topic = row["section_topic"]
        return row["chunk_kind"] == "text" and (
            topic in core or (topic in filtered and bool(pattern.search(row["text"])))
        )

    return keep


def text_units(
    rows: Iterable[Mapping[str, Any]], schema: Layer2Schema
) -> list[TextUnit]:
    """Selected rows grouped by (cik, text hash), in earliest-filing order."""

    keep = unit_filter(schema)
    units: dict[tuple[str, str], TextUnit] = {}
    for row in rows:
        if not keep(row):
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
                section_topic=row["section_topic"],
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
    gold_dir: Path,
    schema: Layer2Schema,
    ciks: Collection[str] | None = None,
    *,
    keys: Collection[tuple[str, str]] | None = None,
) -> list[TextUnit]:
    """Text units of Gold `native_rag.chunks`, optionally for some filers or
    only the units with these (cik, text hash) keys. A unit is built from every
    row carrying its text, so it is the same as in a run over all filers."""

    wanted = pc.field("chunk_kind") == "text"
    if ciks is not None:
        wanted &= pc.field("cik").isin(list(ciks))
    if keys is not None:
        keys = set(keys)
        wanted &= pc.field("cik").isin(sorted({cik for cik, _ in keys}))
    with open_gold_catalog_read_only(gold_dir) as catalog:
        table = catalog.load_table(CHUNKS_TABLE)
        rows = _rows(scan_batches(table, list(COLUMNS)), wanted)
        if keys is not None:
            rows = (r for r in rows if (r["cik"], text_sha256(r["text"])) in keys)
        return text_units(rows, schema)


@dataclass(frozen=True)
class Filing:
    filing_id: str
    cik: str
    company_name: str
    form: str
    filing_date: date


def read_filings(gold_dir: Path) -> list[Filing]:
    """Filings of Gold `native_rag.chunks` (metadata only, no text), by date."""

    filings: dict[str, Filing] = {}
    with open_gold_catalog_read_only(gold_dir) as catalog:
        table = catalog.load_table(CHUNKS_TABLE)
        for batch in scan_batches(table, list(FILING_COLUMNS)):
            for row in batch.to_pylist():
                if row["filing_id"] not in filings:
                    filings[row["filing_id"]] = Filing(**row)
    return sorted(filings.values(), key=lambda f: (f.filing_date, f.filing_id))


def company_names(filings: Iterable[Filing]) -> dict[str, str]:
    """CIK -> company name of its newest filing."""

    newest = sorted(filings, key=lambda f: (f.filing_date, f.filing_id))
    return {f.cik: f.company_name for f in newest}


def slice_filings(filings: Collection[Filing], name: Slice) -> set[str]:
    """Filing IDs of one slice; the three slices other than `all` are disjoint.

    `latest`: each filer's newest 10-K and every 8-K filed within
    LATEST_8K_DAYS before the newest filing date of all filings (relative to
    the data, so a rerun on the same chunks picks the same filings);
    `older10k`: the other 10-Ks; `rest`: everything else (10-Q, older 8-K)."""

    if name == "all":
        return {f.filing_id for f in filings}
    newest_10k: dict[str, Filing] = {}
    for f in filings:
        if f.form == "10-K":
            best = newest_10k.get(f.cik)
            if best is None or (f.filing_date, f.filing_id) > (
                best.filing_date,
                best.filing_id,
            ):
                newest_10k[f.cik] = f
    latest_ids = {f.filing_id for f in newest_10k.values()}
    if filings:
        since = max(f.filing_date for f in filings) - timedelta(days=LATEST_8K_DAYS)
        latest_ids |= {
            f.filing_id for f in filings if f.form == "8-K" and f.filing_date >= since
        }
    if name == "latest":
        return latest_ids
    older = {f.filing_id for f in filings if f.form == "10-K"} - latest_ids
    if name == "older10k":
        return older
    return {f.filing_id for f in filings} - latest_ids - older


def _input_rows(
    gold_dir: Path, schema: Layer2Schema, wanted: pc.Expression
) -> Iterator[tuple[tuple[str, str], str]]:
    """((cik, text hash), text) of every input row passing `wanted`."""

    keep = unit_filter(schema)
    columns = ["cik", "filing_id", "chunk_kind", "section_topic", "text"]
    with open_gold_catalog_read_only(gold_dir) as catalog:
        table = catalog.load_table(CHUNKS_TABLE)
        for row in _rows(scan_batches(table, columns), wanted):
            if keep(row):
                yield (row["cik"], text_sha256(row["text"])), row["text"]


def unit_keys(
    gold_dir: Path,
    schema: Layer2Schema,
    filing_ids: Collection[str],
    ciks: Collection[str] | None = None,
) -> set[tuple[str, str]]:
    """(cik, text hash) of the units with a row in one of these filings."""

    wanted = (pc.field("chunk_kind") == "text") & pc.field("filing_id").isin(
        sorted(filing_ids)
    )
    if ciks is not None:
        wanted &= pc.field("cik").isin(list(ciks))
    return {key for key, _ in _input_rows(gold_dir, schema, wanted)}


def unit_texts(gold_dir: Path, schema: Layer2Schema) -> Iterator[str]:
    """The text of every unit of every filer, once each, streamed."""

    seen: set[tuple[str, str]] = set()
    for key, text in _input_rows(gold_dir, schema, pc.field("chunk_kind") == "text"):
        if key not in seen:
            seen.add(key)
            yield text


def _rows(batches: Iterable[Any], wanted: pc.Expression) -> Iterator[dict[str, Any]]:
    for batch in batches:
        yield from batch.filter(wanted).to_pylist()
