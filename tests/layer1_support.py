"""Write synthetic GraphRAG layer-1 Gold tables for tests (no build needed)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pyarrow as pa

from src.data_pipeline.storage.graph_rag.tables import LAYER1_TABLES, replace_tables


def write_layer1_gold(gold_dir: Path, **rows: Iterable[Mapping[str, Any]]) -> None:
    """Write every layer-1 table into the Gold catalog at `gold_dir`:
    `rows[name]` for the given tables (keyword = table name), empty otherwise."""

    names = {table.name for table in LAYER1_TABLES}
    if unknown := set(rows) - names:
        raise ValueError(f"not layer-1 tables: {sorted(unknown)}")
    data = {
        table.name: pa.Table.from_pylist(
            list(rows.get(table.name, ())), schema=table.spec.arrow_schema
        )
        for table in LAYER1_TABLES
    }
    replace_tables(gold_dir, LAYER1_TABLES, data)
