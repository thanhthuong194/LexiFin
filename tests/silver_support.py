"""Shared readers for Silver integration tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pyiceberg.table import Table

from src.data_pipeline.storage.iceberg import open_silver_catalog


def table(data_dir: Path, identifier: str) -> Table:
    with open_silver_catalog(data_dir) as catalog:
        return catalog.load_table(identifier)


def snapshot(data_dir: Path, identifier: str) -> int | None:
    current = table(data_dir, identifier).current_snapshot()
    return None if current is None else current.snapshot_id


def rows(data_dir: Path, identifier: str) -> list[dict[str, Any]]:
    return table(data_dir, identifier).scan().to_arrow().to_pylist()
