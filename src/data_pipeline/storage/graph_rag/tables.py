"""The 11 Gold `graph_rag.*` tables (layer 1 and layer 2) and their keys."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa

from src.data_pipeline.contracts.graph_rag.layer1 import (
    CO_REGISTRANTS_SCHEMA,
    COMPANIES_SCHEMA,
    COMPANY_MEMBERS_SCHEMA,
    FILING_EVENTS_SCHEMA,
    FILING_REFERENCES_SCHEMA,
    MEMBERS_SCHEMA,
    METRIC_VALUES_SCHEMA,
)
from src.data_pipeline.contracts.graph_rag.layer2 import (
    CLAIMS_SCHEMA,
    EDGES_SCHEMA,
    ENTITIES_SCHEMA,
    ENTITY_ALIASES_SCHEMA,
)
from src.data_pipeline.storage.iceberg import SilverTableSpec, open_gold_catalog


@dataclass(frozen=True)
class GraphTable:
    """A Gold graph table and its key (unique, checked by the audits)."""

    spec: SilverTableSpec
    key: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.spec.identifier.rsplit(".", 1)[1]


def _table(name: str, schema: pa.Schema, *key: str) -> GraphTable:
    return GraphTable(SilverTableSpec(f"graph_rag.{name}", schema, layer="gold"), key)


# Layer 1 is rebuilt whole on every run (minutes), so there is no rules version
# or incremental state: the build replaces every table.
LAYER1_TABLES = (
    _table("companies", COMPANIES_SCHEMA, "cik"),
    _table("members", MEMBERS_SCHEMA, "member_id"),
    _table("company_members", COMPANY_MEMBERS_SCHEMA, "cik", "member_id"),
    _table(
        "metric_values",
        METRIC_VALUES_SCHEMA,
        "cik",
        "member_id",
        "metric",
        "fiscal_year",
        "fiscal_period",
    ),
    _table("filing_events", FILING_EVENTS_SCHEMA, "filing_id", "item"),
    _table(
        "filing_references", FILING_REFERENCES_SCHEMA, "filing_id", "target_filing_id"
    ),
    _table("co_registrants", CO_REGISTRANTS_SCHEMA, "filer_cik", "cik"),
)

# Layer 2: `claims` is incremental by (cik, text_sha256) and carries its
# extractor version per row; the other three are rebuilt from claims each run.
CLAIMS = _table("claims", CLAIMS_SCHEMA, "claim_id")
LAYER2_REBUILT = (
    _table("entities", ENTITIES_SCHEMA, "entity_id"),
    _table("entity_aliases", ENTITY_ALIASES_SCHEMA, "entity_id", "alias"),
    _table("edges", EDGES_SCHEMA, "subject_id", "relation", "object_id"),
)
LAYER2_TABLES: tuple[GraphTable, ...] = (CLAIMS, *LAYER2_REBUILT)


def replace_tables(
    gold_dir: Path, tables: Sequence[GraphTable], data: Mapping[str, pa.Table]
) -> None:
    """Purge each table and write `data[table.name]` in its place."""

    with open_gold_catalog(gold_dir) as catalog:
        for table in tables:
            if catalog.table_exists(table.spec.identifier):
                catalog.purge_table(table.spec.identifier)
            iceberg, _ = table.spec.open(catalog, gold_dir)
            iceberg.append(data[table.name])
