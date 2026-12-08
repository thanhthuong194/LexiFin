from __future__ import annotations

import pyarrow as pa

from src.data_pipeline.contracts.graph_rag.layer2 import (
    CLAIMS_SCHEMA,
    EDGES_SCHEMA,
    ENTITIES_SCHEMA,
    ENTITY_ALIASES_SCHEMA,
)
from src.data_pipeline.storage.graph_rag.layer1 import Layer1Table
from src.data_pipeline.storage.iceberg import SilverTableSpec


def _table(name: str, schema: pa.Schema, *key: str) -> Layer1Table:
    return Layer1Table(SilverTableSpec(f"graph_rag.{name}", schema, layer="gold"), key)


# `claims` is incremental by (cik, text_sha256) and carries its extractor
# version per row; the other three are rebuilt from claims on every run.
CLAIMS = _table("claims", CLAIMS_SCHEMA, "claim_id")
LAYER2_REBUILT = (
    _table("entities", ENTITIES_SCHEMA, "entity_id"),
    _table("entity_aliases", ENTITY_ALIASES_SCHEMA, "entity_id", "alias"),
    _table("edges", EDGES_SCHEMA, "subject_id", "relation", "object_id"),
)
LAYER2_TABLES: tuple[Layer1Table, ...] = (CLAIMS, *LAYER2_REBUILT)
