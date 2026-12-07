from __future__ import annotations

from dataclasses import dataclass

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
from src.data_pipeline.storage.iceberg import SilverTableSpec


@dataclass(frozen=True)
class Layer1Table:
    """A layer-1 Gold table and its key (unique, checked by the audit)."""

    spec: SilverTableSpec
    key: tuple[str, ...]

    @property
    def name(self) -> str:
        return self.spec.identifier.rsplit(".", 1)[1]


def _table(name: str, schema: pa.Schema, *key: str) -> Layer1Table:
    return Layer1Table(SilverTableSpec(f"graph_rag.{name}", schema, layer="gold"), key)


# Rebuilt whole on every run (minutes), so there is no rules version or
# incremental state: the build replaces every table.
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
