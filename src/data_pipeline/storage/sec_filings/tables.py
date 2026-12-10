"""Identifier, schema, partitioning and rules version of every SEC Silver table."""

from __future__ import annotations

from pyiceberg.transforms import BucketTransform, YearTransform

from src.data_pipeline.contracts.sec_filings.content_blocks import (
    CONTENT_BLOCKS_ARROW_SCHEMA,
)
from src.data_pipeline.contracts.sec_filings.document_links import (
    DOCUMENT_LINKS_ARROW_SCHEMA,
)
from src.data_pipeline.contracts.sec_filings.document_table_cells import (
    DOCUMENT_TABLE_CELLS_ARROW_SCHEMA,
)
from src.data_pipeline.contracts.sec_filings.document_tables import (
    DOCUMENT_TABLES_ARROW_SCHEMA,
)
from src.data_pipeline.contracts.sec_filings.documents import DOCUMENTS_ARROW_SCHEMA
from src.data_pipeline.contracts.sec_filings.exhibits import EXHIBITS_ARROW_SCHEMA
from src.data_pipeline.contracts.sec_filings.filing_entities import (
    FILING_ENTITIES_ARROW_SCHEMA,
)
from src.data_pipeline.contracts.sec_filings.filings import FILINGS_ARROW_SCHEMA
from src.data_pipeline.contracts.sec_filings.sections import SECTIONS_ARROW_SCHEMA
from src.data_pipeline.contracts.sec_filings.xbrl_concepts import (
    XBRL_CONCEPTS_ARROW_SCHEMA,
)
from src.data_pipeline.contracts.sec_filings.xbrl_core import (
    XBRL_CONTEXTS_ARROW_SCHEMA,
    XBRL_INSTANCES_ARROW_SCHEMA,
    XBRL_UNITS_ARROW_SCHEMA,
)
from src.data_pipeline.contracts.sec_filings.xbrl_dimensions import (
    XBRL_DIMENSIONS_ARROW_SCHEMA,
)
from src.data_pipeline.contracts.sec_filings.xbrl_fact_footnotes import (
    XBRL_FACT_FOOTNOTES_ARROW_SCHEMA,
)
from src.data_pipeline.contracts.sec_filings.xbrl_facts import XBRL_FACTS_ARROW_SCHEMA
from src.data_pipeline.contracts.sec_filings.xbrl_labels import XBRL_LABELS_ARROW_SCHEMA
from src.data_pipeline.contracts.sec_filings.xbrl_networks import (
    XBRL_NETWORKS_ARROW_SCHEMA,
    XBRL_RELATIONSHIPS_ARROW_SCHEMA,
)
from src.data_pipeline.storage.iceberg import PartitionColumn, SilverTableSpec

FILINGS_TABLE = "sec_filings.filings"
DOCUMENTS_TABLE = "sec_filings.documents"
FILING_ENTITIES_TABLE = "sec_filings.filing_entities"
SECTIONS_TABLE = "sec_filings.sections"
CONTENT_BLOCKS_TABLE = "sec_filings.content_blocks"
DOCUMENT_TABLES_TABLE = "sec_filings.document_tables"
DOCUMENT_TABLE_CELLS_TABLE = "sec_filings.document_table_cells"
DOCUMENT_LINKS_TABLE = "sec_filings.document_links"
EXHIBITS_TABLE = "sec_filings.exhibits"
XBRL_INSTANCES_TABLE = "sec_filings.xbrl_instances"
XBRL_CONTEXTS_TABLE = "sec_filings.xbrl_contexts"
XBRL_UNITS_TABLE = "sec_filings.xbrl_units"
XBRL_CONCEPTS_TABLE = "sec_filings.xbrl_concepts"
XBRL_FACTS_TABLE = "sec_filings.xbrl_facts"
XBRL_DIMENSIONS_TABLE = "sec_filings.xbrl_dimensions"
XBRL_FACT_FOOTNOTES_TABLE = "sec_filings.xbrl_fact_footnotes"
XBRL_LABELS_TABLE = "sec_filings.xbrl_labels"
XBRL_NETWORKS_TABLE = "sec_filings.xbrl_networks"
XBRL_RELATIONSHIPS_TABLE = "sec_filings.xbrl_relationships"

# SEC Silver tables carry their filing's date and are partitioned by its year.
FILING_YEAR_PARTITION = (
    PartitionColumn("filing_date", YearTransform(), "filing_year"),
)
# Facts are many and read by instance; the concept dictionary is small.
INSTANCE_BUCKET_PARTITION = (
    PartitionColumn("instance_id", BucketTransform(32), "instance_bucket"),
)

FILINGS_SPEC = SilverTableSpec(
    FILINGS_TABLE, FILINGS_ARROW_SCHEMA, FILING_YEAR_PARTITION
)
DOCUMENTS_SPEC = SilverTableSpec(
    DOCUMENTS_TABLE, DOCUMENTS_ARROW_SCHEMA, FILING_YEAR_PARTITION
)
FILING_ENTITIES_SPEC = SilverTableSpec(
    FILING_ENTITIES_TABLE, FILING_ENTITIES_ARROW_SCHEMA
)
# Version 2 (2026-11-06): section headings that are links, 10-Q PART II
# inferred from restarting items, TOC heading lines and index PARTs dropped,
# 8-K items opened by layout tables.
# v4: CSS-spaced inline runs split, 8-K sub-item codes, EXHIBIT INDEX in PART IV.
SECTIONS_SPEC = SilverTableSpec(
    SECTIONS_TABLE, SECTIONS_ARROW_SCHEMA, FILING_YEAR_PARTITION, rules_version=4
)
CONTENT_BLOCKS_SPEC = SilverTableSpec(
    CONTENT_BLOCKS_TABLE,
    CONTENT_BLOCKS_ARROW_SCHEMA,
    FILING_YEAR_PARTITION,
    rules_version=4,
)
# v2: rows without a visible cell are not counted
DOCUMENT_TABLES_SPEC = SilverTableSpec(
    DOCUMENT_TABLES_TABLE,
    DOCUMENT_TABLES_ARROW_SCHEMA,
    FILING_YEAR_PARTITION,
    rules_version=2,
)
# v2: row ordinals and rowspans skip rows without a visible cell
DOCUMENT_TABLE_CELLS_SPEC = SilverTableSpec(
    DOCUMENT_TABLE_CELLS_TABLE,
    DOCUMENT_TABLE_CELLS_ARROW_SCHEMA,
    FILING_YEAR_PARTITION,
    rules_version=2,
)
DOCUMENT_LINKS_SPEC = SilverTableSpec(
    DOCUMENT_LINKS_TABLE, DOCUMENT_LINKS_ARROW_SCHEMA, FILING_YEAR_PARTITION
)
# Version 2 (2026-11-06): the Exhibit Index search areas come from version-2
# sections.
EXHIBITS_SPEC = SilverTableSpec(
    EXHIBITS_TABLE, EXHIBITS_ARROW_SCHEMA, FILING_YEAR_PARTITION, rules_version=3
)
# Unpartitioned: instances are few, and contexts and units are read by
# instance_id. Partition evolution (e.g. bucket by instance_id) can follow if
# scans grow.
XBRL_INSTANCES_SPEC = SilverTableSpec(XBRL_INSTANCES_TABLE, XBRL_INSTANCES_ARROW_SCHEMA)
XBRL_CONTEXTS_SPEC = SilverTableSpec(XBRL_CONTEXTS_TABLE, XBRL_CONTEXTS_ARROW_SCHEMA)
XBRL_UNITS_SPEC = SilverTableSpec(XBRL_UNITS_TABLE, XBRL_UNITS_ARROW_SCHEMA)
# In commit order: instances, then contexts and units.
XBRL_CORE_SPECS = {
    spec.identifier: spec
    for spec in (XBRL_INSTANCES_SPEC, XBRL_CONTEXTS_SPEC, XBRL_UNITS_SPEC)
}
XBRL_CONCEPTS_SPEC = SilverTableSpec(XBRL_CONCEPTS_TABLE, XBRL_CONCEPTS_ARROW_SCHEMA)
# v2: no block/cell for continued facts; numeric_value drops trailing zeros.
XBRL_FACTS_SPEC = SilverTableSpec(
    XBRL_FACTS_TABLE,
    XBRL_FACTS_ARROW_SCHEMA,
    INSTANCE_BUCKET_PARTITION,
    rules_version=2,
)
XBRL_DIMENSIONS_SPEC = SilverTableSpec(
    XBRL_DIMENSIONS_TABLE, XBRL_DIMENSIONS_ARROW_SCHEMA
)
XBRL_FACT_FOOTNOTES_SPEC = SilverTableSpec(
    XBRL_FACT_FOOTNOTES_TABLE, XBRL_FACT_FOOTNOTES_ARROW_SCHEMA
)
XBRL_LABELS_SPEC = SilverTableSpec(XBRL_LABELS_TABLE, XBRL_LABELS_ARROW_SCHEMA)
XBRL_NETWORKS_SPEC = SilverTableSpec(XBRL_NETWORKS_TABLE, XBRL_NETWORKS_ARROW_SCHEMA)
XBRL_RELATIONSHIPS_SPEC = SilverTableSpec(
    XBRL_RELATIONSHIPS_TABLE, XBRL_RELATIONSHIPS_ARROW_SCHEMA
)
