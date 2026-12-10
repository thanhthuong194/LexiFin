"""Readers of stored SEC Silver rows, and the narrative-document rule."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.compute as pc
from pyiceberg.catalog import Catalog
from pyiceberg.table import Table

from src.data_pipeline.contracts.sec_filings.documents import (
    DOCUMENTS_ARROW_SCHEMA,
    DocumentRecord,
)
from src.data_pipeline.contracts.sec_filings.filing_entities import FilingEntityRecord
from src.data_pipeline.contracts.sec_filings.filings import FilingRecord
from src.data_pipeline.contracts.sec_filings.xbrl_core import XbrlInstanceRecord
from src.data_pipeline.storage.bronze import SecBronze, sha256_bytes
from src.data_pipeline.storage.iceberg import (
    filing_dates_filter,
    iter_rows,
    read_groups_in,
    read_rows_in,
    scan_batches,
    values_filter,
)
from src.data_pipeline.storage.sec_filings.tables import (
    DOCUMENTS_SPEC,
    XBRL_INSTANCES_SPEC,
)


@dataclass(frozen=True)
class StoredChecksums:
    """Artifact checksums already recorded for one filing_id."""

    full_submission_sha256: str
    primary_document_sha256: str | None


def read_stored_checksums(table: Table) -> dict[str, StoredChecksums]:
    """Return the checksums of every filing_id in the table's current snapshot."""

    rows = iter_rows(
        table, ("filing_id", "full_submission_sha256", "primary_document_sha256")
    )
    return {
        row["filing_id"]: StoredChecksums(
            full_submission_sha256=row["full_submission_sha256"],
            primary_document_sha256=row["primary_document_sha256"],
        )
        for row in rows
    }


def read_filings(table: Table) -> list[FilingRecord]:
    """Return every row of the current snapshot as a FilingRecord, by (filing_date, filing_id)."""

    return sorted(
        (FilingRecord.model_validate(row) for row in iter_rows(table)),
        key=lambda f: (f.filing_date, f.filing_id),
    )


# Exhibits whose text the narrative and tables stages read besides the primary
# document: EX-99 (press releases, investor material) carries an 8-K's content.
NARRATIVE_EXHIBIT_TYPE = "EX-99"


# The same rule over a `documents` row aliased `d`, for the integrity audit.
NARRATIVE_DOCUMENT_SQL = (
    "(d.content_kind = 'html' AND (d.role = 'primary_document' OR "
    f"(d.role = 'exhibit' AND upper(d.document_type) LIKE '{NARRATIVE_EXHIBIT_TYPE}%')))"
)


def is_narrative_document(role: str, content_kind: str, document_type: str) -> bool:
    """Whether a document's HTML text belongs in sections and content blocks."""

    return content_kind == "html" and (
        role == "primary_document"
        or (
            role == "exhibit"
            and document_type.upper().startswith(NARRATIVE_EXHIBIT_TYPE)
        )
    )


def read_narrative_documents(table: Table) -> list[DocumentRecord]:
    """Return the narrative documents of the current snapshot, validated, by
    (filing_date, document_id)."""

    return sorted(
        (
            DocumentRecord.model_validate(row)
            for row in iter_rows(table)
            if is_narrative_document(
                row["role"], row["content_kind"], row["document_type"]
            )
        ),
        key=lambda d: (d.filing_date, d.document_id),
    )


def read_document_content(parent: DocumentRecord, bronze: SecBronze) -> bytes:
    """Read a parent document's exact `<TEXT>` slice by seek/read and verify it.

    The source path must stay inside the Bronze root; offsets must lie within the
    file, and the slice must match the recorded size and SHA-256. Raises
    OSError or ValueError otherwise.
    """

    start, end = parent.content_start_byte, parent.content_end_byte
    if start is None or end is None:
        raise ValueError("Parent document has no <TEXT> content offsets")
    path = bronze.path(parent.source_path)
    file_size = path.stat().st_size
    if file_size == 0:
        raise ValueError("Source submission is empty")
    if not 0 <= start < end <= file_size:
        raise ValueError(f"Content offsets {start}..{end} outside {file_size} bytes")
    with path.open("rb") as source_file:
        source_file.seek(start)
        content = source_file.read(end - start)
    if len(content) != parent.content_size_bytes:
        raise ValueError(
            f"Content slice has {len(content)} bytes, not the recorded size"
        )
    if sha256_bytes(content) != parent.content_sha256:
        raise ValueError("Content SHA-256 differs from sec_filings.documents")
    return content


def read_filing_entity_groups(table: Table) -> dict[str, list[FilingEntityRecord]]:
    """Return the current snapshot's rows grouped by filing_id."""

    groups: dict[str, list[FilingEntityRecord]] = defaultdict(list)
    for row in iter_rows(table):
        record = FilingEntityRecord.model_validate(row)
        groups[record.filing_id].append(record)
    return dict(groups)


def read_instance_groups(table: Table) -> dict[str, list[dict[str, Any]]]:
    """Stored `xbrl_instances` rows grouped by filing_id, maps as dicts.

    Arrow returns a map column as (key, value) pairs; rows are not validated.
    Instances are one or two per filing, so the table is read whole.
    """

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for batch in scan_batches(table):
        for row in batch.to_pylist():
            row["namespace_map"] = dict(row["namespace_map"])
            groups[row["filing_id"]].append(row)
    return dict(groups)


def read_instances_with_sources(
    catalog: Catalog, data_dir: Path
) -> tuple[list[XbrlInstanceRecord], dict[str, DocumentRecord]]:
    """Every stored instance, in instance_id order, and its source documents
    by document_id: the parents of the XBRL stages that load instances."""

    instances = sorted(
        (
            XbrlInstanceRecord.model_validate(row)
            for rows in read_instance_groups(
                XBRL_INSTANCES_SPEC.open(catalog, data_dir)[0]
            ).values()
            for row in rows
        ),
        key=lambda instance: instance.instance_id,
    )
    sources = {
        row["document_id"]: DocumentRecord.model_validate(row)
        for row in read_rows_in(
            DOCUMENTS_SPEC.open(catalog, data_dir)[0],
            "document_id",
            {d for instance in instances for d in instance.source_document_ids},
            columns=DOCUMENTS_ARROW_SCHEMA.names,
        )
    }
    return instances, sources


def read_filing_documents(
    catalog: Catalog,
    data_dir: Path,
    instances: Iterable[XbrlInstanceRecord],
    sources: Mapping[str, DocumentRecord],
) -> dict[str, DocumentRecord]:
    """Every document of the instances' filings, by document_id.

    Only the partitions of the filing dates of the instances' `sources` are
    read.
    """

    instances = list(instances)
    dates = {
        sources[d].filing_date
        for instance in instances
        for d in instance.source_document_ids
        if d in sources
    }
    return {
        row["document_id"]: DocumentRecord.model_validate(row)
        for rows in read_groups_in(
            DOCUMENTS_SPEC.open(catalog, data_dir)[0],
            "filing_id",
            {instance.filing_id for instance in instances},
            files=filing_dates_filter(dates),
        ).values()
        for row in rows
    }


def read_concept_hashes(table: Table) -> dict[str, str]:
    """Stored concept IDs and their definition hashes."""

    rows = iter_rows(table, ("concept_id", "concept_definition_sha256"))
    return {row["concept_id"]: row["concept_definition_sha256"] for row in rows}


def read_refs_by_instance(
    table: Table, ref_column: str, instance_ids: Collection[str]
) -> dict[str, set[str]]:
    """The context or unit refs (`ref_column`) of the given instances, by instance."""

    refs: dict[str, set[str]] = defaultdict(set)
    for row in read_rows_in(table, "instance_id", instance_ids, columns=(ref_column,)):
        refs[row["instance_id"]].add(row[ref_column])
    return dict(refs)


def read_contexts_by_instance(
    table: Table, instance_ids: Collection[str]
) -> dict[str, list[dict[str, Any]]]:
    """Identity, hash and dimension XML of the given instances' contexts, by instance."""

    columns = (
        "context_key",
        "context_ref",
        "context_hash",
        "segment_xml",
        "scenario_xml",
    )
    contexts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_rows_in(table, "instance_id", instance_ids, columns=columns):
        contexts[row["instance_id"]].append(row)
    return dict(contexts)


def read_fact_hashes(
    table: Table, instance_ids: Collection[str]
) -> dict[str, dict[str, str]]:
    """The fact_sha256 of the given instances' facts, by instance_id then fact_id.

    Only the instances' buckets of `xbrl_facts` are read.
    """

    hashes: dict[str, dict[str, str]] = defaultdict(dict)
    for row in read_rows_in(
        table,
        "instance_id",
        instance_ids,
        columns=("fact_id", "fact_sha256"),
        files=values_filter("instance_id", instance_ids),
    ):
        hashes[row["instance_id"]][row["fact_id"]] = row["fact_sha256"]
    return dict(hashes)


# Columns that identify a relationship row and its place in its network.
RELATIONSHIP_HEAD_COLUMNS = (
    "relationship_id",
    "relationship_ordinal",
    "network_relationship_count",
    "relationship_hash",
)


def read_label_ids(table: Table) -> set[str]:
    """IDs of the stored labels."""

    return {row["label_id"] for row in iter_rows(table, ("label_id",))}


def read_concept_references(labels: Table, relationships: Table) -> set[str]:
    """The distinct concept IDs that stored labels and relationships refer to."""

    columns = (
        (labels, "concept_id"),
        (relationships, "source_concept_id"),
        (relationships, "target_concept_id"),
    )
    return {
        concept_id
        for table, column in columns
        for batch in scan_batches(table, (column,))
        for concept_id in pc.unique(batch[column]).to_pylist()
    }
