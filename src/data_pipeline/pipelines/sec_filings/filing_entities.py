from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pyiceberg.catalog import Catalog
from pyiceberg.table import Table

from src.data_pipeline.contracts.sec_filings.filing_entities import (
    FILING_ENTITIES_ARROW_SCHEMA,
    FilingEntityRecord,
)
from src.data_pipeline.contracts.sec_filings.filings import FilingRecord
from src.data_pipeline.storage.bronze import SecBronze
from src.data_pipeline.storage.iceberg import (
    append_verified,
    group_difference,
    open_silver_catalog,
)
from src.data_pipeline.storage.sec_filings.filing_entities import (
    FILING_ENTITIES_SPEC,
    read_filing_entity_groups,
)
from src.data_pipeline.storage.sec_filings.filings import (
    FILINGS_SPEC,
    read_filings,
)
from src.data_pipeline.transforms.sec_filings.filing_entities import (
    build_filing_entity_records,
    check_entity_offsets,
)
from src.data_pipeline.transforms.sec_filings.filings import (
    RawSecHeader,
    read_raw_sec_header,
)
from src.utils.logger import get_logger
from src.utils.timer import timed_operation

logger = get_logger(__name__)

if TYPE_CHECKING:
    from src.data_pipeline.pipelines.sec_filings.silver_stages import StageContext

EntityGroups = Mapping[str, Sequence[FilingEntityRecord]]


@dataclass
class FilingEntitiesStageSummary:
    """Outcome of one `sec_filings.filing_entities` stage run.

    `filings_*` count parent filings and `entities_*` count entity rows, except
    `entities_failed`: the parent filings whose SEC header could not be read or
    parsed, each reported at its first error. `rejected` means nothing was
    written.
    """

    status: Literal["completed", "rejected"] = "rejected"
    filings_considered: int = 0
    filings_inserted: int = 0
    filings_skipped: int = 0
    filings_conflicted: int = 0
    entities_inserted: int = 0
    entities_skipped: int = 0
    entities_failed: int = 0


def _read_header(parent: FilingRecord, bronze: SecBronze) -> RawSecHeader:
    """Read only the SEC header of a parent's full submission.

    The filings stage of the same run has just verified the file's SHA-256, so
    the whole submission is not hashed again here.
    """

    path = bronze.path(parent.full_submission_path)
    if path.stat().st_size == 0:
        raise ValueError("Full submission is empty")
    return read_raw_sec_header(path)


def _parse_headers(
    parents: Sequence[FilingRecord],
    bronze: SecBronze,
    processed_at: datetime,
    summary: FilingEntitiesStageSummary,
) -> dict[str, list[FilingEntityRecord]]:
    """Build and offset-check the entity group of every parent filing."""

    parsed: dict[str, list[FilingEntityRecord]] = {}
    for parent in parents:
        try:
            header = _read_header(parent, bronze)
            records = build_filing_entity_records(parent, header, processed_at)
            check_entity_offsets(records, header)
        except (OSError, ValueError) as error:
            summary.entities_failed += 1
            logger.error(
                "filing_entities_invalid",
                filing_id=parent.filing_id,
                source_path=parent.full_submission_path,
                error=str(error),
            )
            continue
        parsed[parent.filing_id] = records
    logger.info(
        "filing_entity_blocks_parsed",
        filings=len(parsed),
        entities=sum(len(records) for records in parsed.values()),
    )
    return parsed


def _plan_inserts(
    parent_ids: set[str],
    parsed: EntityGroups,
    stored: EntityGroups,
    summary: FilingEntitiesStageSummary,
) -> list[FilingEntityRecord]:
    """Skip groups already stored exactly, flag conflicts, return new rows."""

    for filing_id in sorted(set(stored) - parent_ids):
        summary.filings_conflicted += 1
        logger.error(
            "filing_entities_conflict",
            filing_id=filing_id,
            reason="entities have no parent in sec_filings.filings",
        )
    new: list[FilingEntityRecord] = []
    for filing_id, records in parsed.items():
        existing = stored.get(filing_id)
        if existing is None:
            new.extend(records)
            continue
        conflict = group_difference(existing, records, "filing_entity_id", "entities")
        if conflict is None:
            summary.filings_skipped += 1
            summary.entities_skipped += len(existing)
        else:
            summary.filings_conflicted += 1
            logger.error(
                "filing_entities_conflict",
                filing_id=filing_id,
                source_path=records[0].source_path,
                reason=conflict,
            )
    logger.info(
        "filing_entities_skipped",
        filings=summary.filings_skipped,
        entities=summary.entities_skipped,
    )
    return new


def _verify_stored_groups(table: Table, parsed: EntityGroups) -> None:
    """Re-read the table: it must hold exactly the parsed group of every parent."""

    stored = read_filing_entity_groups(table)
    if set(stored) != set(parsed):
        raise ValueError(
            f"Stored entity groups for {len(stored)} filings; expected {len(parsed)}"
        )
    for filing_id, records in parsed.items():
        conflict = group_difference(
            stored[filing_id], records, "filing_entity_id", "entities"
        )
        if conflict is not None:
            raise ValueError(f"Entities of {filing_id} after commit: {conflict}")


def _run_filing_entities(
    catalog: Catalog,
    data_dir: Path,
    bronze: SecBronze,
    processed_at: datetime,
    summary: FilingEntitiesStageSummary,
) -> None:
    filings_table, _ = FILINGS_SPEC.open(catalog, data_dir)
    parents = sorted(
        read_filings(filings_table), key=lambda p: (p.filing_date, p.filing_id)
    )
    summary.filings_considered = len(parents)

    table, _ = FILING_ENTITIES_SPEC.open(catalog, data_dir)
    stored = read_filing_entity_groups(table)

    with timed_operation("filing_entities.parse", filings=len(parents)):
        parsed = _parse_headers(parents, bronze, processed_at, summary)
    with timed_operation("filing_entities.validate"):
        new = _plan_inserts(
            {parent.filing_id for parent in parents}, parsed, stored, summary
        )
    if summary.entities_failed or summary.filings_conflicted:
        return

    new.sort(key=lambda r: (r.filing_date, r.filing_id, r.entity_ordinal))
    with timed_operation("filing_entities.write", records=len(new)):
        append_verified(table, new, FILING_ENTITIES_ARROW_SCHEMA, "filing_entity_id")
    summary.filings_inserted = len({record.filing_id for record in new})
    summary.entities_inserted = len(new)
    logger.info(
        "filing_entities_inserted",
        filings=summary.filings_inserted,
        entities=summary.entities_inserted,
    )

    with timed_operation("filing_entities.verify"):
        _verify_stored_groups(table, parsed)
    summary.status = "completed"


def run_filing_entities(context: StageContext) -> FilingEntitiesStageSummary:
    """Record the entity-role blocks of every filing in `sec_filings.filings`.

    Every parent's SEC header is parsed (headers are small) and compared with
    the stored group: identical groups are skipped, new groups are appended in
    one commit, and any invalid header or differing stored group rejects the
    batch without writing.
    """

    summary = FilingEntitiesStageSummary()
    with open_silver_catalog(context.data_dir) as catalog:
        _run_filing_entities(
            catalog, context.data_dir, context.bronze, context.processed_at, summary
        )
    return summary
