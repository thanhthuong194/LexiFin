from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Protocol

from pyiceberg.catalog import Catalog

from src.data_pipeline.pipelines.sec_filings.document_links import (
    DocumentLinksStageSummary,
    run_document_links,
)
from src.data_pipeline.pipelines.sec_filings.document_tables import (
    DocumentTablesStageSummary,
    run_document_tables,
)
from src.data_pipeline.pipelines.sec_filings.documents import (
    DocumentsStageSummary,
    run_documents,
)
from src.data_pipeline.pipelines.sec_filings.exhibit_index import (
    ExhibitIndexStageSummary,
    run_exhibit_index,
)
from src.data_pipeline.pipelines.sec_filings.filing_entities import (
    FilingEntitiesStageSummary,
    run_filing_entities,
)
from src.data_pipeline.pipelines.sec_filings.filings import run_filings
from src.data_pipeline.pipelines.sec_filings.narrative import (
    NarrativeStageSummary,
    run_narrative,
)
from src.data_pipeline.pipelines.sec_filings.xbrl_core import (
    XbrlCoreStageSummary,
    run_xbrl_core,
)
from src.data_pipeline.pipelines.sec_filings.xbrl_enrichment import (
    XbrlEnrichmentStageSummary,
    run_xbrl_enrichment,
)
from src.data_pipeline.pipelines.sec_filings.xbrl_facts import (
    XbrlFactsStageSummary,
    run_xbrl_facts,
)
from src.data_pipeline.pipelines.sec_filings.xbrl_linkbases import (
    XbrlLinkbasesStageSummary,
    run_xbrl_linkbases,
)
from src.data_pipeline.quality.sec_filings.silver_audit import (
    AuditOptions,
    audit_silver,
)
from src.data_pipeline.storage.bronze import SecBronze
from src.data_pipeline.storage.iceberg import SilverTableSpec, open_silver_catalog
from src.data_pipeline.storage.sec_filings.tables import (
    CONTENT_BLOCKS_SPEC,
    DOCUMENT_LINKS_SPEC,
    DOCUMENT_TABLE_CELLS_SPEC,
    DOCUMENT_TABLES_SPEC,
    DOCUMENTS_SPEC,
    EXHIBITS_SPEC,
    FILING_ENTITIES_SPEC,
    FILINGS_SPEC,
    SECTIONS_SPEC,
    XBRL_CONCEPTS_SPEC,
    XBRL_CONTEXTS_SPEC,
    XBRL_DIMENSIONS_SPEC,
    XBRL_FACT_FOOTNOTES_SPEC,
    XBRL_FACTS_SPEC,
    XBRL_INSTANCES_SPEC,
    XBRL_LABELS_SPEC,
    XBRL_NETWORKS_SPEC,
    XBRL_RELATIONSHIPS_SPEC,
    XBRL_UNITS_SPEC,
)
from src.data_pipeline.transforms.sec_filings.xbrl_processor import ProcessorSettings

# Statuses of a stage that let its dependents run: a table stage completed
# (written, or nothing to write) or the integrity audit passed.
SUCCEEDED = frozenset({"completed", "PASS", "WARN"})


class StageOutcome(Protocol):
    """The part of a stage's summary the pipeline reads."""

    @property
    def status(self) -> str: ...


@dataclass(frozen=True)
class StageContext:
    """What every stage of one run receives."""

    data_dir: Path
    bronze: SecBronze
    processed_at: datetime
    taxonomy: ProcessorSettings
    # How the integrity audit runs (its Bronze directory is `bronze`).
    audit: AuditOptions = field(default_factory=AuditOptions)


def _in_catalog[S: StageOutcome](
    new_summary: Callable[[], S], body: Callable[[Catalog, StageContext, S], None]
) -> Callable[[StageContext], StageOutcome]:
    """A stage that runs `body` on a fresh summary inside the open Silver catalog."""

    def run(context: StageContext) -> S:
        summary = new_summary()
        with open_silver_catalog(context.data_dir) as catalog:
            body(catalog, context, summary)
        return summary

    return run


@dataclass(frozen=True)
class SilverStage:
    """One step of the Bronze -> Silver pipeline.

    `dependencies` name the stages whose tables it reads, `owned_tables` the
    tables it writes. A stage reads only committed parent tables, so it can
    run in a later process than its dependencies.
    """

    name: str
    dependencies: tuple[str, ...]
    owned_tables: tuple[SilverTableSpec, ...]
    run: Callable[[StageContext], StageOutcome]


_TABLE_STAGES = (
    SilverStage(
        "filings",
        (),
        (FILINGS_SPEC,),
        run_filings,
    ),
    SilverStage(
        "documents",
        ("filings",),
        (DOCUMENTS_SPEC,),
        _in_catalog(DocumentsStageSummary, run_documents),
    ),
    SilverStage(
        "filing_entities",
        ("filings",),
        (FILING_ENTITIES_SPEC,),
        _in_catalog(FilingEntitiesStageSummary, run_filing_entities),
    ),
    SilverStage(
        "narrative",
        ("documents",),
        (SECTIONS_SPEC, CONTENT_BLOCKS_SPEC),
        _in_catalog(NarrativeStageSummary, run_narrative),
    ),
    SilverStage(
        "document_tables",
        ("documents", "narrative"),
        (DOCUMENT_TABLES_SPEC, DOCUMENT_TABLE_CELLS_SPEC),
        _in_catalog(DocumentTablesStageSummary, run_document_tables),
    ),
    SilverStage(
        "document_links",
        ("documents",),
        (DOCUMENT_LINKS_SPEC,),
        _in_catalog(DocumentLinksStageSummary, run_document_links),
    ),
    SilverStage(
        "exhibit_index",
        ("filings", "narrative", "document_tables", "document_links"),
        (EXHIBITS_SPEC,),
        _in_catalog(ExhibitIndexStageSummary, run_exhibit_index),
    ),
    SilverStage(
        "xbrl_core",
        ("filings", "documents"),
        (XBRL_INSTANCES_SPEC, XBRL_CONTEXTS_SPEC, XBRL_UNITS_SPEC),
        _in_catalog(XbrlCoreStageSummary, run_xbrl_core),
    ),
    SilverStage(
        "xbrl_facts",
        # Facts are aligned with the stored narrative blocks and table cells.
        ("documents", "narrative", "document_tables", "xbrl_core"),
        (XBRL_CONCEPTS_SPEC, XBRL_FACTS_SPEC),
        _in_catalog(XbrlFactsStageSummary, run_xbrl_facts),
    ),
    SilverStage(
        "xbrl_enrichment",
        ("documents", "xbrl_core", "xbrl_facts"),
        (XBRL_DIMENSIONS_SPEC, XBRL_FACT_FOOTNOTES_SPEC),
        _in_catalog(XbrlEnrichmentStageSummary, run_xbrl_enrichment),
    ),
    SilverStage(
        "xbrl_linkbases",
        ("documents", "xbrl_core", "xbrl_facts"),
        (XBRL_LABELS_SPEC, XBRL_NETWORKS_SPEC, XBRL_RELATIONSHIPS_SPEC),
        _in_catalog(XbrlLinkbasesStageSummary, run_xbrl_linkbases),
    ),
)
# The stages in run order; the read-only integrity audit of every table last.
SILVER_STAGES = (
    *_TABLE_STAGES,
    SilverStage(
        "integrity",
        tuple(stage.name for stage in _TABLE_STAGES),
        (),
        lambda c: audit_silver(
            c.data_dir,
            replace(c.audit, bronze_dir=c.bronze.root),
        ),
    ),
)


def check_stage_order(stages: Sequence[SilverStage]) -> None:
    """Raise ValueError unless `stages` is a valid run order.

    Names must be unique, every dependency must be an earlier stage, and
    each table must have one owner.
    """

    seen: set[str] = set()
    owners: dict[str, str] = {}
    for stage in stages:
        if stage.name in seen:
            raise ValueError(f"stage {stage.name!r} is registered twice")
        late = [name for name in stage.dependencies if name not in seen]
        if late:
            raise ValueError(
                f"stage {stage.name!r} depends on {late}, not run before it"
            )
        for spec in stage.owned_tables:
            owner = owners.setdefault(spec.identifier, stage.name)
            if owner != stage.name:
                raise ValueError(
                    f"{spec.identifier} is owned by {owner!r} and {stage.name!r}"
                )
        seen.add(stage.name)


check_stage_order(SILVER_STAGES)


def select_stages(
    stages: Sequence[SilverStage],
    from_stage: str | None = None,
    to_stage: str | None = None,
) -> tuple[SilverStage, ...]:
    """The stages from `from_stage` through `to_stage` (default: all), in run order.

    Raises ValueError for an unknown name or a `from_stage` after `to_stage`.
    """

    names = [stage.name for stage in stages]
    for name in (from_stage, to_stage):
        if name is not None and name not in names:
            raise ValueError(f"unknown stage {name!r}; stages are {names}")
    start = 0 if from_stage is None else names.index(from_stage)
    end = len(names) - 1 if to_stage is None else names.index(to_stage)
    if start > end:
        raise ValueError(f"stage {from_stage!r} runs after stage {to_stage!r}")
    return tuple(stages[start : end + 1])


def prerequisite_tables(
    stages: Sequence[SilverStage], selected: Sequence[SilverStage]
) -> tuple[SilverTableSpec, ...]:
    """Tables of the stages that `selected` depends on, directly or not, but does not run.

    They must already exist with their contract definition.
    """

    by_name = {stage.name: stage for stage in stages}
    chosen = {stage.name for stage in selected}
    needed: set[str] = set()
    pending = [name for stage in selected for name in stage.dependencies]
    while pending:
        name = pending.pop()
        if name not in chosen and name not in needed:
            needed.add(name)
            pending.extend(by_name[name].dependencies)
    return tuple(
        spec for stage in stages if stage.name in needed for spec in stage.owned_tables
    )
