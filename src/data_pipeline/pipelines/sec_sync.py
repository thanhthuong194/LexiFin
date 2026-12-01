from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import Enum, auto
from pathlib import Path
from time import perf_counter, time_ns
from typing import Any

from src.data_pipeline.connectors.sec_filings.sec_edgar import (
    FilingDownloader,
    FormDownloadRequest,
    download_form,
    filing_form_root,
    inspect_filing_directory,
    iter_accession_directories,
)
from src.data_pipeline.contracts.ingestion import (
    CompanySyncResult,
    FilingManifestEntry,
    FormType,
    IngestionRequest,
)
from src.data_pipeline.pipelines.sec_state import (
    CompanySyncPlan,
    ManifestLedger,
)
from src.data_pipeline.quality.sec_bronze import manifest_entry_is_complete
from src.data_pipeline.storage.bronze import FileHashCache, append_jsonl
from src.utils.logger import get_logger, log_context
from src.utils.timer import timed_operation

logger = get_logger(__name__)


def _folder_state(path: Path, hashes: FileHashCache) -> dict[str, tuple[int, str]]:
    if not path.exists():
        return {}
    return {
        file_path.relative_to(path).as_posix(): (
            file_path.stat().st_size,
            hashes.sha256(file_path),
        )
        for file_path in sorted(path.rglob("*"))
        if file_path.is_file()
    }


def _downloaded_bytes(
    before: dict[str, tuple[int, str]],
    after: dict[str, tuple[int, str]],
) -> int:
    return sum(
        size
        for path, (size, digest) in after.items()
        if before.get(path) != (size, digest)
    )


def _append_entries(
    manifest_path: Path,
    entries: list[FilingManifestEntry],
) -> None:
    if not entries:
        return
    with timed_operation("manifest.write", entries=len(entries)):
        for entry in entries:
            append_jsonl(manifest_path, entry)


@dataclass(frozen=True)
class SecSyncContext:
    """Run-wide inputs shared by every company sync."""

    request: IngestionRequest
    downloader: FilingDownloader
    source_root: Path
    data_dir: Path
    manifest_path: Path
    run_id: str
    hashes: FileHashCache


@dataclass
class _CompanyProgress:
    """Totals and manifest view accumulated while one company syncs.

    Updated in place, so a failure part-way through still reports everything
    counted before it.
    """

    manifest: ManifestLedger
    effective_sync_from: date
    discovered: int = 0
    downloaded: int = 0
    skipped: int = 0
    failed: int = 0
    downloaded_bytes: int = 0


@dataclass(frozen=True)
class _FormScan:
    """Accession sets that decide how each downloaded directory is recorded."""

    cik: str
    form: FormType
    sync_from: date
    complete_before: set[str]
    eligible: set[str]
    known_success: set[str]
    changed: set[str]


class _Outcome(Enum):
    """What one accession directory adds to the manifest."""

    IGNORED = auto()
    SKIPPED = auto()  # complete in the manifest and in range: counted skipped
    RECOVERED = auto()  # on disk as a complete success entry already records
    WRITE_FAILED = auto()
    WRITE_SUCCESS = auto()


def _entry(
    scan: _FormScan, context: SecSyncContext, accession: str, **fields: Any
) -> FilingManifestEntry:
    return FilingManifestEntry(
        run_id=context.run_id,
        filing_id=f"{scan.cik}:{scan.form}:{accession}",
        cik=scan.cik,
        accession_number=accession,
        form=scan.form,
        recorded_at=datetime.now(UTC),
        **fields,
    )


def _decide(  # noqa: PLR0911  # one return per outcome branch
    directory: Path,
    scan: _FormScan,
    context: SecSyncContext,
    manifest: ManifestLedger,
) -> tuple[_Outcome, FilingManifestEntry | None]:
    """Classify one accession directory; WRITE_* outcomes carry the entry."""

    accession = directory.name
    if accession in scan.complete_before:
        return (
            _Outcome.SKIPPED if accession in scan.eligible else _Outcome.IGNORED
        ), None
    try:
        filing = inspect_filing_directory(directory, context.data_dir, context.hashes)
    except (OSError, ValueError) as error:
        if accession not in scan.changed:
            return _Outcome.IGNORED, None
        failed = _entry(scan, context, accession, status="failed", error=str(error))
        return _Outcome.WRITE_FAILED, failed

    if (
        filing.filing_date is not None
        and not scan.sync_from <= filing.filing_date <= context.request.as_of_date
    ):
        return _Outcome.IGNORED, None
    existing_success = manifest.latest_success(scan.cik, scan.form, accession)
    if existing_success is not None and manifest_entry_is_complete(
        existing_success, context.data_dir, context.hashes
    ):
        return _Outcome.RECOVERED, None
    if accession in scan.known_success and accession not in scan.changed:
        return _Outcome.IGNORED, None
    return _Outcome.WRITE_SUCCESS, _entry(
        scan,
        context,
        accession,
        status="success",
        filing_date=filing.filing_date,
        artifacts=filing.artifacts,
    )


def _accession_entry(
    directory: Path,
    scan: _FormScan,
    context: SecSyncContext,
    progress: _CompanyProgress,
) -> FilingManifestEntry | None:
    """Count and log one accession directory; return the entry to append."""

    accession = directory.name
    outcome, entry = _decide(directory, scan, context, progress.manifest)
    match outcome:
        case _Outcome.SKIPPED:
            logger.info(
                "filing_skipped",
                accession_number=accession,
                reason="complete_manifest_entry",
            )
        case _Outcome.WRITE_FAILED:
            progress.failed += 1
            error = entry.error if entry is not None else None
            logger.error("filing_failed", accession_number=accession, error=error)
        case _Outcome.RECOVERED | _Outcome.WRITE_SUCCESS:
            if accession in scan.changed:
                progress.downloaded += 1
            recovered = {"recovered": True} if outcome is _Outcome.RECOVERED else {}
            logger.info("filing_downloaded", accession_number=accession, **recovered)
    return entry


def _recovery_dates(
    entries: tuple[FilingManifestEntry, ...], context: SecSyncContext
) -> list[date]:
    """Filing dates of success entries whose files no longer match disk."""

    return [
        entry.filing_date
        for entry in entries
        if entry.status == "success"
        and entry.filing_date is not None
        and not manifest_entry_is_complete(entry, context.data_dir, context.hashes)
    ]


def _download(
    form_root: Path,
    request: FormDownloadRequest,
    complete_before: set[str],
    context: SecSyncContext,
) -> tuple[int, dict[str, tuple[int, str]], dict[str, tuple[int, str]]]:
    """Download one form; return the reported count and folder state around it."""

    before_state = _folder_state(form_root, context.hashes)
    started_ns = time_ns()
    try:
        with timed_operation("sec.download"):
            reported_downloaded = download_form(
                context.downloader, request, accession_numbers_to_skip=complete_before
            )
    finally:  # a failed download may still have written files
        context.hashes.forget_changed_since(started_ns)
    return reported_downloaded, before_state, _folder_state(form_root, context.hashes)


def _sync_form(
    form: FormType,
    plan: CompanySyncPlan,
    sync_from: date,
    context: SecSyncContext,
    progress: _CompanyProgress,
) -> None:
    as_of_date = context.request.as_of_date
    entries = progress.manifest.form_entries(plan.cik, form)
    form_sync_from = min([sync_from, *_recovery_dates(entries, context)])
    progress.effective_sync_from = min(progress.effective_sync_from, form_sync_from)
    complete_before = {
        entry.accession_number
        for entry in entries
        if manifest_entry_is_complete(entry, context.data_dir, context.hashes)
    }
    eligible_accessions = {
        entry.accession_number
        for entry in entries
        if entry.accession_number in complete_before
        and entry.filing_date is not None
        and form_sync_from <= entry.filing_date <= as_of_date
    }
    reported_downloaded, before_state, after_state = _download(
        filing_form_root(context.source_root, plan.cik, form),
        FormDownloadRequest(
            cik=plan.cik, form=form, after=form_sync_from, before=as_of_date
        ),
        complete_before,
        context,
    )
    progress.downloaded_bytes += _downloaded_bytes(before_state, after_state)
    progress.skipped += len(eligible_accessions)
    progress.discovered += reported_downloaded + len(eligible_accessions)

    scan = _FormScan(
        cik=plan.cik,
        form=form,
        sync_from=form_sync_from,
        complete_before=complete_before,
        eligible=eligible_accessions,
        known_success={
            entry.accession_number for entry in entries if entry.status == "success"
        },
        changed={
            relative_path.split("/", maxsplit=1)[0]
            for relative_path, signature in after_state.items()
            if before_state.get(relative_path) != signature
        },
    )
    new_entries: list[FilingManifestEntry] = []
    for directory in iter_accession_directories(context.source_root, plan.cik, form):
        entry = _accession_entry(directory, scan, context, progress)
        if entry is not None:
            new_entries.append(entry)

    _append_entries(context.manifest_path, new_entries)
    progress.manifest.extend(new_entries)


def sync_company(
    *,
    plan: CompanySyncPlan,
    sync_from: date,
    context: SecSyncContext,
    manifest: ManifestLedger,
) -> tuple[CompanySyncResult, int]:
    """Synchronize all requested forms for one universe company.

    New manifest entries are appended to `manifest` as they are written.
    """

    started = perf_counter()
    progress = _CompanyProgress(manifest=manifest, effective_sync_from=sync_from)

    logger.info("company_sync_started", membership=plan.membership, sync_from=sync_from)
    try:
        for form in context.request.forms:
            with log_context(form=form):
                _sync_form(form, plan, sync_from, context, progress)
    # Any error, including the downloader library's own, fails only this
    # company: counted and logged, and the run goes on to the next one.
    except Exception as error:
        progress.failed += 1
        logger.exception(
            "company_sync_failed", error=str(error), error_type=type(error).__name__
        )

    result = CompanySyncResult(
        cik=plan.cik,
        membership=plan.membership,
        sync_from=progress.effective_sync_from,
        sync_to=context.request.as_of_date,
        discovered=progress.discovered,
        downloaded=progress.downloaded,
        skipped=progress.skipped,
        failed=progress.failed,
        duration_seconds=perf_counter() - started,
    )
    logger.info(
        "company_sync_completed",
        downloaded=progress.downloaded,
        skipped=progress.skipped,
        failed=progress.failed,
    )
    return result, progress.downloaded_bytes
