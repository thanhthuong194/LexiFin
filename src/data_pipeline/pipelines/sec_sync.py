from __future__ import annotations

import stat
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from enum import Enum, auto
from pathlib import Path
from time import perf_counter, time_ns
from typing import Literal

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
    FilingStatus,
    FormType,
    IngestionRequest,
    RawArtifact,
)
from src.data_pipeline.pipelines.sec_state import (
    CompanySyncPlan,
    ManifestLedger,
)
from src.data_pipeline.quality.sec_bronze import manifest_entry_is_complete
from src.data_pipeline.storage.bronze import FileHashCache, append_jsonl_many
from src.utils.logger import get_logger, log_context
from src.utils.timer import timed_operation

logger = get_logger(__name__)


def _folder_state(path: Path, hashes: FileHashCache) -> dict[str, tuple[int, str]]:
    """Size and SHA-256 of every regular file under `path`.

    Both snapshots around a download hash: a file the downloader rewrites with
    the same bytes must not count as changed, which needs its digest from
    before. That costs little: files of complete entries are cache hits (just
    checked against the manifest), and `inspect_filing_directory` reuses the
    digests of the rest after the download while their stat is unchanged.
    """

    state: dict[str, tuple[int, str]] = {}
    if not path.exists():
        return state
    # walk() tells directories from d_type, so only files are stat'ed, once
    # each; like rglob("*"), it does not descend into symlinked directories.
    files = sorted(
        directory / name for directory, _, names in path.walk() for name in names
    )
    for file_path in files:
        try:  # Path.is_file() is False on any OSError
            info = file_path.stat()
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode):
            state[file_path.relative_to(path).as_posix()] = (
                info.st_size,
                hashes.sha256(file_path),
            )
    return state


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
        append_jsonl_many(manifest_path, entries)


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
    """Counters and manifest view of one company sync.

    Updated in place, so a company that fails part-way still reports what it
    counted before the error.
    """

    manifest: ManifestLedger
    effective_sync_from: date
    discovered: int = 0
    downloaded: int = 0
    skipped: int = 0
    failed: int = 0
    downloaded_bytes: int = 0


@dataclass(frozen=True)
class AccessionScan:
    """What one form's manifest and download say about its accessions."""

    cik: str
    form: FormType
    sync_from: date
    complete_before: set[str]  # complete in the manifest before the download
    eligible: set[str]  # of those, filed in sync_from..as_of: counted skipped
    known_success: set[str]  # any success entry, complete or not
    changed: set[str] = field(default_factory=set)  # files changed by the download


class Outcome(Enum):
    IGNORED = auto()
    SKIPPED = auto()
    RECOVERED = auto()
    WRITE_FAILED = auto()
    WRITE_SUCCESS = auto()


@dataclass(frozen=True)
class Classification:
    outcome: Outcome
    entry: FilingManifestEntry | None = None  # to append; WRITE_* only
    counts: Literal["downloaded", "failed"] | None = None  # company counter +1


def _entry(  # noqa: PLR0913  # one keyword per manifest entry field
    scan: AccessionScan,
    context: SecSyncContext,
    accession: str,
    *,
    status: FilingStatus,
    filing_date: date | None = None,
    artifacts: tuple[RawArtifact, ...] = (),
    error: str | None = None,
) -> FilingManifestEntry:
    return FilingManifestEntry(
        run_id=context.run_id,
        filing_id=f"{scan.cik}:{scan.form}:{accession}",
        cik=scan.cik,
        accession_number=accession,
        form=scan.form,
        status=status,
        filing_date=filing_date,
        artifacts=artifacts,
        error=error,
        recorded_at=datetime.now(UTC),
    )


def classify_accession(  # noqa: PLR0911  # one return per branch
    directory: Path,
    scan: AccessionScan,
    context: SecSyncContext,
    manifest: ManifestLedger,
) -> Classification:
    """Decide what one accession directory adds to the manifest and counters.

    First match wins:

    condition                                 outcome        counts
    complete before download, in range        SKIPPED        - (skipped, up front)
    complete before download, out of range    IGNORED        -
    unreadable, changed by the download       WRITE_FAILED   failed
    unreadable, unchanged                     IGNORED        -
    filing date outside sync_from..as_of      IGNORED        -
    a success entry matches disk again        RECOVERED      downloaded if changed
    known success, unchanged, disk differs    IGNORED        -
    otherwise (new, or new bytes)             WRITE_SUCCESS  downloaded if changed

    The manifest is append-only, so only WRITE_* add entries. A drifted file
    this run did not download is not recorded: its filing date widened the
    sync window so the downloader fetches it again (`_recovery_dates`).
    """

    accession = directory.name
    if accession in scan.complete_before:
        if accession in scan.eligible:
            return Classification(Outcome.SKIPPED)
        return Classification(Outcome.IGNORED)
    changed = accession in scan.changed
    try:
        filing = inspect_filing_directory(directory, context.data_dir, context.hashes)
    except (OSError, ValueError) as error:
        if not changed:
            return Classification(Outcome.IGNORED)
        failed = _entry(scan, context, accession, status="failed", error=str(error))
        return Classification(Outcome.WRITE_FAILED, failed, "failed")

    if (
        filing.filing_date is not None
        and not scan.sync_from <= filing.filing_date <= context.request.as_of_date
    ):
        return Classification(Outcome.IGNORED)
    downloaded: Literal["downloaded"] | None = "downloaded" if changed else None
    existing_success = manifest.latest_success(scan.cik, scan.form, accession)
    if existing_success is not None and manifest_entry_is_complete(
        existing_success, context.data_dir, context.hashes
    ):
        return Classification(Outcome.RECOVERED, None, downloaded)
    if accession in scan.known_success and not changed:
        return Classification(Outcome.IGNORED)
    success = _entry(
        scan,
        context,
        accession,
        status="success",
        filing_date=filing.filing_date,
        artifacts=filing.artifacts,
    )
    return Classification(Outcome.WRITE_SUCCESS, success, downloaded)


def _record_accession(
    directory: Path,
    scan: AccessionScan,
    context: SecSyncContext,
    progress: _CompanyProgress,
) -> FilingManifestEntry | None:
    """Count and log one accession directory; return the entry to append."""

    accession = directory.name
    result = classify_accession(directory, scan, context, progress.manifest)
    if result.counts == "downloaded":
        progress.downloaded += 1
    elif result.counts == "failed":
        progress.failed += 1
    match result.outcome:
        case Outcome.SKIPPED:
            logger.info(
                "filing_skipped",
                accession_number=accession,
                reason="complete_manifest_entry",
            )
        case Outcome.WRITE_FAILED:
            error = result.entry.error if result.entry is not None else None
            logger.error("filing_failed", accession_number=accession, error=error)
        case Outcome.RECOVERED | Outcome.WRITE_SUCCESS:
            recovered = (
                {"recovered": True} if result.outcome is Outcome.RECOVERED else {}
            )
            logger.info("filing_downloaded", accession_number=accession, **recovered)
    return result.entry


def _scan_manifest(
    cik: str,
    form: FormType,
    sync_from: date,
    context: SecSyncContext,
    manifest: ManifestLedger,
) -> AccessionScan:
    """Accession sets from the manifest, before the download.

    A success entry whose files no longer match disk moves the window back to
    its filing date, so the downloader fetches that filing again.
    """

    entries = manifest.form_entries(cik, form)
    complete = [
        manifest_entry_is_complete(entry, context.data_dir, context.hashes)
        for entry in entries
    ]
    form_sync_from = min([sync_from, *_recovery_dates(entries, complete)])
    complete_before = {
        entry.accession_number
        for entry, is_complete in zip(entries, complete, strict=True)
        if is_complete
    }
    return AccessionScan(
        cik=cik,
        form=form,
        sync_from=form_sync_from,
        complete_before=complete_before,
        eligible={
            entry.accession_number
            for entry in entries
            if entry.accession_number in complete_before
            and entry.filing_date is not None
            and form_sync_from <= entry.filing_date <= context.request.as_of_date
        },
        known_success={
            entry.accession_number for entry in entries if entry.status == "success"
        },
    )


def _recovery_dates(
    entries: tuple[FilingManifestEntry, ...], complete: list[bool]
) -> list[date]:
    """Filing dates of success entries whose files no longer match disk."""

    return [
        entry.filing_date
        for entry, is_complete in zip(entries, complete, strict=True)
        if entry.status == "success"
        and entry.filing_date is not None
        and not is_complete
    ]


def _download(
    scan: AccessionScan, context: SecSyncContext
) -> tuple[int, dict[str, tuple[int, str]], dict[str, tuple[int, str]]]:
    """Download one form; return the reported count and folder state around it.

    Complete accessions are skipped, so Bronze files are never rewritten.
    """

    form_root = filing_form_root(context.source_root, scan.cik, scan.form)
    request = FormDownloadRequest(
        cik=scan.cik,
        form=scan.form,
        after=scan.sync_from,
        before=context.request.as_of_date,
    )
    before_state = _folder_state(form_root, context.hashes)
    started_ns = time_ns()
    try:
        with timed_operation("sec.download"):
            reported_downloaded = download_form(
                context.downloader,
                request,
                accession_numbers_to_skip=scan.complete_before,
            )
    finally:  # a failed download may still have written files
        context.hashes.forget_changed_since(started_ns)
    return reported_downloaded, before_state, _folder_state(form_root, context.hashes)


def _changed_accessions(
    before: dict[str, tuple[int, str]], after: dict[str, tuple[int, str]]
) -> set[str]:
    return {
        relative_path.split("/", maxsplit=1)[0]
        for relative_path, signature in after.items()
        if before.get(relative_path) != signature
    }


def _sync_form(
    form: FormType,
    plan: CompanySyncPlan,
    sync_from: date,
    context: SecSyncContext,
    progress: _CompanyProgress,
) -> None:
    scan = _scan_manifest(plan.cik, form, sync_from, context, progress.manifest)
    progress.effective_sync_from = min(progress.effective_sync_from, scan.sync_from)

    reported_downloaded, before, after = _download(scan, context)
    scan = replace(scan, changed=_changed_accessions(before, after))
    progress.downloaded_bytes += _downloaded_bytes(before, after)
    progress.skipped += len(scan.eligible)
    progress.discovered += reported_downloaded + len(scan.eligible)

    directories = iter_accession_directories(context.source_root, plan.cik, form)
    new_entries = [
        entry
        for directory in directories
        if (entry := _record_accession(directory, scan, context, progress)) is not None
    ]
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
