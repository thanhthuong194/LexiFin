from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from src.data_pipeline.connectors.sec_filings.sec_edgar import (
    inspect_filing_directory,
)
from src.data_pipeline.contracts.ingestion import FilingManifestEntry, IngestionRequest
from src.data_pipeline.pipelines.sec_state import CompanySyncPlan, ManifestLedger
from src.data_pipeline.pipelines.sec_sync import (
    AccessionScan,
    Classification,
    Outcome,
    SecSyncContext,
    classify_accession,
    sync_company,
)
from src.data_pipeline.storage.bronze import FileHashCache, sha256_bytes

pytestmark = pytest.mark.unit

CIK = "0000320193"
ACCESSION = "0000320193-26-000001"
SUBMISSION = b"<SEC-HEADER>\nFILED AS OF DATE:\t\t20260115\n</SEC-HEADER>\n"
PRIMARY = b"<html><body>10-K</body></html>"


class _NoDownloader:
    def get(self, *args: Any, **kwargs: Any) -> int:
        raise AssertionError("no download expected")


@pytest.fixture
def context(tmp_path: Path) -> SecSyncContext:
    return SecSyncContext(
        request=IngestionRequest(company_limit=1, as_of_date=date(2026, 6, 30)),
        downloader=_NoDownloader(),
        source_root=tmp_path / "bronze" / "sec_filings",
        data_dir=tmp_path,
        manifest_path=tmp_path / "manifest.jsonl",
        run_id="run-now",
        hashes=FileHashCache(),
    )


def _accession_dir(
    context: SecSyncContext,
    accession: str = ACCESSION,
    *,
    submission: bytes | None = SUBMISSION,
    primary: bool = True,
) -> Path:
    directory = context.source_root / "sec-edgar-filings" / CIK / "10-K" / accession
    directory.mkdir(parents=True)
    if submission is not None:
        (directory / "full-submission.txt").write_bytes(submission)
    if primary:
        (directory / "primary-document.html").write_bytes(PRIMARY)
    return directory


def _scan(sync_from: date = date(2025, 1, 1), **sets: set[str]) -> AccessionScan:
    return AccessionScan(
        cik=CIK,
        form="10-K",
        sync_from=sync_from,
        complete_before=sets.get("complete_before", set()),
        eligible=sets.get("eligible", set()),
        known_success=sets.get("known_success", set()),
        changed=sets.get("changed", set()),
    )


def _as_of(context: SecSyncContext, as_of: date) -> SecSyncContext:
    return replace(context, request=IngestionRequest(company_limit=1, as_of_date=as_of))


def _success_entry(directory: Path, context: SecSyncContext) -> FilingManifestEntry:
    filing = inspect_filing_directory(directory, context.data_dir, context.hashes)
    return FilingManifestEntry(
        run_id="run-old",
        filing_id=f"{CIK}:10-K:{directory.name}",
        cik=CIK,
        accession_number=directory.name,
        form="10-K",
        filing_date=filing.filing_date,
        status="success",
        artifacts=filing.artifacts,
        recorded_at=datetime(2026, 1, 16, tzinfo=UTC),
    )


def _classify(
    directory: Path,
    scan: AccessionScan,
    context: SecSyncContext,
    ledger: ManifestLedger | None = None,
) -> Classification:
    return classify_accession(directory, scan, context, ledger or ManifestLedger([]))


def test_complete_and_eligible_is_skipped(context: SecSyncContext) -> None:
    directory = _accession_dir(context)
    scan = _scan(complete_before={ACCESSION}, eligible={ACCESSION})

    assert _classify(directory, scan, context) == Classification(Outcome.SKIPPED)


def test_complete_but_not_eligible_is_ignored(context: SecSyncContext) -> None:
    directory = _accession_dir(context)
    scan = _scan(complete_before={ACCESSION})

    assert _classify(directory, scan, context) == Classification(Outcome.IGNORED)


@pytest.mark.parametrize("submission", [None, b""], ids=["missing", "empty"])
def test_changed_uninspectable_directory_writes_failed_entry(
    context: SecSyncContext, submission: bytes | None
) -> None:
    directory = _accession_dir(context, submission=submission)
    scan = _scan(changed={ACCESSION})

    result = _classify(directory, scan, context)

    assert result.outcome is Outcome.WRITE_FAILED
    entry = result.entry
    assert entry is not None
    assert entry.run_id == "run-now"
    assert entry.filing_id == f"{CIK}:10-K:{ACCESSION}"
    assert entry.cik == CIK
    assert entry.accession_number == ACCESSION
    assert entry.status == "failed"
    assert entry.artifacts == ()
    assert entry.filing_date is None
    assert entry.error is not None
    assert "Missing or empty filing submission" in entry.error


class _BrokenDownloader:
    """Writes a 10-K accession folder without a submission."""

    def __init__(self, context: SecSyncContext) -> None:
        self.context = context

    def get(self, form: str, *args: Any, **kwargs: Any) -> int:
        if form != "10-K":
            return 0
        _accession_dir(self.context, submission=None)
        return 1


def test_failed_entry_is_counted_failed(context: SecSyncContext) -> None:
    context = replace(context, downloader=_BrokenDownloader(context))
    ledger = ManifestLedger([])

    result, _ = sync_company(
        plan=CompanySyncPlan(cik=CIK, membership="new", sync_from=None),
        sync_from=date(2025, 1, 1),
        context=context,
        manifest=ledger,
    )

    assert [entry.status for entry in ledger.entries] == ["failed"]
    assert (result.failed, result.downloaded) == (1, 0)


def test_unchanged_uninspectable_directory_is_ignored(
    context: SecSyncContext,
) -> None:
    directory = _accession_dir(context, submission=None)

    assert _classify(directory, _scan(), context) == Classification(Outcome.IGNORED)


@pytest.mark.parametrize(
    ("sync_from", "as_of"),
    [(date(2026, 1, 16), date(2026, 6, 30)), (date(2025, 1, 1), date(2026, 1, 14))],
    ids=["before_sync_from", "after_as_of"],
)
def test_filing_date_out_of_range_is_ignored(
    context: SecSyncContext, sync_from: date, as_of: date
) -> None:
    directory = _accession_dir(context)
    context = _as_of(context, as_of)
    scan = _scan(sync_from, changed={ACCESSION})

    assert _classify(directory, scan, context) == Classification(Outcome.IGNORED)


def test_range_bounds_are_inclusive(context: SecSyncContext) -> None:
    directory = _accession_dir(context)
    context = _as_of(context, date(2026, 1, 15))
    scan = _scan(date(2026, 1, 15), changed={ACCESSION})

    assert _classify(directory, scan, context).outcome is Outcome.WRITE_SUCCESS


@pytest.mark.parametrize(
    ("changed", "counts"),
    [({ACCESSION}, "downloaded"), (set(), None)],
    ids=["changed", "same"],
)
def test_complete_success_in_ledger_is_recovered(
    context: SecSyncContext, changed: set[str], counts: str | None
) -> None:
    directory = _accession_dir(context)
    ledger = ManifestLedger([_success_entry(directory, context)])
    scan = _scan(known_success={ACCESSION}, changed=changed)

    result = _classify(directory, scan, context, ledger)

    assert (result.outcome, result.entry) == (Outcome.RECOVERED, None)
    assert result.counts == counts


def test_known_success_incomplete_on_disk_and_unchanged_is_ignored(
    context: SecSyncContext,
) -> None:
    directory = _accession_dir(context)
    recorded = _success_entry(directory, context)
    (directory / "primary-document.html").write_bytes(PRIMARY + b"<!-- edit -->")
    ledger = ManifestLedger([recorded])

    assert _classify(
        directory, _scan(known_success={ACCESSION}), context, ledger
    ) == Classification(Outcome.IGNORED)


def test_known_success_redownloaded_with_other_bytes_writes_new_entry(
    context: SecSyncContext,
) -> None:
    # SEC appends a random <script> to primary-document.html on every download.
    directory = _accession_dir(context)
    recorded = _success_entry(directory, context)
    (directory / "primary-document.html").write_bytes(PRIMARY + b"<!-- edit -->")
    scan = _scan(known_success={ACCESSION}, changed={ACCESSION})

    result = _classify(directory, scan, context, ManifestLedger([recorded]))

    assert result.outcome is Outcome.WRITE_SUCCESS
    assert result.entry is not None
    assert result.entry.artifacts != recorded.artifacts


def test_new_filing_writes_success_entry(context: SecSyncContext) -> None:
    directory = _accession_dir(context)
    scan = _scan(changed={ACCESSION})

    result = _classify(directory, scan, context)

    assert result.outcome is Outcome.WRITE_SUCCESS
    assert result.counts == "downloaded"
    entry = result.entry
    assert entry is not None
    assert entry.run_id == "run-now"
    assert entry.filing_id == f"{CIK}:10-K:{ACCESSION}"
    assert entry.status == "success"
    assert entry.error is None
    assert entry.filing_date == date(2026, 1, 15)
    prefix = f"bronze/sec_filings/sec-edgar-filings/{CIK}/10-K/{ACCESSION}"
    assert [
        (a.role, a.relative_path, a.sha256, a.size_bytes) for a in entry.artifacts
    ] == [
        (
            "full_submission",
            f"{prefix}/full-submission.txt",
            sha256_bytes(SUBMISSION),
            len(SUBMISSION),
        ),
        (
            "primary_document",
            f"{prefix}/primary-document.html",
            sha256_bytes(PRIMARY),
            len(PRIMARY),
        ),
    ]
