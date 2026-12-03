from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from src.data_pipeline.contracts.ingestion import (
    FilingManifestEntry,
    IngestionRunRecord,
    MembershipStatus,
    UniverseMember,
)
from src.data_pipeline.storage.bronze import read_jsonl
from src.utils.logger import get_logger

logger = get_logger(__name__)
_COMPANY_LIMIT = TypeAdapter(int)

# A company with a previous clean sync is listed again from this many days
# before that sync's end: a downloader that returned nothing (throttled, error
# swallowed by the library) must not leave that window marked synced forever.
# Complete manifest filings in the overlap are skipped, not downloaded again.
OVERLAP_DAYS = 120


@dataclass(frozen=True)
class CompanySyncPlan:
    """Incremental membership and date range for one company."""

    cik: str
    membership: MembershipStatus
    sync_from: date | None  # None: no clean sync yet, use the full lookback


def load_manifest(path: Path) -> tuple[FilingManifestEntry, ...]:
    """Load and validate the append-only SEC filing manifest.

    Never rewritten: it decides which filings are downloaded again.
    """

    return tuple(FilingManifestEntry.model_validate(row) for row in read_jsonl(path))


class ManifestLedger:
    """The filing manifest in file order, indexed by company form."""

    def __init__(self, entries: Iterable[FilingManifestEntry]) -> None:
        self.entries: list[FilingManifestEntry] = []
        self._by_form: dict[tuple[str, str], list[FilingManifestEntry]] = {}
        self._latest_success: dict[tuple[str, str, str], FilingManifestEntry] = {}
        self.extend(entries)

    def extend(self, entries: Iterable[FilingManifestEntry]) -> None:
        """Append entries, as they are appended to the manifest file."""

        for entry in entries:
            self.entries.append(entry)
            self._by_form.setdefault((entry.cik, entry.form), []).append(entry)
            if entry.status == "success":
                key = (entry.cik, entry.form, entry.accession_number)
                self._latest_success[key] = entry

    def form_entries(self, cik: str, form: str) -> tuple[FilingManifestEntry, ...]:
        """Entries of one company form, in manifest order."""

        return tuple(self._by_form.get((cik, form), ()))

    def latest_success(
        self, cik: str, form: str, accession: str
    ) -> FilingManifestEntry | None:
        """The last success entry of one accession, if any."""

        return self._latest_success.get((cik, form, accession))


def _run_company_limit(payload: object) -> int | None:
    """`request.company_limit` as the run contract would read it, else None."""

    request = payload.get("request") if isinstance(payload, dict) else None
    if not isinstance(request, dict):
        return None
    try:
        return _COMPANY_LIMIT.validate_python(request.get("company_limit"))
    except ValidationError:
        return None


def load_usable_runs(
    runs_dir: Path, company_limit: int
) -> tuple[IngestionRunRecord, ...]:
    """Load completed or partial SEC runs for one universe size.

    Run files are incremental state, so a bad one must not be silently
    ignored when it could change this size's sync plan.

    Only files of this `company_limit` are validated: an invalid one raises.
    An invalid file of another size is skipped with a warning. A file whose
    size cannot be read (bad JSON, no `request.company_limit`) may be this
    size, so it raises too.
    """

    if not runs_dir.exists():
        return ()
    runs: list[IngestionRunRecord] = []
    for path in sorted(runs_dir.glob("run_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid SEC run metadata: {path}") from error
        run_limit = _run_company_limit(payload)
        if run_limit is None:
            raise ValueError(f"Invalid SEC run metadata: {path}")
        try:
            run = IngestionRunRecord.model_validate(payload)
        except ValidationError as error:
            if run_limit == company_limit:
                raise ValueError(f"Invalid SEC run metadata: {path}") from error
            logger.warning(
                "sec_run_metadata_invalid_skipped",
                path=str(path),
                run_company_limit=run_limit,
                company_limit=company_limit,
                errors=error.error_count(),
            )
            continue
        if (
            run.request.company_limit == company_limit
            and run.status in {"completed", "partial"}
            and run.finished_at is not None
        ):
            runs.append(run)
    return tuple(sorted(runs, key=lambda run: (run.finished_at, run.run_id)))


def _active_ciks(run: IngestionRunRecord) -> set[str]:
    return {company.cik for company in run.companies if company.membership != "exited"}


def _last_successful_sync(
    cik: str,
    runs: tuple[IngestionRunRecord, ...],
) -> date | None:
    for run in reversed(runs):
        for company in run.companies:
            if (
                company.cik == cik
                and company.membership != "exited"
                and company.failed == 0
            ):
                return company.sync_to
    return None


def _overlapped_sync_from(last_sync_to: date, lookback_start: date | None) -> date:
    """`last_sync_to - OVERLAP_DAYS`, not before `lookback_start`.

    The overlap never reaches past the lookback a new company gets; a gap
    since `last_sync_to` that is itself older is still filled, as before.
    """

    start = last_sync_to - timedelta(days=OVERLAP_DAYS)
    if lookback_start is not None:
        start = max(start, min(lookback_start, last_sync_to))
    return start


def classify_membership(
    members: tuple[UniverseMember, ...],
    prior_runs: tuple[IngestionRunRecord, ...],
    *,
    lookback_start: date | None = None,
) -> tuple[tuple[CompanySyncPlan, ...], tuple[str, ...]]:
    """Classify current members and companies that just exited the universe.

    `sync_from` of a company with a previous clean sync starts `OVERLAP_DAYS`
    before that sync's end, clamped to `lookback_start` (None: no clamp).
    """

    current_ciks = {member.cik for member in members}
    previous_active = _active_ciks(prior_runs[-1]) if prior_runs else set()
    ever_active = set().union(*(_active_ciks(run) for run in prior_runs))

    plans: list[CompanySyncPlan] = []
    for member in members:
        if member.cik in previous_active:
            membership: MembershipStatus = "unchanged"
        elif member.cik in ever_active:
            membership = "reentered"
        else:
            membership = "new"
        last_sync_to = _last_successful_sync(member.cik, prior_runs)
        plans.append(
            CompanySyncPlan(
                cik=member.cik,
                membership=membership,
                sync_from=(
                    None
                    if last_sync_to is None
                    else _overlapped_sync_from(last_sync_to, lookback_start)
                ),
            )
        )

    exited = tuple(sorted(previous_active - current_ciks))
    return tuple(plans), exited
