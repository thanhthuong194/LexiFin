from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from src.data_pipeline.contracts.ingestion import (
    CompanySyncResult,
    IngestionRequest,
    IngestionRunRecord,
    MembershipStatus,
    UniverseMember,
)
from src.data_pipeline.pipelines.sec_state import OVERLAP_DAYS, classify_membership

pytestmark = pytest.mark.unit

CIK = "0000000001"


def _member(cik: str = CIK) -> UniverseMember:
    return UniverseMember(
        snapshot_id="snapshot",
        holdings_as_of_date=date(2026, 1, 15),
        rank=1,
        cik=cik,
        company_name="AAA Corp",
        primary_ticker="AAA",
        ticker_aliases=("AAA",),
        weight_pct=5.0,
    )


def _run(
    sync_to: date,
    membership: MembershipStatus = "unchanged",
    failed: int = 0,
) -> IngestionRunRecord:
    finished = datetime(sync_to.year, sync_to.month, sync_to.day, tzinfo=UTC)
    return IngestionRunRecord(
        run_id=f"run-{sync_to.isoformat()}",
        request=IngestionRequest(company_limit=1, as_of_date=sync_to),
        universe_snapshot_id="snapshot",
        input_hashes={},
        status="partial" if failed else "completed",
        started_at=finished,
        finished_at=finished,
        companies=(
            CompanySyncResult(
                cik=CIK, membership=membership, sync_to=sync_to, failed=failed
            ),
        ),
    )


def _sync_from(
    runs: tuple[IngestionRunRecord, ...], lookback_start: date | None = None
) -> date | None:
    plans, _exited = classify_membership(
        (_member(),), runs, lookback_start=lookback_start
    )
    return plans[0].sync_from


def test_previous_sync_restarts_overlap_days_before_its_end() -> None:
    sync_to = date(2026, 3, 31)

    assert OVERLAP_DAYS == 120
    assert _sync_from((_run(sync_to),)) == sync_to - timedelta(days=OVERLAP_DAYS)


def test_new_company_has_no_sync_from_so_it_uses_the_full_lookback() -> None:
    assert _sync_from((), lookback_start=date(2021, 4, 30)) is None


def test_failed_sync_is_not_a_start_point() -> None:
    clean, failed = date(2026, 1, 31), date(2026, 3, 31)
    runs = (_run(clean), _run(failed, failed=1))

    assert _sync_from(runs) == clean - timedelta(days=OVERLAP_DAYS)


def test_exited_record_is_ignored_for_a_reentered_company() -> None:
    active, exited = date(2026, 1, 31), date(2026, 2, 28)
    runs = (_run(active), _run(exited, membership="exited"))
    plans, _exited = classify_membership((_member(),), runs)

    assert plans[0].membership == "reentered"
    assert plans[0].sync_from == active - timedelta(days=OVERLAP_DAYS)


@pytest.mark.parametrize(
    ("sync_to", "lookback_start", "expected"),
    [
        # Overlap inside the lookback: unchanged.
        (date(2026, 3, 31), date(2025, 4, 30), date(2025, 12, 1)),
        # Overlap would reach past the lookback: clamped to its start.
        (date(2025, 6, 30), date(2025, 4, 30), date(2025, 4, 30)),
        # Previous sync ended before the lookback: the gap is still filled
        # from that end, with no overlap added.
        (date(2024, 6, 30), date(2025, 4, 30), date(2024, 6, 30)),
    ],
    ids=["inside", "clamped", "gap_before_lookback"],
)
def test_overlap_is_clamped_to_the_lookback_start(
    sync_to: date, lookback_start: date, expected: date
) -> None:
    assert _sync_from((_run(sync_to),), lookback_start) == expected
