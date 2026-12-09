from __future__ import annotations

import multiprocessing
import os
import signal
import time
from collections.abc import Callable, Iterator
from datetime import date
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from src.data_pipeline.connectors.sec_filings.sec_download_worker import (
    DeadlineDownloader,
)
from src.data_pipeline.contracts.ingestion import IngestionRequest
from src.data_pipeline.pipelines import sec_edgar
from src.data_pipeline.pipelines.sec_edgar import (
    INGEST_LOCK_NAME,
    IngestLockedError,
    IngestTerminatedError,
    SourceAdapters,
    _years_before,
    ingest_lock,
    run_sec_edgar,
)
from tests.sec_bronze_support import holdings, run_records, sources

pytestmark = pytest.mark.unit

# Unmapped and below the top-2 cut: warned about, not a rejection.
HOLDINGS = holdings({"AAA": 5.0, "BBB": 4.0, "ZZZ": 3.0})
REQUEST = IngestionRequest(company_limit=2, as_of_date=date(2026, 1, 31))


@pytest.mark.parametrize(
    ("value", "years", "expected"),
    [
        (date(2024, 2, 29), 1, date(2023, 2, 28)),
        (date(2024, 2, 29), 3, date(2021, 2, 28)),
        (date(2024, 2, 29), 4, date(2020, 2, 29)),
        (date(2026, 1, 31), 5, date(2021, 1, 31)),
        (date(2025, 12, 31), 1, date(2024, 12, 31)),
    ],
)
def test_years_before_clamps_leap_day(value: date, years: int, expected: date) -> None:
    assert _years_before(value, years) == expected


def _sources(**overrides: Callable[..., Any]) -> SourceAdapters:
    return sources(ivv_fetcher=lambda: HOLDINGS, **overrides)


def test_fetch_failure_writes_a_failed_run_record_and_reraises(
    tmp_path: Path,
) -> None:
    def broken_tickers(_company: str, _email: str) -> bytes:
        raise RuntimeError("SEC unavailable")

    with pytest.raises(RuntimeError, match="SEC unavailable"):
        run_sec_edgar(
            REQUEST,
            tmp_path,
            "LexiFin",
            "test@example.com",
            sources=_sources(ticker_fetcher=broken_tickers),
        )

    [record] = run_records(tmp_path)
    assert record["status"] == "failed"
    assert record["finished_at"] is not None
    assert record["duration_seconds"] >= 0
    assert record["companies"] == []
    # The IVV hash was taken before the failure; the snapshot id was not.
    assert list(record["input_hashes"]) == ["ivv_holdings.csv"]
    assert record["universe_snapshot_id"] == ""
    assert not (tmp_path / "bronze/sec_filings/universe_snapshots").exists()


def test_interrupt_during_sync_writes_a_failed_run_record(
    tmp_path: Path,
) -> None:
    class FailsOnSecondCompany:
        def get(self, form: str, ticker_or_cik: str, **_kwargs: Any) -> int:
            if ticker_or_cik == "0000000002":
                raise KeyboardInterrupt  # not caught per company
            return 0

    with pytest.raises(KeyboardInterrupt):
        run_sec_edgar(
            REQUEST,
            tmp_path,
            "LexiFin",
            "test@example.com",
            sources=_sources(
                downloader_factory=lambda *_: FailsOnSecondCompany(),
            ),
        )

    [record] = run_records(tmp_path)
    assert record["status"] == "failed"
    assert record["finished_at"] is not None
    # The first company finished before the interrupt.
    assert [company["cik"] for company in record["companies"]] == ["0000000001"]
    with sec_edgar.ingest_lock(tmp_path):  # released
        pass


def test_interrupt_after_the_final_record_keeps_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_info = sec_edgar.logger.info

    def interrupted_info(event: str, **kwargs: Any) -> Any:
        if event == "run_completed":
            raise KeyboardInterrupt
        return real_info(event, **kwargs)

    monkeypatch.setattr(sec_edgar.logger, "info", interrupted_info)

    with pytest.raises(KeyboardInterrupt):
        run_sec_edgar(
            REQUEST, tmp_path, "LexiFin", "test@example.com", sources=_sources()
        )

    [record] = run_records(tmp_path)
    assert record["status"] == "completed"


def test_late_failure_records_progress_and_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_check(*_args: Any) -> None:
        raise ValueError("manifest check failed")

    monkeypatch.setattr(sec_edgar, "validate_manifest", broken_check)

    with pytest.raises(ValueError, match="manifest check failed"):
        run_sec_edgar(
            REQUEST, tmp_path, "LexiFin", "test@example.com", sources=_sources()
        )

    [record] = run_records(tmp_path)
    assert record["status"] == "failed"
    assert record["universe_snapshot_id"] != ""
    assert sorted(record["input_hashes"]) == [
        "company_tickers.json",
        "ivv_holdings.csv",
    ]
    assert [company["cik"] for company in record["companies"]] == [
        "0000000001",
        "0000000002",
    ]


def test_unmapped_ticker_is_logged_and_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    warnings: list[tuple[str, dict[str, Any]]] = []
    real_warning = sec_edgar.logger.warning

    def spy(event: str, **kwargs: Any) -> Any:
        warnings.append((event, kwargs))
        return real_warning(event, **kwargs)

    monkeypatch.setattr(sec_edgar.logger, "warning", spy)

    run = run_sec_edgar(
        REQUEST, tmp_path, "LexiFin", "test@example.com", sources=_sources()
    )

    assert run.status == "completed"
    assert [company.cik for company in run.companies] == ["0000000001", "0000000002"]
    assert ("ticker_mapping_missing", {"ticker": "ZZZ"}) in warnings


def test_missing_sec_identity_is_rejected_before_any_io(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="SEC_COMPANY_NAME and SEC_EMAIL"):
        run_sec_edgar(REQUEST, tmp_path, "LexiFin", " ", sources=_sources())
    assert list(tmp_path.iterdir()) == []


# Runs in the spawned worker, so it is a module-level class (picklable).
class SignalsParentFake:
    """No filings for the first company; signals the ingest on the second."""

    def __init__(self, signum: int) -> None:
        self.signum = signum

    def get(  # mirrors FilingDownloader.get
        self,
        form: str,
        ticker_or_cik: str,
        *,
        after: date,
        before: date,
        include_amends: bool,
        download_details: bool,
        accession_numbers_to_skip: set[str],
    ) -> int:
        if ticker_or_cik == "0000000002":
            os.kill(os.getppid(), self.signum)
            time.sleep(1.0)  # still downloading when the parent stops
        return 0


def _sentinel_handler(_signum: int, _frame: Any) -> None:
    raise AssertionError("the run's own handler must be active")


@pytest.fixture
def sigterm_sentinel() -> Iterator[None]:
    """A known SIGTERM handler before the run, to check it is restored."""

    original = signal.signal(signal.SIGTERM, _sentinel_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, original)


def _assert_stopped_cleanly(data_dir: Path) -> None:
    [record] = run_records(data_dir)
    assert record["status"] == "failed"
    assert record["finished_at"] is not None
    assert [company["cik"] for company in record["companies"]] == ["0000000001"]
    with ingest_lock(data_dir):  # released: a new run could start
        pass
    assert multiprocessing.active_children() == []
    assert signal.getsignal(signal.SIGTERM) is _sentinel_handler


@pytest.mark.usefixtures("sigterm_sentinel")
@pytest.mark.parametrize(
    ("signum", "expected"),
    [
        (signal.SIGINT, KeyboardInterrupt),
        (signal.SIGTERM, IngestTerminatedError),
    ],
)
def test_signal_during_worker_download_stops_the_run_cleanly(
    tmp_path: Path, signum: int, expected: type[BaseException]
) -> None:
    def factory(_company: str, _email: str, root: Path) -> DeadlineDownloader:
        return DeadlineDownloader(
            partial(SignalsParentFake, signum), root, timeout_seconds=30.0
        )

    with pytest.raises(expected):
        run_sec_edgar(
            REQUEST,
            tmp_path,
            "LexiFin",
            "test@example.com",
            sources=sources(downloader_factory=factory),
        )

    _assert_stopped_cleanly(tmp_path)


@pytest.mark.usefixtures("sigterm_sentinel")
def test_sigterm_in_the_main_process_stops_the_run_cleanly(tmp_path: Path) -> None:
    class TerminatedOnSecondCompany:
        def get(self, _form: str, ticker_or_cik: str, **_kwargs: Any) -> int:
            if ticker_or_cik == "0000000002":
                os.kill(os.getpid(), signal.SIGTERM)
            return 0

    with pytest.raises(IngestTerminatedError, match="terminated by SIGTERM"):
        run_sec_edgar(
            REQUEST,
            tmp_path,
            "LexiFin",
            "test@example.com",
            sources=sources(downloader_factory=lambda *_: TerminatedOnSecondCompany()),
        )

    _assert_stopped_cleanly(tmp_path)


def test_signals_are_held_while_the_failed_record_is_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        sec_edgar.logger,
        "warning",
        lambda event, **kwargs: warnings.append((event, kwargs)),
    )
    before = signal.getsignal(signal.SIGINT)

    with sec_edgar._interrupts_held():
        os.kill(os.getpid(), signal.SIGINT)
        os.kill(os.getpid(), signal.SIGTERM)

    assert signal.getsignal(signal.SIGINT) is before
    assert warnings == [
        ("run_signal_ignored_while_failing", {"signals": ["SIGINT", "SIGTERM"]})
    ]


def test_second_lock_on_the_same_data_dir_fails_until_released(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    with ingest_lock(data_dir):
        # flock is per open file description: a second open conflicts even
        # in the same process, as a second ingest process would.
        with (
            pytest.raises(IngestLockedError, match=f"pid {os.getpid()}"),
            ingest_lock(data_dir),
        ):
            pass
        with ingest_lock(tmp_path / "other"):  # another data dir is independent
            pass
    with ingest_lock(data_dir):
        pass
    assert (data_dir / INGEST_LOCK_NAME).read_text() == f"{os.getpid()}\n"


def test_run_while_locked_writes_nothing(tmp_path: Path) -> None:
    def never_called(*_args: object) -> bytes:
        raise AssertionError("no source may be read while another ingest runs")

    sources = SourceAdapters(
        ivv_fetcher=never_called,
        ticker_fetcher=never_called,
        downloader_factory=never_called,  # type: ignore[arg-type]
    )
    with ingest_lock(tmp_path), pytest.raises(IngestLockedError, match="running on"):
        run_sec_edgar(
            IngestionRequest(
                company_limit=1, as_of_date=date(2026, 1, 31), lookback_years=1
            ),
            tmp_path,
            "LexiFin",
            "test@example.com",
            sources=sources,
        )
    assert [path.name for path in tmp_path.rglob("*")] == [INGEST_LOCK_NAME]
