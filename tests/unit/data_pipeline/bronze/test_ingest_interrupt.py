"""Ctrl-C / SIGTERM mid-run: failed run record, lock released, worker stopped."""

from __future__ import annotations

import json
import multiprocessing
import os
import signal
import time
from collections.abc import Iterator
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
    IngestTerminatedError,
    SourceAdapters,
    ingest_lock,
    run_sec_edgar,
)

pytestmark = pytest.mark.unit

HOLDINGS = (
    b'"Fund Holdings as of","Jan 15, 2026"\n'
    b'"Ticker","Name","Asset Class","Weight (%)"\n'
    b'"AAA","AAA Corp","Equity","5.0"\n'
    b'"BBB","BBB Corp","Equity","4.0"\n'
)
TICKERS = json.dumps(
    {
        "0": {"cik_str": 1, "ticker": "AAA", "title": "AAA Corp"},
        "1": {"cik_str": 2, "ticker": "BBB", "title": "BBB Corp"},
    }
).encode()
REQUEST = IngestionRequest(company_limit=2, as_of_date=date(2026, 1, 31))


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


def _sources(downloader_factory: Any) -> SourceAdapters:
    return SourceAdapters(
        ivv_fetcher=lambda: HOLDINGS,
        ticker_fetcher=lambda _company, _email: TICKERS,
        downloader_factory=downloader_factory,
    )


def _run_records(data_dir: Path) -> list[dict[str, Any]]:
    runs = data_dir / "bronze" / "sec_filings" / "_metadata" / "runs"
    return [json.loads(path.read_text()) for path in sorted(runs.glob("run_*.json"))]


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
    [record] = _run_records(data_dir)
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
            sources=_sources(factory),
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
            sources=_sources(lambda *_: TerminatedOnSecondCompany()),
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
