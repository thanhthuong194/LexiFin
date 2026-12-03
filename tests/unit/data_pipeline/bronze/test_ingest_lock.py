from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import pytest

from src.data_pipeline.contracts.ingestion import IngestionRequest
from src.data_pipeline.pipelines.sec_edgar import (
    INGEST_LOCK_NAME,
    IngestLockedError,
    SourceAdapters,
    ingest_lock,
    run_sec_edgar,
)


@pytest.mark.unit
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


@pytest.mark.unit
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
