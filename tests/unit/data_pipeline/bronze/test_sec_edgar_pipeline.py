from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from src.data_pipeline.contracts.ingestion import IngestionRequest
from src.data_pipeline.pipelines import sec_edgar
from src.data_pipeline.pipelines.sec_edgar import (
    SourceAdapters,
    _years_before,
    run_sec_edgar,
)

pytestmark = pytest.mark.unit

HOLDINGS = (
    b'"Fund Holdings as of","Jan 15, 2026"\n'
    b'"Ticker","Name","Asset Class","Weight (%)"\n'
    b'"AAA","AAA Corp","Equity","5.0"\n'
    b'"BBB","BBB Corp","Equity","4.0"\n'
    # Unmapped and below the top-2 cut: warned about, not a rejection.
    b'"ZZZ","ZZZ Corp","Equity","3.0"\n'
)
TICKERS = json.dumps(
    {
        "0": {"cik_str": 1, "ticker": "AAA", "title": "AAA Corp"},
        "1": {"cik_str": 2, "ticker": "BBB", "title": "BBB Corp"},
    }
).encode()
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


class _NoFilings:
    def get(self, *_args: Any, **_kwargs: Any) -> int:
        return 0


def _sources(**overrides: Callable[..., Any]) -> SourceAdapters:
    values: dict[str, Callable[..., Any]] = {
        "ivv_fetcher": lambda: HOLDINGS,
        "ticker_fetcher": lambda _company, _email: TICKERS,
        "downloader_factory": lambda _company, _email, _root: _NoFilings(),
    }
    values.update(overrides)
    return SourceAdapters(**values)


def _run_records(data_dir: Path) -> list[dict[str, Any]]:
    runs = data_dir / "bronze" / "sec_filings" / "_metadata" / "runs"
    return [json.loads(path.read_text()) for path in sorted(runs.glob("run_*.json"))]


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

    [record] = _run_records(tmp_path)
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

    [record] = _run_records(tmp_path)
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

    [record] = _run_records(tmp_path)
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

    [record] = _run_records(tmp_path)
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


@pytest.mark.parametrize("limit", [0, 501])
def test_company_limit_outside_range_is_rejected_before_any_io(
    tmp_path: Path, limit: int
) -> None:
    request = IngestionRequest.model_construct(
        company_limit=limit,
        as_of_date=date(2026, 1, 31),
        lookback_years=5,
        forms=("10-K",),
    )

    def no_fetch() -> bytes:
        raise AssertionError("must not fetch")

    with pytest.raises(ValueError, match="company_limit must be between 1 and 500"):
        run_sec_edgar(
            request,
            tmp_path,
            "LexiFin",
            "test@example.com",
            sources=_sources(ivv_fetcher=no_fetch),
        )
    assert list(tmp_path.iterdir()) == []


def test_missing_sec_identity_is_rejected_before_any_io(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="SEC_COMPANY_NAME and SEC_EMAIL"):
        run_sec_edgar(REQUEST, tmp_path, "LexiFin", " ", sources=_sources())
    assert list(tmp_path.iterdir()) == []
