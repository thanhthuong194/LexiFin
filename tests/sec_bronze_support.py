"""Shared fakes for SEC ingest tests: iShares holdings, SEC tickers, downloader."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path
from typing import Any

from src.data_pipeline.pipelines.sec_edgar import SourceAdapters


def holdings(weight_by_ticker: Mapping[str, float]) -> bytes:
    """An iShares IVV holdings CSV with one Equity row per ticker."""

    rows = [
        '"Fund Holdings as of","Jan 15, 2026"',
        '"Ticker","Name","Asset Class","Weight (%)"',
    ]
    rows.extend(
        f'"{ticker}","{ticker} Corp","Equity","{weight}"'
        for ticker, weight in weight_by_ticker.items()
    )
    return ("\n".join(rows) + "\n").encode()


def tickers(*symbols: str) -> bytes:
    """SEC company_tickers.json mapping each symbol to CIK 1, 2, ..."""

    return json.dumps(
        {
            str(index): {"cik_str": index, "ticker": ticker, "title": f"{ticker} Corp"}
            for index, ticker in enumerate(symbols, start=1)
        }
    ).encode()


HOLDINGS = holdings({"AAA": 5.0, "BBB": 4.0})
TICKERS = tickers("AAA", "BBB")


class FakeDownloader:
    """Writes one filing per (company, form) in the sec-edgar-downloader layout."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def get(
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
        assert include_amends is False
        assert download_details is True
        filing_date = date(2026, 1, 15)
        if not after <= filing_date <= before:
            return 0
        accession = f"{ticker_or_cik[-4:]}-{form.replace('-', '')}-000001"
        if accession in accession_numbers_to_skip:
            return 0
        folder = self.root / "sec-edgar-filings" / ticker_or_cik / form / accession
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "full-submission.txt").write_bytes(
            b"<SEC-HEADER>\n<FILING-DATE>20260115\n"
        )
        (folder / "primary-document.html").write_bytes(b"<html>filing</html>")
        return 1


class NoFilings:
    def get(self, *_args: Any, **_kwargs: Any) -> int:
        return 0


def sources(**overrides: Callable[..., Any]) -> SourceAdapters:
    """`HOLDINGS`, `TICKERS` and a downloader finding nothing, unless overridden."""

    values: dict[str, Callable[..., Any]] = {
        "ivv_fetcher": lambda: HOLDINGS,
        "ticker_fetcher": lambda _company, _email: TICKERS,
        "downloader_factory": lambda _company, _email, _root: NoFilings(),
    }
    values.update(overrides)
    return SourceAdapters(**values)


def run_records(data_dir: Path) -> list[dict[str, Any]]:
    runs = data_dir / "bronze" / "sec_filings" / "_metadata" / "runs"
    return [json.loads(path.read_text()) for path in sorted(runs.glob("run_*.json"))]
