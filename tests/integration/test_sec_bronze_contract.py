"""Bronze -> Silver contract: what the ingest records, Silver can find and trust."""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path

import pytest

from src.data_pipeline.connectors.sec_filings.bronze import (
    discover_filings,
    load_filing_manifest,
)
from src.data_pipeline.contracts.ingestion import IngestionRequest
from src.data_pipeline.pipelines.sec_edgar import SourceAdapters, run_sec_edgar
from src.data_pipeline.storage.bronze import SecBronze, sha256_file

pytestmark = pytest.mark.integration

HOLDINGS = (
    b'"Fund Holdings as of","Jan 15, 2026"\n'
    b'"Ticker","Name","Asset Class","Weight (%)"\n'
    b'"AAA","AAA Corp","Equity","5.0"\n'
    b'"BBB","BBB Corp","Equity","4.0"\n'
)
TICKERS = json.dumps(
    {
        str(index): {"cik_str": index, "ticker": ticker, "title": f"{ticker} Corp"}
        for index, ticker in enumerate(("AAA", "BBB"), start=1)
    }
).encode()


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
        filing_date = date(2026, 1, 15)
        if not after <= filing_date <= before:
            return 0
        accession = f"{ticker_or_cik[-4:]}-{form.replace('-', '')}-000001"
        if accession in accession_numbers_to_skip:
            return 0
        folder = self.root / "sec-edgar-filings" / ticker_or_cik / form / accession
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "full-submission.txt").write_bytes(
            f"<SEC-HEADER>\n<FILING-DATE>20260115\n{accession}\n".encode()
        )
        (folder / "primary-document.html").write_bytes(
            f"<html>{accession}</html>".encode()
        )
        return 1


def _ingest(data_dir: Path) -> None:
    run = run_sec_edgar(
        IngestionRequest(
            company_limit=2, as_of_date=date(2026, 1, 31), lookback_years=1
        ),
        data_dir,
        "LexiFin",
        "test@example.com",
        sources=SourceAdapters(
            ivv_fetcher=lambda: HOLDINGS,
            ticker_fetcher=lambda _company, _email: TICKERS,
            downloader_factory=lambda _company, _email, root: FakeDownloader(root),
        ),
    )
    assert run.status == "completed"


def _assert_contract(bronze: SecBronze) -> None:
    manifest = load_filing_manifest(bronze)
    assert len(manifest) == 6  # 2 companies x 3 forms

    found = {filing.directory.resolve() for filing in discover_filings(bronze)}
    assert len(found) == len(manifest)
    for entry in manifest:
        assert entry.status == "success"
        assert entry.filing_date == date(2026, 1, 15)
        assert entry.filing_id == f"{entry.cik}:{entry.form}:{entry.accession_number}"
        assert sorted(artifact.role for artifact in entry.artifacts) == [
            "full_submission",
            "primary_document",
        ]
        for artifact in entry.artifacts:
            assert artifact.relative_path.startswith("bronze/sec_filings/")
            path = bronze.path(artifact.relative_path)
            assert path.is_file()
            assert path.stat().st_size == artifact.size_bytes
            assert sha256_file(path) == artifact.sha256
            assert bronze.stored(path) == artifact.relative_path
            # Folder names on disk agree with the manifest identity.
            assert path.parent.resolve() in found
            assert path.parent.name == entry.accession_number
            assert path.parent.parent.name == entry.form
            assert path.parent.parent.parent.name == entry.cik


def test_manifest_artifacts_resolve_and_match_disk(tmp_path: Path) -> None:
    _ingest(tmp_path)

    _assert_contract(SecBronze.under(tmp_path))


def test_contract_holds_after_bronze_is_moved(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _ingest(data_dir)
    moved = tmp_path / "drive" / "sec_filings_2"
    moved.parent.mkdir()
    shutil.move(data_dir / "bronze" / "sec_filings", moved)

    _assert_contract(SecBronze(moved))


def test_manifest_is_empty_when_bronze_has_none(tmp_path: Path) -> None:
    assert load_filing_manifest(SecBronze.under(tmp_path)) == ()


def test_discover_filings_layout_rules(tmp_path: Path) -> None:
    bronze = SecBronze(tmp_path)
    with pytest.raises(FileNotFoundError, match="SEC Bronze filings folder"):
        discover_filings(bronze)

    filings_root = tmp_path / "sec-edgar-filings"
    (filings_root / "0000000002" / "8-K" / "acc-2").mkdir(parents=True)
    (filings_root / "0000000001" / "10-K" / "acc-1").mkdir(parents=True)
    (filings_root / "0000000001" / "S-1" / "acc-x").mkdir(parents=True)
    (filings_root / ".hidden").write_text("ignored")

    [first, second] = discover_filings(bronze)

    assert (first.cik, first.form, first.accession_number) == (
        "0000000001",
        "10-K",
        "acc-1",
    )
    assert first.full_submission == first.directory / "full-submission.txt"
    assert first.primary_document == first.directory / "primary-document.html"
    assert second.cik == "0000000002"

    (filings_root / "0000000001" / "10-K" / "stray.txt").write_text("x")
    with pytest.raises(ValueError, match="Expected only directories"):
        discover_filings(bronze)
