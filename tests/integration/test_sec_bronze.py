from __future__ import annotations

import json
import os
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from scripts.ingest_sec_edgar import REPOSITORY_ROOT, parse_args
from src.data_pipeline.contracts.ingestion import (
    FilingManifestEntry,
    IngestionRequest,
    IngestionRunRecord,
)
from src.data_pipeline.pipelines import sec_edgar
from src.data_pipeline.pipelines.sec_edgar import SourceAdapters, run_sec_edgar
from src.data_pipeline.pipelines.sec_state import load_manifest
from src.data_pipeline.quality.sec_bronze import (
    manifest_entry_is_complete,
    validate_manifest,
)
from src.data_pipeline.storage.bronze import FileHashCache, sha256_bytes, sha256_file


def _holdings(weight_by_ticker: dict[str, float]) -> bytes:
    rows = [
        '"Fund Holdings as of","Jan 15, 2026"',
        '"Ticker","Name","Asset Class","Weight (%)"',
    ]
    rows.extend(
        f'"{ticker}","{ticker} Corp","Equity","{weight}"'
        for ticker, weight in weight_by_ticker.items()
    )
    return ("\n".join(rows) + "\n").encode()


TICKERS = json.dumps(
    {
        str(index): {"cik_str": index, "ticker": ticker, "title": f"{ticker} Corp"}
        for index, ticker in enumerate(("AAA", "BBB", "CCC"), start=1)
    }
).encode()


class FakeDownloader:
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


def _run(
    data_dir: Path,
    holdings: bytes,
    as_of: date,
) -> IngestionRunRecord:
    return run_sec_edgar(
        IngestionRequest(company_limit=2, as_of_date=as_of, lookback_years=5),
        data_dir,
        "LexiFin",
        "test@example.com",
        sources=SourceAdapters(
            ivv_fetcher=lambda: holdings,
            ticker_fetcher=lambda _company, _email: TICKERS,
            downloader_factory=lambda _company, _email, root: FakeDownloader(root),
        ),
    )


@pytest.mark.integration
def test_bronze_layout_manifest_checksums_and_idempotent_recovery(
    tmp_path: Path,
) -> None:
    holdings = _holdings({"AAA": 5.0, "BBB": 4.0, "CCC": 3.0})
    first = _run(tmp_path, holdings, date(2026, 1, 31))
    source_root = tmp_path / "bronze" / "sec_filings"
    manifest_path = source_root / "_metadata" / "filing_manifest.jsonl"
    first_manifest = load_manifest(manifest_path)

    assert first.status == "completed"
    assert first.downloaded == 6
    assert len(first_manifest) == 6
    assert len(list(source_root.glob("universe_snapshots/*/universe.jsonl"))) == 1
    for entry in first_manifest:
        assert entry.status == "success"
        for artifact in entry.artifacts:
            assert not Path(artifact.relative_path).is_absolute()
            artifact_path = tmp_path / artifact.relative_path
            assert artifact_path.stat().st_size == artifact.size_bytes
            assert sha256_file(artifact_path) == artifact.sha256

    rerun = _run(tmp_path, holdings, date(2026, 1, 31))
    assert rerun.downloaded == 0
    assert rerun.skipped == 0
    assert len(load_manifest(manifest_path)) == 6

    damaged_entry = load_manifest(manifest_path)[0]
    damaged_path = tmp_path / damaged_entry.artifacts[0].relative_path
    damaged_path.unlink()
    assert not manifest_entry_is_complete(damaged_entry, tmp_path, FileHashCache())

    recovered = _run(tmp_path, holdings, date(2026, 1, 31))
    assert recovered.downloaded == 1
    assert manifest_entry_is_complete(damaged_entry, tmp_path, FileHashCache())
    assert len(load_manifest(manifest_path)) == 6


class RewriteThenFailDownloader(FakeDownloader):
    """First call rewrites `target` (same bytes) and raises: a broken download."""

    def __init__(self, root: Path, target: Path, events: list[str]) -> None:
        super().__init__(root)
        self.target = target
        self.events = events

    def get(self, form: str, ticker_or_cik: str, **kwargs: Any) -> int:
        if not self.events:
            self.target.write_bytes(self.target.read_bytes())
            self.events.append("download_failed")
            raise RuntimeError("connection reset")
        self.events.append("download")
        return super().get(form, ticker_or_cik, **kwargs)


@pytest.mark.integration
def test_failed_download_counts_company_failed_and_evicts_its_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    holdings = _holdings({"AAA": 5.0, "BBB": 4.0, "CCC": 3.0})
    _run(tmp_path, holdings, date(2026, 1, 31))
    target = (
        tmp_path
        / "bronze/sec_filings/sec-edgar-filings/0000000001/10-K"
        / "0001-10K-000001/full-submission.txt"
    )
    events: list[str] = []
    forget = FileHashCache.forget_changed_since

    def spy(self: FileHashCache, started_ns: int) -> None:
        cached = {path.name for path in self._entries}
        forget(self, started_ns)
        left = {path.name for path in self._entries}
        events.append(f"forget:{target.name in cached}->{target.name in left}")

    monkeypatch.setattr(FileHashCache, "forget_changed_since", spy)
    failed = run_sec_edgar(
        IngestionRequest(
            company_limit=2, as_of_date=date(2026, 1, 31), lookback_years=5
        ),
        tmp_path,
        "LexiFin",
        "test@example.com",
        sources=SourceAdapters(
            ivv_fetcher=lambda: holdings,
            ticker_fetcher=lambda _company, _email: TICKERS,
            downloader_factory=lambda _company, _email, root: RewriteThenFailDownloader(
                root, target, events
            ),
        ),
    )

    assert failed.status == "partial"
    assert [company.failed for company in failed.companies] == [1, 0]
    # `target` was hashed before the failed download (folder state) and
    # rewritten during it: the eviction still runs and drops its entry.
    assert events[:2] == ["download_failed", "forget:True->False"]


HOLDINGS = _holdings({"AAA": 5.0, "BBB": 4.0, "CCC": 3.0})
TARGET = "bronze/sec_filings/sec-edgar-filings/0000000001/10-K/0001-10K-000001"


def _corrupt_same_size(path: Path) -> bytes:
    """Overwrite `path` with other bytes of the same size; restore its mtime."""

    original = path.read_bytes()
    before = path.stat()
    path.write_bytes(bytes(byte ^ 0xFF for byte in original))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert sha256_file(path) != sha256_bytes(original)
    return original


@pytest.mark.integration
def test_same_size_corruption_with_restored_mtime_is_recovered_next_run(
    tmp_path: Path,
) -> None:
    _run(tmp_path, HOLDINGS, date(2026, 1, 31))
    manifest_path = tmp_path / "bronze/sec_filings/_metadata/filing_manifest.jsonl"
    first_manifest = load_manifest(manifest_path)
    target = tmp_path / TARGET / "full-submission.txt"
    original = _corrupt_same_size(target)

    rerun = _run(tmp_path, HOLDINGS, date(2026, 1, 31))

    # Same as before the hash cache: the entry no longer matches disk, so
    # the accession is downloaded again and recovered under its old entry.
    assert rerun.status == "completed"
    assert (rerun.downloaded, rerun.skipped, rerun.failed) == (1, 0, 0)
    assert target.read_bytes() == original
    assert load_manifest(manifest_path) == first_manifest
    assert all(
        manifest_entry_is_complete(entry, tmp_path, FileHashCache())
        for entry in first_manifest
    )


@pytest.mark.integration
def test_outside_same_size_rewrite_after_hashing_fails_the_final_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The last download of the run: every earlier file was written within
    # 2 s of a later download's start, so its entry was already evicted.
    target = (
        tmp_path
        / "bronze/sec_filings/sec-edgar-filings/0000000002/8-K/0002-8K-000001"
        / "full-submission.txt"
    ).resolve()
    seen: list[bool] = []

    def rewrite_then_validate(
        entries: tuple[FilingManifestEntry, ...],
        data_dir: Path,
        hashes: FileHashCache,
    ) -> None:
        seen.append(target in hashes._entries)
        time.sleep(0.05)  # past the kernel timestamp tick, so ctime moves
        _corrupt_same_size(target)
        validate_manifest(entries, data_dir, hashes)

    monkeypatch.setattr(sec_edgar, "validate_manifest", rewrite_then_validate)

    with pytest.raises(
        ValueError, match="Invalid success artifacts for 0000000002:8-K"
    ):
        _run(tmp_path, _holdings({"AAA": 5.0, "BBB": 4.0}), date(2026, 1, 31))

    assert seen == [True]  # the stale digest was cached in this run
    runs = list((tmp_path / "bronze/sec_filings/_metadata/runs").glob("run_*.json"))
    assert [json.loads(path.read_text())["status"] for path in runs] == ["failed"]


class _StatWithCtime:
    """A stat result whose ctime is pinned: a coarse-timestamp file system."""

    def __init__(self, real: os.stat_result, ctime_ns: int) -> None:
        self._real = real
        self.st_ctime_ns = ctime_ns

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


class MtimeRestoringDownloader(FakeDownloader):
    """Rewrites `target` (same size, other bytes) and puts its mtime back."""

    def __init__(self, root: Path, target: Path, mtime_ns: int) -> None:
        super().__init__(root)
        self.target = target
        self.mtime_ns = mtime_ns
        self.rewrites = 0

    def get(self, form: str, ticker_or_cik: str, **kwargs: Any) -> int:
        before = self.target.read_bytes()
        count = super().get(form, ticker_or_cik, **kwargs)
        if self.target.read_bytes() != before:
            os.utime(self.target, ns=(self.mtime_ns, self.mtime_ns))
            self.rewrites += 1
        return count


def _pin_target_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, bytes, MtimeRestoringDownloader]:
    """Run, corrupt `TARGET` same-size, then pin its stat key for a rerun.

    Device, inode, size and mtime survive the downloader's rewrite; ctime is
    pinned, as on a file system whose ctime tick spans the download. Only
    the eviction after the download can tell the rewrite apart.
    """

    _run(tmp_path, HOLDINGS, date(2026, 1, 31))
    target = (tmp_path / TARGET / "full-submission.txt").resolve()
    original = _corrupt_same_size(target)
    pinned = target.stat()
    real_stat = Path.stat

    def stat(self: Path, *, follow_symlinks: bool = True) -> Any:
        info = real_stat(self, follow_symlinks=follow_symlinks)
        return _StatWithCtime(info, pinned.st_ctime_ns) if self == target else info

    monkeypatch.setattr(Path, "stat", stat)
    downloader = MtimeRestoringDownloader(
        tmp_path / "bronze/sec_filings", target, pinned.st_mtime_ns
    )
    return target, original, downloader


def _run_with(data_dir: Path, downloader: FakeDownloader) -> IngestionRunRecord:
    return run_sec_edgar(
        IngestionRequest(
            company_limit=2, as_of_date=date(2026, 1, 31), lookback_years=5
        ),
        data_dir,
        "LexiFin",
        "test@example.com",
        sources=SourceAdapters(
            ivv_fetcher=lambda: HOLDINGS,
            ticker_fetcher=lambda _company, _email: TICKERS,
            downloader_factory=lambda _company, _email, _root: downloader,
        ),
    )


@pytest.mark.integration
def test_download_rewrite_with_same_stat_key_is_not_served_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target, original, downloader = _pin_target_stat(tmp_path, monkeypatch)
    manifest_path = tmp_path / "bronze/sec_filings/_metadata/filing_manifest.jsonl"
    first_manifest = load_manifest(manifest_path)

    rerun = _run_with(tmp_path, downloader)

    # The corrupt digest was cached before the download (recovery check,
    # folder state); the eviction drops it, so the restored file is rehashed
    # and the accession counts as downloaded and recovered.
    assert downloader.rewrites == 1
    assert target.read_bytes() == original
    assert rerun.status == "completed"
    assert (rerun.downloaded, rerun.failed) == (1, 0)
    assert load_manifest(manifest_path) == first_manifest


@pytest.mark.integration
def test_without_eviction_the_same_stat_key_rewrite_would_be_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Control: proves the previous test depends on `forget_changed_since`."""

    target, original, downloader = _pin_target_stat(tmp_path, monkeypatch)
    monkeypatch.setattr(FileHashCache, "forget_changed_since", lambda *_: None)

    with pytest.raises(ValueError, match="Invalid success artifacts for 0000000001"):
        _run_with(tmp_path, downloader)

    assert downloader.rewrites == 1
    assert target.read_bytes() == original  # disk is right, the digest stale


@pytest.mark.integration
def test_membership_new_unchanged_exited_and_reentered(tmp_path: Path) -> None:
    first = _run(
        tmp_path,
        _holdings({"AAA": 5.0, "BBB": 4.0, "CCC": 3.0}),
        date(2026, 1, 31),
    )
    second = _run(
        tmp_path,
        _holdings({"AAA": 5.0, "CCC": 4.0, "BBB": 3.0}),
        date(2026, 2, 28),
    )
    third = _run(
        tmp_path,
        _holdings({"AAA": 5.0, "BBB": 4.0, "CCC": 3.0}),
        date(2026, 3, 31),
    )

    assert {company.membership for company in first.companies} == {"new"}
    second_membership = {
        company.cik: company.membership for company in second.companies
    }
    assert second_membership == {
        "0000000001": "unchanged",
        "0000000002": "exited",
        "0000000003": "new",
    }
    third_membership = {company.cik: company.membership for company in third.companies}
    assert third_membership == {
        "0000000001": "unchanged",
        "0000000002": "reentered",
        "0000000003": "exited",
    }


@pytest.mark.integration
def test_cli_default_data_dir_is_repository_relative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["ingest_sec_edgar.py"])
    args = parse_args()
    assert args.data_dir == REPOSITORY_ROOT / "data"
