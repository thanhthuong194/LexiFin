from __future__ import annotations

import json
import os
import shutil
import sys
import time
from datetime import date
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import ingest_sec_edgar as ingest_script
from scripts.ingest_sec_edgar import REPOSITORY_ROOT, parse_args
from src.data_pipeline.connectors.sec_filings.bronze import discover_filings
from src.data_pipeline.connectors.sec_filings.sec_download_worker import (
    DeadlineDownloader,
)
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
from src.data_pipeline.storage.bronze import (
    FileHashCache,
    SecBronze,
    sha256_bytes,
    sha256_file,
)
from tests.sec_bronze_support import FakeDownloader, sources, tickers
from tests.sec_bronze_support import holdings as _holdings

TICKERS = tickers("AAA", "BBB", "CCC")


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
    assert rerun.skipped == 6  # the overlap lists the complete filings again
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
    # the accession is downloaded again and recovered under its old entry;
    # the other five are complete and in the overlap, so skipped.
    assert rerun.status == "completed"
    assert (rerun.downloaded, rerun.skipped, rerun.failed) == (1, 5, 0)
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


LISTED_10K = {"000001": date(2026, 1, 15), "000002": date(2026, 3, 10)}


class ListingDownloader:
    """Serves `LISTED_10K` filings in range, or nothing while `silent`."""

    def __init__(self, root: Path, *, silent: bool, today: date) -> None:
        self.root = root
        self.silent = silent
        self.today = today  # filings after this date do not exist yet
        self.written: list[str] = []

    def get(
        self,
        form: str,
        ticker_or_cik: str,
        *,
        after: date,
        before: date,
        accession_numbers_to_skip: set[str],
        **_kwargs: Any,
    ) -> int:
        if self.silent or form != "10-K":
            return 0
        written = 0
        for suffix, filing_date in LISTED_10K.items():
            accession = f"{ticker_or_cik[-4:]}-10K-{suffix}"
            if (
                filing_date > self.today
                or not after <= filing_date <= before
                or accession in accession_numbers_to_skip
            ):
                continue
            folder = self.root / "sec-edgar-filings" / ticker_or_cik / form / accession
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "full-submission.txt").write_bytes(
                f"<SEC-HEADER>\n<FILING-DATE>{filing_date:%Y%m%d}\n".encode()
            )
            (folder / "primary-document.html").write_bytes(b"<html>filing</html>")
            self.written.append(accession)
            written += 1
        return written


def _listing_run(
    data_dir: Path, as_of: date, *, silent: bool
) -> tuple[IngestionRunRecord, ListingDownloader]:
    downloaders: list[ListingDownloader] = []

    def factory(_company: str, _email: str, root: Path) -> ListingDownloader:
        downloaders.append(ListingDownloader(root, silent=silent, today=as_of))
        return downloaders[-1]

    run = run_sec_edgar(
        IngestionRequest(company_limit=2, as_of_date=as_of, lookback_years=5),
        data_dir,
        "LexiFin",
        "test@example.com",
        sources=SourceAdapters(
            ivv_fetcher=lambda: HOLDINGS,
            ticker_fetcher=lambda _company, _email: TICKERS,
            downloader_factory=factory,
        ),
    )
    return run, downloaders[0]


@pytest.mark.integration
def test_overlap_recovers_filings_a_silent_downloader_missed(tmp_path: Path) -> None:
    manifest_path = tmp_path / "bronze/sec_filings/_metadata/filing_manifest.jsonl"
    first, _ = _listing_run(tmp_path, date(2026, 1, 31), silent=False)
    # Filing 000002 (2026-03-10) is out by now, but the downloader returns
    # nothing: the run still ends clean, with sync_to 2026-03-31.
    silent, _ = _listing_run(tmp_path, date(2026, 3, 31), silent=True)
    after_silent = load_manifest(manifest_path)
    healthy, downloader = _listing_run(tmp_path, date(2026, 4, 30), silent=False)

    assert [c.membership for c in first.companies] == ["new", "new"]
    assert [c.sync_from for c in first.companies] == [date(2021, 1, 31)] * 2
    assert (first.downloaded, first.skipped) == (2, 0)
    assert silent.status == "completed"
    assert (silent.downloaded, silent.skipped, silent.failed) == (0, 2, 0)
    assert [c.sync_from for c in silent.companies] == [date(2025, 10, 3)] * 2

    # Without the overlap the window would start at 2026-03-31 and miss it.
    assert [c.sync_from for c in healthy.companies] == [date(2025, 12, 1)] * 2
    assert (healthy.downloaded, healthy.skipped, healthy.failed) == (2, 2, 0)
    assert downloader.written == ["0001-10K-000002", "0002-10K-000002"]
    manifest = load_manifest(manifest_path)
    assert manifest[: len(after_silent)] == after_silent
    assert sorted(entry.filing_id for entry in manifest) == [
        f"{cik}:10-K:{cik[-4:]}-10K-{suffix}"
        for cik in ("0000000001", "0000000002")
        for suffix in ("000001", "000002")
    ]
    validate_manifest(manifest, tmp_path, FileHashCache())


@pytest.mark.integration
def test_cli_default_data_dir_is_repository_relative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["ingest_sec_edgar.py"])
    args = parse_args()
    assert args.data_dir == REPOSITORY_ROOT / "data"


class HangingDownloader(FakeDownloader):
    """Hangs on CIK 1's 8-K, then writes a filing; runs in a spawned worker."""

    def get(self, form: str, ticker_or_cik: str, **kwargs: Any) -> int:
        if (ticker_or_cik, form) == ("0000000001", "8-K"):
            time.sleep(3.0)
        return super().get(form, ticker_or_cik, **kwargs)


@pytest.mark.integration
def test_download_past_its_deadline_fails_the_company_and_writes_nothing_after(
    tmp_path: Path,
) -> None:
    run = run_sec_edgar(
        IngestionRequest(
            company_limit=2, as_of_date=date(2026, 1, 31), lookback_years=5
        ),
        tmp_path,
        "LexiFin",
        "test@example.com",
        sources=SourceAdapters(
            ivv_fetcher=lambda: HOLDINGS,
            ticker_fetcher=lambda _company, _email: TICKERS,
            downloader_factory=lambda _company, _email, root: DeadlineDownloader(
                partial(HangingDownloader, root), root, timeout_seconds=1.0
            ),
        ),
    )

    assert run.status == "partial"
    assert [(c.cik, c.downloaded, c.failed) for c in run.companies] == [
        ("0000000001", 2, 1),
        ("0000000002", 3, 0),
    ]
    source_root = tmp_path / "bronze" / "sec_filings"
    manifest = load_manifest(source_root / "_metadata" / "filing_manifest.jsonl")
    assert sorted(entry.filing_id for entry in manifest) == [
        "0000000001:10-K:0001-10K-000001",
        "0000000001:10-Q:0001-10Q-000001",
        "0000000002:10-K:0002-10K-000001",
        "0000000002:10-Q:0002-10Q-000001",
        "0000000002:8-K:0002-8K-000001",
    ]
    # The worker was killed: its pending write never lands, even later.
    time.sleep(3.0)
    assert not (source_root / "sec-edgar-filings/0000000001/8-K").exists()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("outcome", "exit_code"),
    [("completed", 0), ("partial", 3), ("failed", 1), (RuntimeError, 1)],
)
def test_cli_exit_code_follows_run_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str | type[Exception],
    exit_code: int,
) -> None:
    def fake_run(**kwargs: Any) -> SimpleNamespace:
        assert kwargs["data_dir"] == tmp_path
        if not isinstance(outcome, str):
            raise outcome("boom")
        return SimpleNamespace(status=outcome)

    monkeypatch.setattr(ingest_script, "load_dotenv", lambda _path: None)
    monkeypatch.setattr(ingest_script, "run_sec_edgar", fake_run)
    monkeypatch.setenv("SEC_COMPANY_NAME", "LexiFin")
    monkeypatch.setenv("SEC_EMAIL", "test@example.com")
    monkeypatch.setattr(
        sys, "argv", ["ingest_sec_edgar.py", "--data-dir", str(tmp_path)]
    )

    assert ingest_script.main() == exit_code


# Bronze -> Silver contract: what the ingest records, Silver can find and trust.


def _ingest_two(data_dir: Path) -> None:
    run = run_sec_edgar(
        IngestionRequest(
            company_limit=2, as_of_date=date(2026, 1, 31), lookback_years=1
        ),
        data_dir,
        "LexiFin",
        "test@example.com",
        sources=sources(
            downloader_factory=lambda _company, _email, root: FakeDownloader(root)
        ),
    )
    assert run.status == "completed"


def _assert_contract(bronze: SecBronze) -> None:
    manifest = load_manifest(bronze.root / "_metadata" / "filing_manifest.jsonl")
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


@pytest.mark.integration
def test_contract_holds_after_bronze_is_moved(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _ingest_two(data_dir)
    moved = tmp_path / "drive" / "sec_filings_2"
    moved.parent.mkdir()
    shutil.move(data_dir / "bronze" / "sec_filings", moved)

    _assert_contract(SecBronze(moved))


@pytest.mark.integration
def test_manifest_is_empty_when_bronze_has_none(tmp_path: Path) -> None:
    assert (
        load_manifest(
            SecBronze.under(tmp_path).root / "_metadata" / "filing_manifest.jsonl"
        )
        == ()
    )


@pytest.mark.integration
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
