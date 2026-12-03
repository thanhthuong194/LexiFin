from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from src.data_pipeline.contracts.ingestion import (
    CompanySyncResult,
    FilingManifestEntry,
    IngestionRequest,
    IngestionRunRecord,
    RawArtifact,
    UniverseMember,
)
from src.data_pipeline.quality.sec_bronze import (
    manifest_entry_is_complete,
    validate_manifest,
    validate_nonempty_files,
    validate_run_totals,
    validate_universe,
)
from src.data_pipeline.storage.bronze import FileHashCache, sha256_bytes

pytestmark = pytest.mark.unit


def _member(rank: int, cik: str, aliases: tuple[str, ...] = ("T",)) -> UniverseMember:
    return UniverseMember(
        snapshot_id="s",
        holdings_as_of_date=date(2026, 1, 15),
        rank=rank,
        cik=cik,
        company_name="Co",
        primary_ticker="T",
        ticker_aliases=aliases,
        weight_pct=1.0,
    )


def test_validate_universe_accepts_a_valid_universe() -> None:
    validate_universe((_member(1, "1"), _member(2, "2")), 2)


@pytest.mark.parametrize(
    ("members", "limit", "message"),
    [
        ((_member(1, "1"),), 2, "Universe has 1 companies; expected 2"),
        ((_member(1, "1"), _member(2, "1")), 2, "duplicate CIK"),
        ((_member(1, "1"), _member(3, "2")), 2, "ranks are not contiguous"),
        ((_member(2, "1"), _member(1, "2")), 2, "ranks are not contiguous"),
        ((_member(1, "1"), _member(2, "2", ())), 2, "empty ticker aliases"),
    ],
)
def test_validate_universe_rejects(
    members: tuple[UniverseMember, ...], limit: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_universe(members, limit)


def test_validate_nonempty_files(tmp_path: Path) -> None:
    good = tmp_path / "good.csv"
    good.write_bytes(b"x")
    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    folder = tmp_path / "folder"
    folder.mkdir()

    validate_nonempty_files((good,))
    validate_nonempty_files(())
    for bad in (empty, tmp_path / "missing.csv", folder):
        with pytest.raises(ValueError, match="missing or empty"):
            validate_nonempty_files((good, bad))


def _entry(
    tmp_path: Path,
    *,
    run_id: str = "run-1",
    accession: str = "acc-1",
    status: str = "success",
    contents: bytes = b"filing",
    artifacts: tuple[RawArtifact, ...] | None = None,
) -> FilingManifestEntry:
    if artifacts is None:
        relative = f"files/{accession}.txt"
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
        artifacts = (
            RawArtifact(
                role="full_submission",
                relative_path=relative,
                sha256=sha256_bytes(contents),
                size_bytes=len(contents),
            ),
        )
    return FilingManifestEntry(
        run_id=run_id,
        filing_id=f"0000000001:10-K:{accession}",
        cik="0000000001",
        accession_number=accession,
        form="10-K",
        status=status,  # type: ignore[arg-type]
        artifacts=artifacts if status == "success" else (),
        error=None if status == "success" else "boom",
        recorded_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def test_manifest_entry_is_complete_happy_path(tmp_path: Path) -> None:
    assert manifest_entry_is_complete(_entry(tmp_path), tmp_path, FileHashCache())


def test_manifest_entry_is_incomplete_for_failed_or_artifactless(
    tmp_path: Path,
) -> None:
    hashes = FileHashCache()
    assert not manifest_entry_is_complete(
        _entry(tmp_path, status="failed"), tmp_path, hashes
    )
    assert not manifest_entry_is_complete(
        _entry(tmp_path, artifacts=()), tmp_path, hashes
    )


def test_manifest_entry_is_incomplete_on_size_hash_and_empty(tmp_path: Path) -> None:
    hashes = FileHashCache()
    entry = _entry(tmp_path)
    artifact = entry.artifacts[0]

    wrong_size = artifact.model_copy(update={"size_bytes": artifact.size_bytes + 1})
    wrong_hash = artifact.model_copy(update={"sha256": "0" * 64})
    for bad in (wrong_size, wrong_hash):
        assert not manifest_entry_is_complete(
            entry.model_copy(update={"artifacts": (bad,)}), tmp_path, hashes
        )

    empty = _entry(tmp_path, accession="acc-empty", contents=b"")
    assert not manifest_entry_is_complete(empty, tmp_path, hashes)


def test_manifest_entry_is_incomplete_on_path_escape(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"filing")
    artifact = RawArtifact(
        role="full_submission",
        relative_path="../outside.txt",
        sha256=sha256_bytes(b"filing"),
        size_bytes=6,
    )

    entry = _entry(tmp_path, artifacts=(artifact,))

    assert not manifest_entry_is_complete(entry, data_dir, FileHashCache())


class _ExplodingHashes(FileHashCache):
    def sha256(self, path: Path) -> str:
        raise PermissionError(f"denied: {path}")


def test_manifest_entry_is_incomplete_on_oserror(tmp_path: Path) -> None:
    assert not manifest_entry_is_complete(
        _entry(tmp_path), tmp_path, _ExplodingHashes()
    )


def test_manifest_entry_is_incomplete_when_stat_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = _entry(tmp_path)

    def broken_is_file(_self: Path) -> bool:
        raise OSError("I/O error")

    monkeypatch.setattr(Path, "is_file", broken_is_file)

    assert not manifest_entry_is_complete(entry, tmp_path, FileHashCache())


def test_validate_manifest_rejects_duplicate_run_and_filing(tmp_path: Path) -> None:
    first = _entry(tmp_path)
    same_filing_other_run = _entry(tmp_path, run_id="run-2")
    validate_manifest((first, same_filing_other_run), tmp_path, FileHashCache())

    # A failed duplicate still collides: the key is (run_id, filing_id).
    duplicate = _entry(tmp_path, status="failed")
    with pytest.raises(ValueError, match="Duplicate filing manifest entry"):
        validate_manifest((first, duplicate), tmp_path, FileHashCache())


def test_validate_manifest_rejects_broken_success_but_not_failed(
    tmp_path: Path,
) -> None:
    failed = _entry(tmp_path, status="failed")
    entry = _entry(tmp_path)
    (tmp_path / entry.artifacts[0].relative_path).unlink()

    validate_manifest((failed,), tmp_path, FileHashCache())
    with pytest.raises(ValueError, match="Invalid success artifacts for"):
        validate_manifest((entry,), tmp_path, FileHashCache())


def _run(
    status: str, totals: tuple[int, int, int], **kwargs: Any
) -> IngestionRunRecord:
    companies = (
        CompanySyncResult(
            cik="1",
            membership="new",
            sync_to=date(2026, 1, 31),
            downloaded=2,
            skipped=1,
            failed=kwargs.get("company_failed", 0),
        ),
        CompanySyncResult(
            cik="2", membership="exited", sync_to=date(2026, 1, 31), downloaded=1
        ),
    )
    downloaded, skipped, failed = totals
    return IngestionRunRecord(
        run_id="r",
        request=IngestionRequest(company_limit=2, as_of_date=date(2026, 1, 31)),
        universe_snapshot_id="s",
        input_hashes={},
        status=status,  # type: ignore[arg-type]
        started_at=datetime(2026, 1, 31, tzinfo=UTC),
        companies=companies,
        downloaded=downloaded,
        skipped=skipped,
        failed=failed,
    )


def test_validate_run_totals_accepts_consistent_runs() -> None:
    validate_run_totals(_run("completed", (3, 1, 0)))
    validate_run_totals(_run("partial", (3, 1, 2), company_failed=2))


@pytest.mark.parametrize("totals", [(2, 1, 0), (3, 0, 0), (3, 1, 1)])
def test_validate_run_totals_rejects_mismatched_totals(
    totals: tuple[int, int, int],
) -> None:
    with pytest.raises(ValueError, match="Run totals do not match"):
        validate_run_totals(_run("completed", totals))


@pytest.mark.parametrize(
    ("status", "company_failed", "expected"),
    [
        ("partial", 0, "'completed'"),
        ("failed", 0, "'completed'"),
        ("running", 0, "'completed'"),
        ("completed", 1, "'partial'"),
    ],
)
def test_validate_run_totals_rejects_status_not_matching_metrics(
    status: str, company_failed: int, expected: str
) -> None:
    run = _run(status, (3, 1, company_failed), company_failed=company_failed)
    with pytest.raises(ValueError, match=f"expected {expected}"):
        validate_run_totals(run)
