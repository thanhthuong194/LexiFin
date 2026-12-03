from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data_pipeline.contracts.ingestion import RawArtifact
from src.data_pipeline.storage.bronze import (
    FileHashCache,
    SecBronze,
    artifact_for_path,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    relative_to_root,
    resolve_relative_path,
    sha256_bytes,
)

pytestmark = pytest.mark.unit


def test_relative_to_root_returns_posix_and_rejects_escape(tmp_path: Path) -> None:
    root = tmp_path / "data"
    inside = root / "a" / "b.txt"

    assert relative_to_root(inside, root) == "a/b.txt"
    with pytest.raises(ValueError, match="Path escapes data directory"):
        relative_to_root(tmp_path / "other.txt", root)


@pytest.mark.parametrize("stored", ["../x.txt", "a/../../x.txt", "/etc/passwd"])
def test_resolve_relative_path_rejects_traversal(tmp_path: Path, stored: str) -> None:
    with pytest.raises(ValueError, match="Path escapes data directory"):
        resolve_relative_path(stored, tmp_path / "data")


def test_resolve_relative_path_rejects_symlink_out_of_root(tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    (tmp_path / "secret.txt").write_text("x")
    (root / "link.txt").symlink_to(tmp_path / "secret.txt")

    with pytest.raises(ValueError, match="Path escapes data directory"):
        resolve_relative_path("link.txt", root)


def test_resolve_relative_path_normalizes_inside_root(tmp_path: Path) -> None:
    root = tmp_path / "data"
    assert resolve_relative_path("a/../b/c.txt", root) == (root / "b/c.txt").resolve()


def test_sec_bronze_under_uses_the_default_layout(tmp_path: Path) -> None:
    assert SecBronze.under(tmp_path).root == tmp_path / "bronze" / "sec_filings"


def test_sec_bronze_path_and_stored_round_trip_from_a_moved_root(
    tmp_path: Path,
) -> None:
    bronze = SecBronze(tmp_path / "elsewhere" / "sec_filings_10")
    stored = "bronze/sec_filings/sec-edgar-filings/0000000001/10-K/a/f.txt"

    path = bronze.path(stored)

    assert path == (bronze.root / "sec-edgar-filings/0000000001/10-K/a/f.txt").resolve()
    assert bronze.stored(path) == stored


@pytest.mark.parametrize(
    "stored",
    [
        "sec-edgar-filings/0000000001/10-K/a/f.txt",
        "bronze/other/f.txt",
        "bronze/f.txt",
        "bronze",
        "",
    ],
)
def test_sec_bronze_path_rejects_non_bronze_prefix(tmp_path: Path, stored: str) -> None:
    with pytest.raises(ValueError, match="Not an SEC Bronze path"):
        SecBronze(tmp_path).path(stored)


def test_sec_bronze_path_rejects_escape_after_prefix(tmp_path: Path) -> None:
    bronze = SecBronze(tmp_path / "bronze" / "sec_filings")
    with pytest.raises(ValueError, match="Path escapes data directory"):
        bronze.path("bronze/sec_filings/../../outside.txt")


def test_sec_bronze_stored_rejects_files_outside_root(tmp_path: Path) -> None:
    bronze = SecBronze(tmp_path / "bronze" / "sec_filings")
    with pytest.raises(ValueError, match="Path escapes data directory"):
        bronze.stored(tmp_path / "outside.txt")


def test_atomic_write_bytes_is_idempotent_but_refuses_different_content(
    tmp_path: Path,
) -> None:
    path = tmp_path / "nested" / "file.bin"

    atomic_write_bytes(path, b"one")
    atomic_write_bytes(path, b"one")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        atomic_write_bytes(path, b"two")

    assert path.read_bytes() == b"one"
    assert sorted(p.name for p in path.parent.iterdir()) == ["file.bin"]


def test_atomic_write_bytes_refuses_a_directory_in_the_way(tmp_path: Path) -> None:
    path = tmp_path / "file.bin"
    path.mkdir()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        atomic_write_bytes(path, b"x")


def test_atomic_write_bytes_overwrite_replaces_content(tmp_path: Path) -> None:
    path = tmp_path / "file.bin"
    atomic_write_text(path, "one")
    atomic_write_bytes(path, b"two", overwrite=True)

    assert path.read_bytes() == b"two"
    assert [p.name for p in tmp_path.iterdir()] == ["file.bin"]


def test_atomic_write_bytes_cleans_its_temp_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_replace(_src: object, _dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("src.data_pipeline.storage.bronze.os.replace", failing_replace)

    with pytest.raises(OSError, match="disk full"):
        atomic_write_bytes(tmp_path / "file.bin", b"x")

    assert list(tmp_path.iterdir()) == []


def test_atomic_write_json_is_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "value.json"
    atomic_write_json(path, {"b": 1, "a": "é"})
    text = path.read_text(encoding="utf-8")

    assert text == '{\n  "a": "é",\n  "b": 1\n}\n'
    # Same dict, other key order: identical bytes, so no FileExistsError.
    atomic_write_json(path, {"a": "é", "b": 1})
    assert json.loads(text) == {"a": "é", "b": 1}


def test_artifact_for_path_rejects_empty_missing_and_outside(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    empty = data_dir / "empty.txt"
    empty.write_bytes(b"")
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"x")
    hashes = FileHashCache()

    for path in (empty, data_dir / "missing.txt", data_dir):
        with pytest.raises(ValueError, match="Artifact is missing or empty"):
            artifact_for_path("full_submission", path, data_dir, hashes)
    with pytest.raises(ValueError, match="Path escapes data directory"):
        artifact_for_path("primary_document", outside, data_dir, hashes)


def test_artifact_for_path_describes_the_file(tmp_path: Path) -> None:
    path = tmp_path / "a" / "f.html"
    path.parent.mkdir()
    path.write_bytes(b"<html/>")

    artifact = artifact_for_path("primary_document", path, tmp_path, FileHashCache())

    assert artifact == RawArtifact(
        role="primary_document",
        relative_path="a/f.html",
        sha256=sha256_bytes(b"<html/>"),
        size_bytes=7,
    )
