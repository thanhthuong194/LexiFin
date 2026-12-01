from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from src.data_pipeline.storage import bronze
from src.data_pipeline.storage.bronze import FileHashCache, sha256_bytes

pytestmark = pytest.mark.unit

MARGIN_NS = 2_000_000_000


@pytest.fixture
def hash_calls(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    calls: list[Path] = []
    original = bronze.sha256_file

    def counting(path: Path) -> str:
        calls.append(path)
        return original(path)

    monkeypatch.setattr(bronze, "sha256_file", counting)
    return calls


def _write(path: Path, contents: bytes) -> Path:
    path.write_bytes(contents)
    return path


def test_second_lookup_of_unchanged_file_is_a_hit(
    tmp_path: Path, hash_calls: list[Path]
) -> None:
    path = _write(tmp_path / "a.txt", b"filing")
    cache = FileHashCache()

    assert cache.sha256(path) == sha256_bytes(b"filing")
    assert cache.sha256(path) == sha256_bytes(b"filing")
    assert len(hash_calls) == 1


def test_size_change_is_rehashed(tmp_path: Path, hash_calls: list[Path]) -> None:
    path = _write(tmp_path / "a.txt", b"filing")
    cache = FileHashCache()
    cache.sha256(path)

    _write(path, b"filing, amended")

    assert cache.sha256(path) == sha256_bytes(b"filing, amended")
    assert len(hash_calls) == 2


def test_mtime_change_is_rehashed(tmp_path: Path, hash_calls: list[Path]) -> None:
    path = _write(tmp_path / "a.txt", b"filing")
    cache = FileHashCache()
    cache.sha256(path)

    info = path.stat()
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns - 10**9))

    cache.sha256(path)
    assert len(hash_calls) == 2


def test_same_size_rewrite_with_restored_mtime_is_detected(tmp_path: Path) -> None:
    path = _write(tmp_path / "a.txt", b"filing-A")
    cache = FileHashCache()
    cache.sha256(path)
    before = path.stat()
    time.sleep(0.05)  # past the kernel timestamp tick, so ctime moves

    _write(path, b"filing-B")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))

    assert path.stat().st_mtime_ns == before.st_mtime_ns
    assert cache.sha256(path) == sha256_bytes(b"filing-B")


def test_download_drops_only_entries_not_safely_older_than_its_start(
    tmp_path: Path, hash_calls: list[Path]
) -> None:
    path = _write(tmp_path / "a.txt", b"filing")
    ctime_ns = path.stat().st_ctime_ns
    cache = FileHashCache()
    cache.sha256(path)

    cache.forget_changed_since(ctime_ns + MARGIN_NS + 1)
    cache.sha256(path)
    assert len(hash_calls) == 1

    cache.forget_changed_since(ctime_ns + MARGIN_NS)
    cache.sha256(path)
    assert len(hash_calls) == 2


def test_residual_limit_same_tick_same_size_rewrite_serves_stale_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Documents the known limit; it cannot be produced for real here.

    An outside writer that replaces a hashed file with same-size bytes within
    one ctime tick (and restores mtime) leaves the whole stat key unchanged.
    Linux >= 6.13 hands out fine-grained ctimes once a file's ctime was read
    (multigrain timestamps), and the cache always stats before hashing, so
    the rewrite always gets a new ctime: 0 of 2,000 rewrites kept the key on
    ext4 / kernel 7.0. Coarse-ctime file systems (FAT/exFAT store none) can
    hit it, so stat is pinned here to the pre-rewrite result.
    """

    path = _write(tmp_path / "a.txt", b"filing-A")
    cache = FileHashCache()
    cache.sha256(path)
    pinned = path.stat()
    _write(path, b"filing-B")
    real_stat = Path.stat

    def stat(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if self == path:
            return pinned
        return real_stat(self, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", stat)

    assert bronze.sha256_file(path) == sha256_bytes(b"filing-B")
    assert cache.sha256(path) == sha256_bytes(b"filing-A")  # stale
    assert FileHashCache().sha256(path) == sha256_bytes(b"filing-B")
