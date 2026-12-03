from __future__ import annotations

import codecs
import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel

from src.data_pipeline.contracts.ingestion import RawArtifact
from src.utils.logger import get_logger

logger = get_logger(__name__)


def sha256_bytes(contents: bytes) -> str:
    """Return the SHA-256 digest of bytes."""

    return hashlib.sha256(contents).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it all at once."""

    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Covers coarse file timestamps (kernel tick; FAT mtime has 2 s steps).
_TIMESTAMP_MARGIN_NS = 2_000_000_000


class FileHashCache:
    """Per-run memo of `sha256_file`, valid while a file's stat is unchanged.

    A hit needs the same device, inode, size, mtime and ctime; `touch` cannot
    reset ctime (except on FAT/exFAT, which store none), so a rewrite with
    restored mtime is still rehashed. Residual limit: an outside same-size
    rewrite within the timestamp tick of a hash.
    """

    def __init__(self) -> None:
        self._entries: dict[Path, tuple[tuple[int, ...], str]] = {}

    def sha256(self, path: Path) -> str:
        """Return the file's SHA-256, hashing only when its stat changed."""

        info = path.stat()
        key = (
            info.st_dev,
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
        )
        cached = self._entries.get(path)
        if cached is not None and cached[0] == key:
            return cached[1]
        digest = sha256_file(path)
        self._entries[path] = (key, digest)
        return digest

    def forget_changed_since(self, started_ns: int) -> None:
        """Drop entries a write after `started_ns` could share a stat with.

        Call after an in-run writer (the downloader) finishes: an entry whose
        ctime is safely older than its start is changed by any later write.
        """

        cutoff = started_ns - _TIMESTAMP_MARGIN_NS
        self._entries = {
            path: entry
            for path, entry in self._entries.items()
            if entry[0][-1] < cutoff  # ctime
        }


def relative_to_root(path: Path, root: Path) -> str:
    """Return a POSIX relative path and reject paths outside root."""

    resolved_root = root.resolve()
    try:
        relative = path.resolve().relative_to(resolved_root)
    except ValueError as error:
        raise ValueError(f"Path escapes data directory: {path}") from error
    return relative.as_posix()


def resolve_relative_path(relative_path: str, root: Path) -> Path:
    """Resolve a stored relative path while preventing directory traversal."""

    candidate = (root / relative_path).resolve()
    relative_to_root(candidate, root)
    return candidate


# Stored Bronze paths are relative to the data directory of the ingest that
# wrote them, as the filing manifest records them; SEC Bronze sits under this
# prefix there.
SEC_BRONZE_PREFIX = PurePosixPath("bronze/sec_filings")


@dataclass(frozen=True)
class SecBronze:
    """The SEC Bronze directory a Silver build reads: `sec-edgar-filings/`,
    `_metadata/`.

    Stored paths keep the `bronze/sec_filings/...` form of the filing
    manifest and resolve under `root`, wherever it lives, so Bronze can be
    moved or renamed apart from Silver.
    """

    root: Path

    @classmethod
    def under(cls, data_dir: Path) -> SecBronze:
        """The default layout: `<data_dir>/bronze/sec_filings`."""

        return cls(data_dir / SEC_BRONZE_PREFIX)

    def path(self, stored: str) -> Path:
        """The file a stored path names; it must stay inside `root`."""

        relative = PurePosixPath(stored)
        if relative.parts[: len(SEC_BRONZE_PREFIX.parts)] != SEC_BRONZE_PREFIX.parts:
            raise ValueError(f"Not an SEC Bronze path: {stored}")
        return resolve_relative_path(
            relative.relative_to(SEC_BRONZE_PREFIX).as_posix(), self.root
        )

    def stored(self, path: Path) -> str:
        """The stored form of a file inside `root`."""

        return (SEC_BRONZE_PREFIX / relative_to_root(path, self.root)).as_posix()


def atomic_write_bytes(
    path: Path,
    contents: bytes,
    *,
    overwrite: bool = False,
) -> None:
    """Atomically write bytes, allowing an identical existing immutable file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        if path.is_file() and path.read_bytes() == contents:
            return
        raise FileExistsError(f"Refusing to overwrite different contents: {path}")

    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "wb") as file_handle:
            file_handle.write(contents)
            file_handle.flush()
            os.fsync(file_handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def atomic_write_text(
    path: Path,
    contents: str,
    *,
    overwrite: bool = False,
) -> None:
    """Atomically write UTF-8 text."""

    atomic_write_bytes(path, contents.encode(), overwrite=overwrite)


def _json_value(value: BaseModel | dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return value


def atomic_write_json(
    path: Path,
    value: BaseModel | dict[str, Any],
    *,
    overwrite: bool = False,
) -> None:
    """Atomically write deterministic, human-readable JSON."""

    contents = json.dumps(
        _json_value(value),
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )
    atomic_write_text(path, f"{contents}\n", overwrite=overwrite)


def atomic_write_jsonl(path: Path, values: Iterable[BaseModel]) -> None:
    """Atomically write one compact JSON object per line."""

    lines = [
        json.dumps(value.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
        for value in values
    ]
    atomic_write_text(path, "".join(f"{line}\n" for line in lines))


def _jsonl_line(value: BaseModel) -> bytes:
    line = json.dumps(value.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
    return f"{line}\n".encode()


def append_jsonl_many(path: Path, values: Iterable[BaseModel]) -> None:
    """Append and fsync JSONL model records with one open and one fsync.

    Writes the same bytes as `append_jsonl` per value. When the file does not
    end with a newline (a write torn by a crash), a newline goes first, so the
    fragment stays on its own line (`read_jsonl` skips it) and is never
    rewritten.
    """

    payload = b"".join(_jsonl_line(value) for value in values)
    if not payload:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as file_handle:
        if file_handle.seek(0, os.SEEK_END) > 0:
            file_handle.seek(-1, os.SEEK_END)
            if file_handle.read(1) != b"\n":
                payload = b"\n" + payload
        file_handle.write(payload)
        file_handle.flush()
        os.fsync(file_handle.fileno())


def append_jsonl(path: Path, value: BaseModel) -> None:
    """Append and fsync one JSONL model record (see `append_jsonl_many`)."""

    append_jsonl_many(path, (value,))


# Endings tried on a JSON fragment: close an open string (plain, after a
# backslash, inside a \uXXXX escape), then finish a cut number or literal.
_STRING_ENDINGS = ("", '"', 'n"', '0"', '00"', '000"', '0000"')
_TOKEN_ENDINGS = ("", "0", "rue", "ue", "e", "alse", "lse", "se", "ull", "ll", "l")


def _is_torn_json_object(raw: bytes) -> bool:
    """Whether `raw` is a JSON object cut short, as a crash mid-write leaves it.

    Once its last token is finished, a cut-short object fails to parse only
    at the very end (more input expected); any other invalid text fails
    earlier.
    """

    # A cut inside a multi-byte character leaves an incomplete sequence;
    # the incremental decoder holds it back instead of failing.
    try:
        text = codecs.getincrementaldecoder("utf-8")().decode(
            raw.rstrip(b"\r\n"), final=False
        )
    except UnicodeDecodeError:
        return False
    if not text.lstrip().startswith("{"):
        return False
    for string_end in _STRING_ENDINGS:
        for token_end in _TOKEN_ENDINGS:
            candidate = text + string_end + token_end
            try:
                json.loads(candidate)
            except json.JSONDecodeError as error:
                if error.pos < len(candidate):
                    continue
            return True
    return False


def iter_jsonl_lines(path: Path) -> Iterator[tuple[bytes, dict[str, Any]]]:
    """Each JSONL object with its raw line (bytes, newline kept), in file order.

    Blank lines are skipped. A line holding a JSON object cut short (a write
    torn by a crash, kept on its own line by `append_jsonl`) is skipped with a
    warning; any other invalid line raises. A missing file raises.
    """

    with path.open("rb") as file_handle:
        for line_number, raw in enumerate(file_handle, start=1):
            try:
                line = raw.decode("utf-8")
                if not line.strip():
                    continue
                value = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                if _is_torn_json_object(raw):
                    logger.warning(
                        "jsonl_torn_line_skipped",
                        path=str(path),
                        line_number=line_number,
                        size_bytes=len(raw),
                        terminated=raw.endswith(b"\n"),
                    )
                    continue
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from error
            if not isinstance(value, dict):
                # Malformed file content, not a caller type error; callers
                # handle ValueError for every kind of invalid JSONL.
                raise ValueError(f"Expected JSON object at {path}:{line_number}")  # noqa: TRY004
            yield raw, value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL objects (see `iter_jsonl_lines`), empty when the file is absent."""

    if not path.exists():
        return []
    return [record for _, record in iter_jsonl_lines(path)]


def artifact_for_path(
    role: Literal["full_submission", "primary_document"],
    path: Path,
    data_dir: Path,
    hashes: FileHashCache,
) -> RawArtifact:
    """Create verified artifact metadata for a file under data_dir."""

    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Artifact is missing or empty: {path}")
    return RawArtifact(
        role=role,
        relative_path=relative_to_root(path, data_dir),
        sha256=hashes.sha256(path),
        size_bytes=path.stat().st_size,
    )
