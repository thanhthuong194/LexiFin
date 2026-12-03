from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from src.data_pipeline.contracts.ingestion import FilingManifestEntry
from src.data_pipeline.pipelines.sec_state import load_manifest
from src.data_pipeline.storage import bronze
from src.data_pipeline.storage.bronze import (
    append_jsonl,
    append_jsonl_many,
    read_jsonl,
)

pytestmark = pytest.mark.unit


class _Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def warning(self, event: str, **kwargs: Any) -> None:
        self.events.append((event, kwargs))


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    recorder = _Recorder()
    monkeypatch.setattr(bronze, "logger", recorder)
    return recorder


def _entry(accession: str, error: str | None = None) -> FilingManifestEntry:
    return FilingManifestEntry.model_validate(
        {
            "run_id": "run-1",
            "filing_id": f"0000320193:10-K:{accession}",
            "cik": "0000320193",
            "accession_number": accession,
            "form": "10-K",
            "status": "failed" if error else "success",
            "error": error,
            "recorded_at": datetime(2026, 1, 1, tzinfo=UTC),
        }
    )


def _line(entry: FilingManifestEntry) -> bytes:
    data = entry.model_dump(mode="json")
    return json.dumps(data, ensure_ascii=False, sort_keys=True).encode() + b"\n"


ENTRIES = [_entry("a-1"), _entry("a-2", error="bröken ✓"), _entry("a-3")]


def test_append_many_writes_same_bytes_as_repeated_append(tmp_path: Path) -> None:
    one, many = tmp_path / "one.jsonl", tmp_path / "sub" / "many.jsonl"
    for entry in ENTRIES:
        append_jsonl(one, entry)
    append_jsonl_many(many, ENTRIES[:1])
    append_jsonl_many(many, ENTRIES[1:])

    assert one.read_bytes() == many.read_bytes()
    assert one.read_bytes() == b"".join(_line(entry) for entry in ENTRIES)


def test_append_many_of_nothing_creates_no_file(tmp_path: Path) -> None:
    path = tmp_path / "m.jsonl"
    append_jsonl_many(path, [])
    assert not path.exists()


def test_append_many_fsyncs_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(bronze.os, "fsync", calls.append)
    append_jsonl_many(tmp_path / "m.jsonl", ENTRIES)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "torn",
    [
        b'{"accession_number": "a-9", "art',
        b'{"accession_number": "a-9", "error": "br\xc3',  # cut inside a UTF-8 char
        b'{"accession_number": "a-9", "error": "x\\u00',
        b'{"accession_number": "a-9", "artifacts": [{"size_bytes": 12',
        b'{"accession_number": "a-9", "artifacts": [{}], "x": tr',
        b'{"accession_number"',
        b"{",
    ],
)
@pytest.mark.parametrize("append", [append_jsonl_many, "single"])
def test_torn_tail_is_skipped_and_append_starts_a_new_line(
    tmp_path: Path, log: _Recorder, torn: bytes, append: Any
) -> None:
    path = tmp_path / "manifest.jsonl"
    path.write_bytes(_line(ENTRIES[0]) + torn)

    assert read_jsonl(path) == [ENTRIES[0].model_dump(mode="json")]
    assert log.events[0][0] == "jsonl_torn_line_skipped"
    assert log.events[0][1]["line_number"] == 2
    assert log.events[0][1]["terminated"] is False

    if append == "single":
        for entry in ENTRIES[1:]:
            append_jsonl(path, entry)
    else:
        append(path, ENTRIES[1:])

    # The fragment is kept (never rewritten) on its own line.
    assert path.read_bytes() == (
        _line(ENTRIES[0]) + torn + b"\n" + _line(ENTRIES[1]) + _line(ENTRIES[2])
    )
    assert load_manifest(path) == tuple(ENTRIES)
    assert log.events[-1][1]["line_number"] == 2
    assert log.events[-1][1]["terminated"] is True


def test_unterminated_complete_last_line_is_kept(tmp_path: Path) -> None:
    path = tmp_path / "m.jsonl"
    path.write_bytes(_line(ENTRIES[0]).rstrip(b"\n"))
    assert len(read_jsonl(path)) == 1
    append_jsonl(path, ENTRIES[1])
    assert path.read_bytes() == _line(ENTRIES[0]) + _line(ENTRIES[1])


@pytest.mark.parametrize(
    "bad",
    [
        b"not json\n",
        b'{"a": 1}}\n',
        b'{"a": 1 2\n',
        b'"text"\n',
        b"[1, 2\n",
        b"\xff\xfe\n",
    ],
)
@pytest.mark.parametrize("where", ["middle", "terminated_last", "unterminated_last"])
def test_other_invalid_lines_still_raise(
    tmp_path: Path, log: _Recorder, bad: bytes, where: str
) -> None:
    path = tmp_path / "m.jsonl"
    good = _line(ENTRIES[0])
    if where == "middle":
        contents = good + bad + good
    elif where == "terminated_last":
        contents = good + bad
    else:
        contents = good + bad.rstrip(b"\n")
    path.write_bytes(contents)

    with pytest.raises(ValueError, match=r"m\.jsonl:2"):
        read_jsonl(path)
    assert log.events == []


def test_non_object_line_still_raises(tmp_path: Path) -> None:
    path = tmp_path / "m.jsonl"
    path.write_bytes(b"[1, 2]\n")
    with pytest.raises(ValueError, match="Expected JSON object"):
        read_jsonl(path)
