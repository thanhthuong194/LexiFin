"""Guards for the patch of sec-edgar-downloader's private writer.

`sec_download_worker` replaces `_orchestrator.save_document` with an atomic
write. These tests fail loudly when a library upgrade renames, re-signs or
inlines that function, and run the library's own download loop (SEC gateway
stubbed, no network) in the worker to show every file goes through the patch.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import time
from collections.abc import Iterator
from datetime import date
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest
from sec_edgar_downloader import _orchestrator

from src.data_pipeline.connectors.sec_filings.sec_download_worker import (
    PARTIAL_SUFFIX,
    DeadlineDownloader,
    DownloadTimeoutError,
    _save_document_atomically,
)
from src.data_pipeline.connectors.sec_filings.sec_edgar import (
    FilingDownloader,
    create_downloader,
)

PINNED_VERSION = "5.1.0"
CIK = "0000000001"
ACCESSION = "0000000001-25-000001"
SUBMISSION = b"<SEC-DOCUMENT>" + b"x" * 4096 + b"</SEC-DOCUMENT>\n"
PRIMARY = b"<html>" + b"y" * 4096 + b"</html>\n"
HANG_FLAG = "hang-next-write"


@pytest.mark.unit
def test_pinned_library_version() -> None:
    assert version("sec-edgar-downloader") == PINNED_VERSION, (
        "sec-edgar-downloader changed: re-check that "
        "sec_download_worker._save_document_atomically still replaces "
        "_orchestrator.save_document (signature, call sites) before updating "
        "PINNED_VERSION"
    )


@pytest.mark.unit
def test_save_document_signature_matches_the_patch() -> None:
    original = getattr(_orchestrator, "save_document", None)
    assert callable(original), "_orchestrator.save_document is gone"
    expected = ["filing_contents", "save_path"]
    assert list(inspect.signature(original).parameters) == expected
    assert list(inspect.signature(_save_document_atomically).parameters) == expected


def _calls_by_function(tree: ast.Module) -> dict[str, list[ast.Call]]:
    calls: dict[str, list[ast.Call]] = {}
    for function in ast.walk(tree):
        if isinstance(function, ast.FunctionDef):
            calls[function.name] = [
                node for node in ast.walk(function) if isinstance(node, ast.Call)
            ]
    return calls


@pytest.mark.unit
def test_orchestrator_writes_only_through_save_document() -> None:
    """Two call sites, both by module-global name, so the setattr patch applies.

    `fetch_and_save_filings` saves `full-submission.txt` and, with
    `download_details`, the primary document. A call via another name (an
    alias, `from ... import`) or an inlined write would bypass the patch.
    """

    tree = ast.parse(inspect.getsource(_orchestrator))
    calls = _calls_by_function(tree)
    save_calls = {
        name: [
            call
            for call in function_calls
            if isinstance(call.func, ast.Name) and call.func.id == "save_document"
        ]
        for name, function_calls in calls.items()
    }
    assert {name: len(found) for name, found in save_calls.items() if found} == {
        "fetch_and_save_filings": 2
    }
    # The name is not rebound or imported under another name in the module.
    bindings = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Assign, ast.ImportFrom))
        and "save_document" in ast.dump(node)
    ]
    assert bindings == []
    # Only save_document itself writes files.
    writers = {
        name
        for name, function_calls in calls.items()
        for call in function_calls
        if isinstance(call.func, ast.Attribute)
        and call.func.attr in {"write_bytes", "write_text", "open"}
        or isinstance(call.func, ast.Name)
        and call.func.id == "open"
    }
    assert writers == {"save_document"}


# --- the library's download loop in the worker -------------------------------
# Runs in a spawned worker: module-level, picklable, no network. Writes are
# recorded in a JSON-lines log because the worker cannot return them.


def _final_name(partial_name: str) -> str:
    # ".full-submission.txt.<pid>.lexifin-partial" -> "full-submission.txt"
    return partial_name.removeprefix(".").removesuffix(PARTIAL_SUFFIX).rsplit(".", 1)[0]


def stubbed_library_downloader(root: Path, log: Path) -> FilingDownloader:
    """The real Downloader with the SEC gateway stubbed and writes observed."""

    def ticker_metadata(_user_agent: str) -> dict[str, Any]:
        return {"fields": ["cik", "name", "ticker", "exchange"], "data": []}

    def available_filings(_uri: str, _user_agent: str) -> dict[str, Any]:
        recent = {
            "accessionNumber": [ACCESSION],
            "form": ["10-K"],
            "primaryDocument": ["doc10k.htm"],
            "filingDate": ["2025-02-01"],
        }
        return {"filings": {"recent": recent, "files": []}}

    def download_filing(uri: str, _user_agent: str) -> bytes:
        return SUBMISSION if uri.endswith(f"{ACCESSION}.txt") else PRIMARY

    setattr(_orchestrator, "get_ticker_metadata", ticker_metadata)  # noqa: B010
    setattr(_orchestrator, "get_list_of_available_filings", available_filings)  # noqa: B010
    setattr(_orchestrator, "download_filing", download_filing)  # noqa: B010

    write_bytes = Path.write_bytes

    def observed_write(path: Path, data: Any) -> int:
        final = path.with_name(_final_name(path.name))
        event = {
            "name": path.name,
            "partial": path.name.endswith(PARTIAL_SUFFIX),
            "final_exists_before": final.exists(),
        }
        # Half the bytes, then check the final name still does not exist.
        written = write_bytes(path, data[: len(data) // 2])
        event["final_exists_mid_write"] = final.exists()
        with log.open("a") as handle:
            handle.write(json.dumps(event) + "\n")
        flag = root / HANG_FLAG
        if flag.exists():
            flag.unlink()
            time.sleep(60)  # killed at the deadline, mid-write
        with path.open("ab") as handle:
            written += handle.write(data[len(data) // 2 :])
        return written

    setattr(Path, "write_bytes", observed_write)  # noqa: B010
    return create_downloader("LexiFin", "test@example.com", root)


def _events(log: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in log.read_text().splitlines()]


def _get(downloader: DeadlineDownloader) -> int:
    return downloader.get(
        "10-K",
        CIK,
        after=date(2025, 1, 1),
        before=date(2026, 1, 1),
        include_amends=False,
        download_details=True,
        accession_numbers_to_skip=set(),
    )


@pytest.fixture
def library_downloader(tmp_path: Path) -> Iterator[DeadlineDownloader]:
    downloader = DeadlineDownloader(
        partial(stubbed_library_downloader, tmp_path, tmp_path / "writes.jsonl"),
        tmp_path,
        timeout_seconds=5.0,
    )
    yield downloader
    downloader.close()


@pytest.mark.unit
def test_library_download_writes_through_the_atomic_path(
    tmp_path: Path, library_downloader: DeadlineDownloader
) -> None:
    assert _get(library_downloader) == 1

    folder = tmp_path / "sec-edgar-filings" / CIK / "10-K" / ACCESSION
    assert sorted(path.name for path in folder.iterdir()) == [
        "full-submission.txt",
        "primary-document.html",
    ]
    assert (folder / "full-submission.txt").read_bytes() == SUBMISSION
    assert (folder / "primary-document.html").read_bytes() == PRIMARY
    events = _events(tmp_path / "writes.jsonl")
    # Both library call sites went through the patch: only partial files were
    # written, and the final name appeared only after the rename.
    assert [_final_name(event["name"]) for event in events] == [
        "full-submission.txt",
        "primary-document.html",
    ]
    assert all(event["partial"] for event in events)
    assert not any(event["final_exists_before"] for event in events)
    assert not any(event["final_exists_mid_write"] for event in events)
    assert all(str(os.getpid()) not in event["name"] for event in events)


@pytest.mark.unit
def test_kill_mid_write_leaves_nothing_and_the_retry_completes(
    tmp_path: Path, library_downloader: DeadlineDownloader
) -> None:
    (tmp_path / HANG_FLAG).write_bytes(b"")
    folder = tmp_path / "sec-edgar-filings" / CIK / "10-K" / ACCESSION

    with pytest.raises(DownloadTimeoutError):
        _get(library_downloader)

    # Half of the submission was on disk under the partial name when the
    # worker was killed; the final name was never created and the partial
    # file was removed, so the library will fetch the filing again.
    assert [
        event["final_exists_mid_write"] for event in _events(tmp_path / "writes.jsonl")
    ] == [False]
    assert list(folder.iterdir()) == []
    assert _get(library_downloader) == 1
    assert (folder / "full-submission.txt").read_bytes() == SUBMISSION
    assert (folder / "primary-document.html").read_bytes() == PRIMARY
    assert not list(tmp_path.rglob(f"*{PARTIAL_SUFFIX}"))
