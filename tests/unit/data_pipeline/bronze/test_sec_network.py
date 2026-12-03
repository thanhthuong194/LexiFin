from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from datetime import date
from functools import partial
from pathlib import Path

import httpx
import pytest
from sec_edgar_downloader import _orchestrator

from src.data_pipeline.connectors.sec_filings import http_retry
from src.data_pipeline.connectors.sec_filings.ishares import (
    IVV_HOLDINGS_URL,
    IVV_LATEST_HOLDINGS_URL,
    download_ivv_holdings,
)
from src.data_pipeline.connectors.sec_filings.sec_download_worker import (
    PARTIAL_SUFFIX,
    DeadlineDownloader,
    DownloadTimeoutError,
    DownloadWorkerError,
    _save_document_atomically,
)
from src.data_pipeline.connectors.sec_filings.sec_edgar import (
    SEC_COMPANY_TICKERS_URL,
    download_company_tickers,
)

TICKERS = b'{"0": {"cik_str": 1, "ticker": "AAA", "title": "AAA Corp"}}'
HOLDINGS = b'"Fund Holdings as of","Sep 22, 2026"\n"Ticker","Name"\n'
Step = int | type[Exception]


def _scripted(
    steps: list[Step], content: bytes = TICKERS
) -> tuple[httpx.Client, list[str]]:
    """Client answering each request with the next status or raising the error."""

    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        step = steps[min(len(seen), len(steps)) - 1]
        if isinstance(step, int):
            headers = {"retry-after": "30"} if step == 429 else {}
            return httpx.Response(step, content=content, headers=headers)
        raise step("boom", request=request)  # type: ignore[call-arg]

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def _tickers(client: httpx.Client, sleeps: list[float]) -> bytes:
    return download_company_tickers(
        "LexiFin", "test@example.com", client, sleep=sleeps.append
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("steps", "expected_sleeps"),
    [
        ([503, 200], [2.0]),
        ([500, 502, 200], [2.0, 4.0]),
        ([429, 200], [30.0]),  # Retry-After longer than the backoff
        ([httpx.ConnectError, 200], [2.0]),
        ([httpx.ReadTimeout, httpx.RemoteProtocolError, 200], [2.0, 4.0]),
    ],
)
def test_ticker_download_retries_transient_failures(
    steps: list[Step], expected_sleeps: list[float]
) -> None:
    client, seen = _scripted(steps)
    sleeps: list[float] = []

    assert _tickers(client, sleeps) == TICKERS
    assert seen == [SEC_COMPANY_TICKERS_URL] * len(steps)
    assert sleeps == expected_sleeps


@pytest.mark.unit
@pytest.mark.parametrize("status", [400, 403, 404])
def test_ticker_download_does_not_retry_other_4xx(status: int) -> None:
    client, seen = _scripted([status, 200])
    sleeps: list[float] = []

    with pytest.raises(httpx.HTTPStatusError):
        _tickers(client, sleeps)
    assert len(seen) == 1
    assert sleeps == []


@pytest.mark.unit
def test_ticker_download_raises_when_retries_are_exhausted() -> None:
    attempts = http_retry.HTTP_ATTEMPTS
    client, seen = _scripted([503])
    sleeps: list[float] = []
    with pytest.raises(httpx.HTTPStatusError, match="503"):
        _tickers(client, sleeps)
    assert len(seen) == attempts
    assert sleeps == [2.0, 4.0, 8.0]

    client, seen = _scripted([httpx.ConnectError])
    with pytest.raises(httpx.ConnectError):
        _tickers(client, [])
    assert len(seen) == attempts


@pytest.mark.unit
def test_backoff_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(http_retry, "HTTP_ATTEMPTS", 8)
    client, _seen = _scripted([503])
    sleeps: list[float] = []
    with pytest.raises(httpx.HTTPStatusError):
        _tickers(client, sleeps)
    assert sleeps == [2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0]


def _holdings_client(
    legacy: list[Step], latest: list[Step]
) -> tuple[httpx.Client, list[str]]:
    seen: list[str] = []
    steps_by_url = {
        IVV_HOLDINGS_URL: iter(legacy),
        IVV_LATEST_HOLDINGS_URL: iter(latest),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen.append(url)
        step = next(steps_by_url[url])
        if isinstance(step, int):
            if step != 200:
                return httpx.Response(step, content=b"<html>error</html>")
            headers = {"content-type": "text/csv"}
            return httpx.Response(step, content=HOLDINGS, headers=headers)
        raise step("boom", request=request)  # type: ignore[call-arg]

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


@pytest.mark.unit
def test_holdings_download_retries_each_url() -> None:
    client, seen = _holdings_client([httpx.ConnectError, 200], [])
    sleeps: list[float] = []
    assert download_ivv_holdings(client, sleep=sleeps.append) == HOLDINGS
    assert seen == [IVV_HOLDINGS_URL] * 2
    assert sleeps == [2.0]

    # Legacy URL still failing after retries: the fallback URL, also retried.
    client, seen = _holdings_client([503] * 4, [502, 200])
    sleeps = []
    assert download_ivv_holdings(client, sleep=sleeps.append) == HOLDINGS
    assert seen == [IVV_HOLDINGS_URL] * 4 + [IVV_LATEST_HOLDINGS_URL] * 2
    assert sleeps == [2.0, 4.0, 8.0, 2.0]


@pytest.mark.unit
def test_holdings_download_404_falls_back_without_retry() -> None:
    client, seen = _holdings_client([404], [404])
    sleeps: list[float] = []
    with pytest.raises(httpx.HTTPStatusError, match="404"):
        download_ivv_holdings(client, sleep=sleeps.append)
    assert seen == [IVV_HOLDINGS_URL, IVV_LATEST_HOLDINGS_URL]
    assert sleeps == []


# --- download deadline ------------------------------------------------------
# The fake runs in a spawned worker, so it is a module-level class (picklable).


class UnpicklableError(Exception):
    def __init__(self, first: str, second: str) -> None:
        super().__init__(f"{first}/{second}")


class WorkerFake:
    """Behaves according to the form: quick write, hang, raise or die."""

    def __init__(self, root: Path, hang_seconds: float) -> None:
        self.root = root
        self.hang_seconds = hang_seconds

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
        folder = self.root / "sec-edgar-filings" / ticker_or_cik / form / "acc-1"
        if form == "10-K":
            # Through the library's (patched) writer, like the real downloader.
            _orchestrator.save_document(
                f"pid {os.getpid()}".encode(), folder / "full-submission.txt"
            )
            return len(accession_numbers_to_skip) + 1
        if form == "HANG":
            folder.mkdir(parents=True)
            (folder / f".full-submission.txt.1{PARTIAL_SUFFIX}").write_bytes(b"half")
            time.sleep(self.hang_seconds)
            (folder / "late.txt").write_bytes(b"written after the deadline")
            return 1
        if form == "BAD":
            raise ValueError("bad form")
        if form == "WEIRD":
            raise UnpicklableError("a", "b")
        os._exit(3)


def broken_build(root: Path) -> WorkerFake:
    raise PermissionError(f"cannot build in {root}")


def _get(
    downloader: DeadlineDownloader, form: str, skip: set[str] | None = None
) -> int:
    return downloader.get(
        form,
        "0000000001",
        after=date(2025, 1, 1),
        before=date(2026, 1, 1),
        include_amends=False,
        download_details=True,
        accession_numbers_to_skip=skip or set(),
    )


@pytest.fixture
def make_downloader(
    tmp_path: Path,
) -> Iterator[Callable[[float], DeadlineDownloader]]:
    made: list[DeadlineDownloader] = []

    def make(timeout_seconds: float) -> DeadlineDownloader:
        downloader = DeadlineDownloader(
            partial(WorkerFake, tmp_path, 3.0),
            tmp_path,
            timeout_seconds=timeout_seconds,
        )
        made.append(downloader)
        return downloader

    yield make
    for downloader in made:
        downloader.close()


@pytest.mark.unit
def test_deadline_downloader_runs_the_download_in_a_worker(
    tmp_path: Path, make_downloader: Callable[[float], DeadlineDownloader]
) -> None:
    downloader = make_downloader(30.0)

    assert _get(downloader, "10-K", {"x", "y"}) == 3
    written = tmp_path / "sec-edgar-filings/0000000001/10-K/acc-1/full-submission.txt"
    worker_pid = int(written.read_text().removeprefix("pid "))
    assert worker_pid != os.getpid()
    assert not list(tmp_path.rglob(f"*{PARTIAL_SUFFIX}"))
    # The same worker serves the next form.
    written.unlink()
    assert _get(downloader, "10-K") == 1
    assert int(written.read_text().removeprefix("pid ")) == worker_pid


@pytest.mark.unit
def test_deadline_kills_the_worker_before_reporting_the_timeout(
    tmp_path: Path, make_downloader: Callable[[float], DeadlineDownloader]
) -> None:
    downloader = make_downloader(0.5)
    folder = tmp_path / "sec-edgar-filings/0000000001/HANG/acc-1"

    started = time.monotonic()
    with pytest.raises(DownloadTimeoutError, match="HANG 0000000001"):
        _get(downloader, "HANG")
    assert time.monotonic() - started < 2.5
    # The killed worker's partial file is gone; it never writes again.
    assert list(folder.iterdir()) == []
    time.sleep(3.5)
    assert not (folder / "late.txt").exists()
    # The next form gets a new worker.
    assert _get(downloader, "10-K") == 1


@pytest.mark.unit
def test_worker_errors_keep_their_type_and_the_worker(
    make_downloader: Callable[[float], DeadlineDownloader],
) -> None:
    downloader = make_downloader(30.0)

    with pytest.raises(ValueError, match="bad form") as raised:
        _get(downloader, "BAD")
    assert any("Traceback" in note for note in raised.value.__notes__)
    with pytest.raises(DownloadWorkerError, match="UnpicklableError: a/b"):
        _get(downloader, "WEIRD")
    assert _get(downloader, "10-K") == 1


@pytest.mark.unit
def test_worker_death_is_an_error_and_the_next_form_restarts(
    make_downloader: Callable[[float], DeadlineDownloader],
) -> None:
    downloader = make_downloader(30.0)

    with pytest.raises(DownloadWorkerError, match="exit code 3"):
        _get(downloader, "DIE")
    assert _get(downloader, "10-K") == 1


@pytest.mark.unit
def test_build_error_is_raised_by_the_constructor(tmp_path: Path) -> None:
    with pytest.raises(PermissionError, match="cannot build"):
        DeadlineDownloader(partial(broken_build, tmp_path), tmp_path)


@pytest.mark.unit
def test_atomic_save_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "a" / "full-submission.txt"
    _save_document_atomically(b"contents", target)
    assert target.read_bytes() == b"contents"

    def fail(_self: Path, _target: Path) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", fail)
    other = tmp_path / "a" / "primary-document.html"
    with pytest.raises(OSError, match="disk full"):
        _save_document_atomically(b"html", other)
    assert sorted(path.name for path in target.parent.iterdir()) == [target.name]


@pytest.mark.unit
def test_worker_that_died_while_idle_is_replaced(
    make_downloader: Callable[[float], DeadlineDownloader],
) -> None:
    downloader = make_downloader(30.0)
    process = downloader._process
    assert process is not None
    process.kill()
    process.join()

    assert _get(downloader, "10-K") == 1
    assert downloader._process is not process


@pytest.mark.unit
def test_partial_left_by_a_stopped_worker_is_removed_before_the_next_form(
    tmp_path: Path, make_downloader: Callable[[float], DeadlineDownloader]
) -> None:
    # close() after a SIGTERM may kill a worker mid-write without cleanup.
    stale = tmp_path / f"sec-edgar-filings/0000000001/10-K/acc-1/.x{PARTIAL_SUFFIX}"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"half")
    downloader = make_downloader(30.0)

    _get(downloader, "10-K")

    assert not stale.exists()
