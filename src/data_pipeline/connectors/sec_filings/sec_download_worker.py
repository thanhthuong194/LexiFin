"""Run the SEC downloader in a `spawn` worker that is killed at a deadline.

sec-edgar-downloader calls `requests.get` without a timeout, so a form can
hang forever. A thread cannot be stopped and would keep writing into Bronze
after the form was reported failed; a process can. The worker is killed and
joined before the timeout is raised, so nothing is written after that. One
worker serves every form (its rate limiter keeps state across forms).

Files are written through a hidden partial file and a rename: the downloader
skips existing files, so a truncated `full-submission.txt` would never be
fetched again. Partials of a killed worker are removed.
"""

from __future__ import annotations

import multiprocessing
import os
import pickle
import time
import traceback
from collections.abc import Callable
from contextlib import suppress
from datetime import date
from functools import partial
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any, cast

from src.data_pipeline.connectors.sec_filings.sec_edgar import (
    FilingDownloader,
    create_downloader,
    filing_form_root,
    sec_user_agent,
)
from src.data_pipeline.contracts.ingestion import FormType
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Per form; a large first download (8-Ks over 5 years) takes a few minutes.
DEFAULT_FORM_DOWNLOAD_TIMEOUT_SECONDS = 15 * 60.0
# Building the downloader fetches SEC's ticker map.
_START_TIMEOUT_SECONDS = 120.0
# SEC allows 10 requests/s; a new worker's limiter starts empty, so it waits
# this long after the previous worker's last request.
_RATE_WINDOW_SECONDS = 1.0
_STOP_TIMEOUT_SECONDS = 10.0
PARTIAL_SUFFIX = ".lexifin-partial"

DownloaderBuilder = Callable[[], FilingDownloader]


class DownloadTimeoutError(TimeoutError):
    """A form download (or the worker start) passed its deadline."""


class DownloadWorkerError(RuntimeError):
    """The worker died, or raised an error that cannot cross processes."""


def _remove_partials(form_root: Path) -> None:
    for path in form_root.glob(f"*/.*{PARTIAL_SUFFIX}"):
        path.unlink(missing_ok=True)


# --- Parent side -------------------------------------------------------------


class DeadlineDownloader:
    """`FilingDownloader` whose calls run in a worker killed at a deadline."""

    def __init__(
        self,
        build: DownloaderBuilder,
        download_root: Path,
        *,
        timeout_seconds: float = DEFAULT_FORM_DOWNLOAD_TIMEOUT_SECONDS,
    ) -> None:
        self._build = build
        self._download_root = download_root
        self._timeout_seconds = timeout_seconds
        self._context = multiprocessing.get_context("spawn")
        self._process: BaseProcess | None = None
        self._connection: Connection | None = None
        self._killed_at: float | None = None
        self._start()  # a build error raises here, like the in-process downloader

    # The signature mirrors FilingDownloader.get.
    def get(  # noqa: PLR0913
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
        if self._process is not None and not self._process.is_alive():
            self._stop()  # died while idle
        if self._process is None:
            self._start()
        assert self._connection is not None
        form_root = filing_form_root(
            self._download_root, ticker_or_cik, cast(FormType, form)
        )
        # close() (SIGTERM) may have killed a worker mid-write.
        _remove_partials(form_root)
        options = {
            "after": after,
            "before": before,
            "include_amends": include_amends,
            "download_details": download_details,
            "accession_numbers_to_skip": accession_numbers_to_skip,
        }
        try:
            self._connection.send((form, ticker_or_cik, options))
        except OSError as error:
            self._stop(form_root)
            raise DownloadWorkerError("SEC download worker is gone") from error
        result: int = self._receive(
            self._timeout_seconds, f"{form} {ticker_or_cik}", form_root
        )
        return result

    def close(self) -> None:
        """Stop the worker; a later `get` starts a new one."""

        if self._process is None or self._connection is None:
            return
        try:
            self._connection.send(None)
            self._process.join(_STOP_TIMEOUT_SECONDS)
        except OSError:
            pass  # already gone
        self._stop()

    def _start(self) -> None:
        if self._killed_at is not None:
            time.sleep(
                max(0.0, self._killed_at + _RATE_WINDOW_SECONDS - time.monotonic())
            )
        parent_end, child_end = self._context.Pipe()
        process = self._context.Process(
            target=_worker_main,
            args=(self._build, child_end),
            name="sec-download-worker",
            daemon=True,
        )
        process.start()
        child_end.close()
        self._process, self._connection = process, parent_end
        try:
            self._receive(_START_TIMEOUT_SECONDS, "start")
        except Exception:
            self._stop()  # a build error leaves no worker behind
            raise

    def _receive(self, timeout: float, what: str, form_root: Path | None = None) -> Any:
        """The reply; a timeout or death stops the worker before raising."""

        process, connection = self._process, self._connection
        assert process is not None
        assert connection is not None
        ready = wait([connection, process.sentinel], timeout)
        if connection in ready:
            try:
                status, payload = connection.recv()
            except EOFError:
                pass  # died before answering
            else:
                if status == "error":
                    raise payload
                return payload
        self._stop(form_root)
        if not ready:
            raise DownloadTimeoutError(
                f"SEC download worker {what} exceeded {timeout:g} s; worker killed"
            )
        raise DownloadWorkerError(
            f"SEC download worker exited during {what} (exit code {process.exitcode})"
        )

    def _stop(self, form_root: Path | None = None) -> None:
        """Kill and reap the worker: after this it writes nothing more."""

        process, connection = self._process, self._connection
        self._process = self._connection = None
        if process is None or connection is None:
            return
        if process.is_alive():
            process.kill()
            logger.warning("sec_download_worker_killed", pid=process.pid)
        process.join()
        connection.close()
        self._killed_at = time.monotonic()
        if form_root is not None:
            _remove_partials(form_root)


def create_deadline_downloader(
    company_name: str,
    email: str,
    download_root: Path,
    *,
    timeout_seconds: float = DEFAULT_FORM_DOWNLOAD_TIMEOUT_SECONDS,
) -> DeadlineDownloader:
    """The pinned sec-edgar-downloader, run in a worker with a per-form deadline."""

    sec_user_agent(company_name, email)  # reject before starting a process
    return DeadlineDownloader(
        partial(create_downloader, company_name, email, download_root),
        download_root,
        timeout_seconds=timeout_seconds,
    )


# --- Child side --------------------------------------------------------------


def _save_document_atomically(filing_contents: Any, save_path: Path) -> None:
    """Replaces sec-edgar-downloader's `save_document` (a plain write)."""

    save_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = save_path.with_name(
        f".{save_path.name}.{os.getpid()}{PARTIAL_SUFFIX}"
    )
    try:
        partial_path.write_bytes(filing_contents)
        partial_path.replace(save_path)
    finally:
        partial_path.unlink(missing_ok=True)


def _portable(error: Exception) -> Exception:
    """The error with its trace as a note, or a summary if it cannot be pickled."""

    error.add_note("".join(traceback.format_exception(error)).rstrip())
    try:
        pickle.loads(pickle.dumps(error))
    except Exception:  # noqa: BLE001  # any pickling failure falls back
        return DownloadWorkerError(f"{type(error).__name__}: {error}")
    return error


def _worker_main(build: DownloaderBuilder, connection: Connection) -> None:
    """Serve `(form, ticker_or_cik, options)` requests until `None` or EOF."""

    from sec_edgar_downloader import _orchestrator

    # Patch the pinned library (5.1.0 writes in place) in this process only;
    # setattr keeps vulture from flagging the attribute as unused.
    setattr(_orchestrator, "save_document", _save_document_atomically)  # noqa: B010
    # Errors go to the parent, which raises them as if the call were local.
    try:
        downloader = build()
    except Exception as error:  # noqa: BLE001
        connection.send(("error", _portable(error)))
        return
    connection.send(("ok", None))
    with suppress(EOFError):  # the parent is gone
        for form, ticker_or_cik, options in iter(connection.recv, None):
            try:
                result = downloader.get(form, ticker_or_cik, **options)
            except Exception as error:  # noqa: BLE001
                connection.send(("error", _portable(error)))
            else:
                connection.send(("ok", result))
