"""Retry source downloads (iShares CSV, SEC ticker map) that failed transiently.

Transient: a timeout, a connection or protocol error, a 429 or a 5xx response.
Any other response, including 4xx, is returned to the caller at once.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext

import httpx

from src.utils.logger import get_logger

logger = get_logger(__name__)

HTTP_ATTEMPTS = 4
HTTP_RETRY_BASE_SECONDS = 2.0
HTTP_RETRY_MAX_SECONDS = 60.0
_TRANSIENT_ERRORS = (
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
)


def client_or_new(
    client: httpx.Client | None,
) -> AbstractContextManager[httpx.Client]:
    """`client` as is (the caller closes it), else a new client closed on exit."""

    if client is not None:
        return nullcontext(client)
    return httpx.Client(follow_redirects=True, timeout=30.0)


def _delay(attempt: int, response: httpx.Response | None) -> float:
    delay = HTTP_RETRY_BASE_SECONDS * (1 << (attempt - 1))
    retry_after = response.headers.get("retry-after") if response else None
    if retry_after is not None and retry_after.strip().isdigit():
        delay = max(delay, float(retry_after))
    return min(delay, HTTP_RETRY_MAX_SECONDS)


def get_with_retry(
    client: httpx.Client,
    url: str,
    *,
    headers: Mapping[str, str],
    sleep: Callable[[float], None] = time.sleep,
) -> httpx.Response:
    """GET `url`, retrying transient failures with exponential backoff.

    After the last attempt a transient error is raised and a 429/5xx
    response is returned, so the caller's own status handling applies.
    """

    for attempt in range(1, HTTP_ATTEMPTS + 1):
        response: httpx.Response | None = None
        reason: dict[str, object]
        try:
            response = client.get(url, headers=headers)
        except _TRANSIENT_ERRORS as error:
            if attempt == HTTP_ATTEMPTS:
                raise
            reason = {"error_type": type(error).__name__}
        else:
            status = response.status_code
            if attempt == HTTP_ATTEMPTS or not (status == 429 or status >= 500):
                return response
            reason = {"status_code": status}
        logger.warning("http_get_retry", url=url, attempt=attempt, **reason)
        sleep(_delay(attempt, response))
    raise AssertionError("unreachable")
