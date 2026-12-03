"""Download and parse the iShares IVV holdings CSV (the universe source)."""

from __future__ import annotations

import csv
import io
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime

import httpx
import polars as pl

from src.data_pipeline.connectors.sec_filings.http_retry import get_with_retry
from src.utils.logger import get_logger

logger = get_logger(__name__)

IVV_HOLDINGS_URL = (
    "https://www.ishares.com/us/products/239726/ishares-core-sp-500-etf/"
    "1467271812596.ajax?fileType=csv&fileName=IVV_holdings&dataType=fund"
)
IVV_PRODUCT_URL = "https://www.ishares.com/us/products/239726/ishares-core-sp-500-etf"
IVV_LATEST_HOLDINGS_URL = (
    "https://www.ishares.com/us/products/239726/"
    "ishares-core-s-p-500-etf/latest-holdings.csv"
)
ISHARES_HEADERS = {
    "Accept": "text/csv,text/plain;q=0.9,*/*;q=0.8",
    "Referer": IVV_PRODUCT_URL,
    "User-Agent": "Mozilla/5.0 (compatible; LexiFin/0.1; IVV holdings ingestion)",
}
TEXT_COLUMNS = ("Ticker", "Name", "Asset Class")
REQUIRED_COLUMNS = (*TEXT_COLUMNS, "Weight (%)")  # output columns
# Old format first; iShares replaced "Weight (%)" with "Market Weight" in 2026-11.
WEIGHT_COLUMNS = ("Weight (%)", "Market Weight")
# Equity rows with weight "-" are dropped; more than this many (rows, or share
# of Equity rows if larger) means a format change, not a few unlisted holdings.
MAX_UNWEIGHTED_EQUITY_ROWS = 10
MAX_UNWEIGHTED_EQUITY_SHARE = 0.02


@dataclass(frozen=True)
class ParsedIVVHoldings:
    """Parsed IVV equity holdings and their source date."""

    holdings_as_of_date: date
    rows: pl.DataFrame


def _get_holdings(client: httpx.Client, sleep: Callable[[float], None]) -> bytes:
    # The ajax URL sometimes answers 403/404 or an HTML page; the plain CSV
    # link is the fallback.
    response = get_with_retry(
        client, IVV_HOLDINGS_URL, headers=ISHARES_HEADERS, sleep=sleep
    )
    if response.status_code in {403, 404} or not _is_holdings_csv(response):
        response = get_with_retry(
            client, IVV_LATEST_HOLDINGS_URL, headers=ISHARES_HEADERS, sleep=sleep
        )
    response.raise_for_status()
    if not _is_holdings_csv(response):
        content_type = response.headers.get("content-type", "unknown")
        raise ValueError(
            f"iShares returned a non-holdings payload (content-type={content_type!r})"
        )
    return response.content


def _is_holdings_csv(response: httpx.Response) -> bool:
    content_type = response.headers.get("content-type", "").lower()
    contents = response.content
    return (
        "html" not in content_type
        and b"Fund Holdings as of" in contents
        and b"Ticker" in contents
    )


def download_ivv_holdings(
    client: httpx.Client | None = None,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """Download the unmodified IVV holdings CSV bytes, retrying transient errors."""

    if client is None:
        with httpx.Client(follow_redirects=True, timeout=30.0) as owned_client:
            return _get_holdings(owned_client, sleep)
    return _get_holdings(client, sleep)


def _parse_holdings_date(rows: list[list[str]]) -> date:
    for row in rows:
        for index, value in enumerate(row):
            if value.strip().lower() != "fund holdings as of":
                continue
            for candidate in row[index + 1 :]:
                cleaned = candidate.strip()
                for date_format in ("%b %d, %Y", "%B %d, %Y", "%Y-%m-%d"):
                    try:
                        # Only the calendar date is kept, so no timezone applies.
                        return datetime.strptime(cleaned, date_format).date()  # noqa: DTZ007
                    except ValueError:
                        continue
    raise ValueError("Could not parse 'Fund Holdings as of' from IVV CSV")


def parse_ivv_holdings(raw_csv: bytes) -> ParsedIVVHoldings:
    """Parse raw IVV CSV bytes using a dynamically discovered header."""

    try:
        text = raw_csv.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("IVV holdings CSV is not valid UTF-8") from error

    lines = text.splitlines()
    parsed_rows = list(csv.reader(lines))
    holdings_date = _parse_holdings_date(parsed_rows)

    header_index = next(
        (
            index
            for index, row in enumerate(parsed_rows)
            if any(value.strip() == "Ticker" for value in row)
        ),
        None,
    )
    if header_index is None:
        raise ValueError("Could not find a CSV header containing 'Ticker'")

    table_bytes = "\n".join(lines[header_index:]).encode()
    try:
        table = pl.read_csv(
            io.BytesIO(table_bytes),
            infer_schema=False,
            truncate_ragged_lines=True,
        )
    except pl.exceptions.PolarsError as error:
        raise ValueError("Could not parse the IVV holdings table") from error

    missing = sorted(set(TEXT_COLUMNS) - set(table.columns))
    if missing:
        raise ValueError(f"IVV holdings is missing required columns: {missing}")
    weight_column = next((c for c in WEIGHT_COLUMNS if c in table.columns), None)
    if weight_column is None:
        raise ValueError(
            f"IVV holdings has no weight column {list(WEIGHT_COLUMNS)}; "
            f"found {table.columns}"
        )

    table = table.with_columns(
        pl.col(*TEXT_COLUMNS).str.strip_chars(),
        pl.col(weight_column)
        .alias("Weight (%)")
        .str.replace_all(",", "")
        .str.replace_all("%", "")
        .str.strip_chars(),
    ).filter(pl.col("Asset Class").str.to_uppercase() == "EQUITY")
    # iShares prints "-" for holdings without a weight (unlisted stock,
    # warrants); they are dropped, any other non-number still rejects.
    unweighted = table["Weight (%)"] == "-"
    dropped = int(unweighted.sum())
    limit = max(MAX_UNWEIGHTED_EQUITY_ROWS, MAX_UNWEIGHTED_EQUITY_SHARE * table.height)
    if dropped > limit:
        raise ValueError(
            f"IVV holdings has {dropped} of {table.height} Equity rows without "
            f"weight (limit {limit:g})"
        )
    for ticker in table.filter(unweighted)["Ticker"]:
        logger.warning("ivv_holding_without_weight", ticker=ticker)
    table = table.filter(~unweighted).with_columns(
        pl.col("Weight (%)").cast(pl.Float64, strict=False)
    )

    if table.is_empty():
        raise ValueError("IVV holdings contains no Equity rows")
    if table["Weight (%)"].null_count():
        raise ValueError("IVV holdings contains an invalid Equity weight")

    return ParsedIVVHoldings(
        holdings_as_of_date=holdings_date,
        rows=table.select(REQUIRED_COLUMNS),
    )
