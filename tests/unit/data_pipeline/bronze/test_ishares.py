from __future__ import annotations

from datetime import date
from pathlib import Path

import httpx
import polars as pl
import pytest

from src.data_pipeline.connectors.sec_filings.ishares import (
    IVV_HOLDINGS_URL,
    IVV_LATEST_HOLDINGS_URL,
    MAX_UNWEIGHTED_EQUITY_ROWS,
    MAX_UNWEIGHTED_EQUITY_SHARE,
    download_ivv_holdings,
    parse_ivv_holdings,
)
from src.data_pipeline.connectors.sec_filings.sec_edgar import parse_company_tickers
from src.data_pipeline.transforms.sec_universe import build_sec_universe


def _csv(metadata_lines: int = 2) -> bytes:
    metadata = [f'"Metadata {index}","value"' for index in range(metadata_lines)]
    return (
        "\n".join(
            [
                '"Fund Holdings as of","Sep 22, 2026"',
                *metadata,
                '"Ticker","Name","Asset Class","Weight (%)","Market Value"',
                '"AAA","Alpha","Equity","1.25","100"',
                '"BND","Bond","Fixed Income","9.0","200"',
                '"BBB","Beta","Equity","0.75%","50"',
            ]
        )
        + "\n"
    ).encode()


@pytest.mark.unit
@pytest.mark.parametrize("metadata_lines", [0, 1, 5])
def test_parses_dynamic_header_date_equities_and_weights(metadata_lines: int) -> None:
    parsed = parse_ivv_holdings(_csv(metadata_lines))

    assert parsed.holdings_as_of_date.isoformat() == "2026-09-22"
    assert parsed.rows["Ticker"].to_list() == ["AAA", "BBB"]
    assert parsed.rows["Weight (%)"].to_list() == [1.25, 0.75]


@pytest.mark.unit
def test_rejects_missing_header_required_columns_and_empty_equities() -> None:
    with pytest.raises(ValueError, match="header"):
        parse_ivv_holdings(b'"Fund Holdings as of","Sep 22, 2026"\nA,B\n')

    with pytest.raises(ValueError, match="required columns"):
        parse_ivv_holdings(
            b'"Fund Holdings as of","Sep 22, 2026"\nTicker,Name\nAAA,Alpha\n'
        )

    with pytest.raises(ValueError, match="no Equity"):
        parse_ivv_holdings(
            b'"Fund Holdings as of","Sep 22, 2026"\n'
            b"Ticker,Name,Asset Class,Weight (%)\nBND,Bond,Fixed Income,1\n"
        )


@pytest.mark.unit
def test_download_falls_back_when_legacy_url_returns_html() -> None:
    csv_bytes = _csv()

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == IVV_HOLDINGS_URL:
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                content=b"<!DOCTYPE html><html></html>",
                request=request,
            )
        assert str(request.url) == IVV_LATEST_HOLDINGS_URL
        return httpx.Response(
            200,
            headers={"content-type": "text/csv"},
            content=csv_bytes,
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert download_ivv_holdings(client) == csv_bytes


NEW_HEADER = (
    "Ticker,Name,Type,Sector,Asset Class,Market Value,Notional Value,Quantity,"
    "Price,Location,Exchange,Currency,FX Rate,Market Currency,Accrual Date,"
    "Market Weight,Notional Weight"
)


def _new_csv(*rows: str) -> bytes:
    return (
        "\n".join(
            [
                '"Fund Holdings as of","Nov 27, 2026"',
                '"Inception Date","May 15, 2000"',
                '"Shares Outstanding","1,000,000"',
                NEW_HEADER,
                *rows,
            ]
        )
        + "\n"
    ).encode()


def _equity(ticker: str, name: str, accrual: str, weight: str) -> str:
    return (
        f'"{ticker}","{name}","EQUITY","Information Technology","Equity",'
        '"70,439,442,096.66","70,439,442,096.66","254,123,456.00","277.18",'
        f'"United States","NASDAQ","USD","1.00","USD","{accrual}","{weight}","{weight}"'
    )


NEW_ROWS = (
    _equity("AAPL", "APPLE", "-", "8.31"),
    _equity("MSFT", "MICROSOFT", "-", "7.02"),
    # Cash row with "-" in Market Weight and other columns.
    (
        '"USD","USD CASH","CASH","Cash and/or Derivatives","Cash","1,234.56","-",'
        '"-","100.00","United States","-","USD","1.00","USD","-","-","-"'
    ),
    # Accrual Date filled only in a late row, after "-" earlier.
    _equity("NVDA", "NVIDIA", "Nov 27, 2026", "6.50"),
)


@pytest.mark.unit
def test_parses_new_format_with_market_weight() -> None:
    parsed = parse_ivv_holdings(_new_csv(*NEW_ROWS))

    assert parsed.holdings_as_of_date.isoformat() == "2026-11-27"
    assert parsed.rows.columns == ["Ticker", "Name", "Asset Class", "Weight (%)"]
    assert parsed.rows.dtypes == [pl.String, pl.String, pl.String, pl.Float64]
    assert parsed.rows["Ticker"].to_list() == ["AAPL", "MSFT", "NVDA"]
    assert parsed.rows["Weight (%)"].to_list() == [8.31, 7.02, 6.50]


@pytest.mark.unit
def test_old_format_keeps_dtypes() -> None:
    parsed = parse_ivv_holdings(_csv())

    assert parsed.rows.columns == ["Ticker", "Name", "Asset Class", "Weight (%)"]
    assert parsed.rows.dtypes == [pl.String, pl.String, pl.String, pl.Float64]


@pytest.mark.unit
def test_weight_percent_wins_over_market_weight() -> None:
    parsed = parse_ivv_holdings(
        b'"Fund Holdings as of","Sep 22, 2026"\n'
        b'"Ticker","Name","Asset Class","Weight (%)","Market Weight"\n'
        b'"AAA","Alpha","Equity","1.25","9.99"\n'
    )

    assert parsed.rows["Weight (%)"].to_list() == [1.25]


@pytest.mark.unit
def test_rejects_missing_weight_column() -> None:
    with pytest.raises(ValueError, match="weight column.*Notional Weight"):
        parse_ivv_holdings(
            b'"Fund Holdings as of","Sep 22, 2026"\n'
            b'"Ticker","Name","Asset Class","Notional Weight"\n'
            b'"AAA","Alpha","Equity","1.25"\n'
        )


@pytest.mark.unit
def test_drops_equity_rows_without_weight() -> None:
    # Live 2026-11-27: HOLX (unlisted) and SKYD WS (warrant) have weight "-".
    parsed = parse_ivv_holdings(
        _new_csv(*NEW_ROWS, _equity("HOLX", "HOLOGIC INC", "-", "-"))
    )

    assert parsed.rows["Ticker"].to_list() == ["AAPL", "MSFT", "NVDA"]

    with pytest.raises(ValueError, match="no Equity"):
        parse_ivv_holdings(_new_csv(_equity("HOLX", "HOLOGIC INC", "-", "-")))


def _unweighted_csv(weighted: int, unweighted: int) -> bytes:
    rows = [_equity(f"W{index}", "WEIGHTED", "-", "0.10") for index in range(weighted)]
    rows += [
        _equity(f"U{index}", "UNWEIGHTED", "-", "-") for index in range(unweighted)
    ]
    return _new_csv(*rows)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("weighted", "unweighted", "accepted"),
    [
        # Below 500 Equity rows the floor of 10 rows applies.
        (10, 10, True),
        (10, 11, False),
        (490, 10, True),
        (489, 11, False),
        # From 500 rows on, 2% of the Equity rows (dropped ones included).
        (980, 20, True),
        (979, 21, False),
    ],
)
def test_caps_equity_rows_without_weight(
    weighted: int, unweighted: int, accepted: bool
) -> None:
    raw = _unweighted_csv(weighted, unweighted)
    assert MAX_UNWEIGHTED_EQUITY_ROWS == 10
    assert MAX_UNWEIGHTED_EQUITY_SHARE == 0.02
    if accepted:
        assert parse_ivv_holdings(raw).rows.height == weighted
    else:
        with pytest.raises(ValueError, match=f"{unweighted} of .* without weight"):
            parse_ivv_holdings(raw)


@pytest.mark.unit
def test_rejects_non_numeric_weight_on_equity_row() -> None:
    with pytest.raises(ValueError, match="invalid Equity weight"):
        parse_ivv_holdings(_new_csv(*NEW_ROWS, _equity("BAD", "BAD CO", "-", "n/a")))


@pytest.mark.unit
def test_dash_after_inference_window_in_other_column() -> None:
    # polars infers from the first 100 rows; a later "-" used to fail the read.
    rows = [
        f'"T{index}","Name {index}","Equity","0.5","{index}.25"' for index in range(150)
    ]
    rows.append('"USD","Cash","Cash","-","-"')
    parsed = parse_ivv_holdings(
        (
            '"Fund Holdings as of","Sep 22, 2026"\n'
            '"Ticker","Name","Asset Class","Weight (%)","Market Weight"\n'
            + "\n".join(rows)
            + "\n"
        ).encode()
    )

    assert parsed.rows.height == 150


# Cut from the live IVV download of 2026-11-27 (rows byte-for-byte): 121
# weighted equities, a "-" futures weight past polars' 100-row inference
# window, Cash/Money Market/Collateral rows, HOLX and SKYD WS with weight "-".
LIVE_FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "fixtures"
    / "ishares"
    / "ivv_holdings_2026-11.csv"
)


@pytest.mark.unit
def test_parses_live_2026_11_fixture() -> None:
    parsed = parse_ivv_holdings(LIVE_FIXTURE.read_bytes())

    rows = parsed.rows
    assert parsed.holdings_as_of_date == date(2026, 11, 27)
    assert rows.height == 121
    assert rows.columns == ["Ticker", "Name", "Asset Class", "Weight (%)"]
    assert rows.dtypes == [pl.String, pl.String, pl.String, pl.Float64]
    assert rows["Weight (%)"].null_count() == 0
    assert set(rows["Asset Class"]) == {"Equity"}
    tickers = rows["Ticker"].to_list()
    assert "HOLX" not in tickers
    assert "SKYD WS" not in tickers
    assert not {"ESZ6", "USD", "XTSLA", "SGAFT"} & set(tickers)
    assert tickers[-2:] == ["SKYD", "NWS"]
    assert rows.row(0) == ("AAPL", "APPLE", "Equity", 8.31)
    assert rows["Weight (%)"].arg_max() == 0


@pytest.mark.unit
def test_live_2026_11_fixture_builds_universe() -> None:
    parsed = parse_ivv_holdings(LIVE_FIXTURE.read_bytes())
    mapping = parse_company_tickers(
        b"{"
        b'"0":{"cik_str":320193,"ticker":"AAPL","title":"Apple Inc."},'
        b'"1":{"cik_str":789019,"ticker":"MSFT","title":"MICROSOFT CORP"},'
        b'"2":{"cik_str":1045810,"ticker":"NVDA","title":"NVIDIA CORP"},'
        b'"3":{"cik_str":1652044,"ticker":"GOOGL","title":"Alphabet Inc."},'
        b'"4":{"cik_str":1652044,"ticker":"GOOG","title":"Alphabet Inc."},'
        b'"5":{"cik_str":859737,"ticker":"HOLX","title":"HOLOGIC INC"}'
        b"}"
    )

    result = build_sec_universe(
        parsed.rows,
        mapping,
        snapshot_id="fixture",
        holdings_as_of_date=parsed.holdings_as_of_date,
        company_limit=4,
    )

    first = result.members[0]
    assert (first.rank, first.cik, first.primary_ticker) == (1, "0000320193", "AAPL")
    assert first.company_name == "Apple Inc."
    assert first.weight_pct == 8.31
    assert first.holdings_as_of_date == date(2026, 11, 27)
    # HOLX is mapped but dropped by the parser; Alphabet sums GOOGL + GOOG.
    assert [m.primary_ticker for m in result.members] == [
        "AAPL",
        "MSFT",
        "NVDA",
        "GOOGL",
    ]
    assert result.members[3].ticker_aliases == ("GOOG", "GOOGL")
    assert result.members[3].weight_pct == pytest.approx(2.56 + 2.06)
    assert "HOLX" not in result.unmapped_tickers
    assert "AMZN" in result.unmapped_tickers
