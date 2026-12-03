from __future__ import annotations

from datetime import date
from typing import Any

import polars as pl
import pytest

from src.data_pipeline.connectors.sec_filings.sec_edgar import parse_company_tickers
from src.data_pipeline.transforms import sec_universe
from src.data_pipeline.transforms.sec_universe import (
    UniverseBuildResult,
    build_sec_universe,
    normalize_ticker,
)


@pytest.mark.unit
def test_normalizes_maps_groups_and_ranks_unique_companies() -> None:
    holdings = pl.DataFrame(
        {
            "Ticker": ["goog", "GOOGL", "BRK.B", "AAA", "MISSING"],
            "Name": ["Alphabet C", "Alphabet A", "Berkshire", "Alpha", "Missing"],
            "Asset Class": ["Equity"] * 5,
            "Weight (%)": [1.0, 1.5, 2.5, 2.5, 0.04],
        }
    )
    mapping = parse_company_tickers(
        b"{"
        b'"0":{"cik_str":1,"ticker":"GOOG","title":"Alphabet Inc."},'
        b'"1":{"cik_str":1,"ticker":"GOOGL","title":"Alphabet Inc."},'
        b'"2":{"cik_str":2,"ticker":"BRK-B","title":"Berkshire Hathaway"},'
        b'"3":{"cik_str":3,"ticker":"AAA","title":"Alpha Corp"}'
        b"}"
    )

    result = build_sec_universe(
        holdings,
        mapping,
        snapshot_id="snapshot",
        holdings_as_of_date=date(2026, 9, 22),
        company_limit=3,
    )

    assert normalize_ticker(" brk.b ") == "BRK-B"
    assert normalize_ticker("BRK B") == "BRK-B"
    assert [member.cik for member in result.members] == [
        "0000000001",
        "0000000002",
        "0000000003",
    ]
    alphabet = result.members[0]
    assert alphabet.weight_pct == 2.5
    assert alphabet.primary_ticker == "GOOGL"
    assert alphabet.ticker_aliases == ("GOOG", "GOOGL")
    assert [member.rank for member in result.members] == [1, 2, 3]
    assert result.unmapped_tickers == ("MISSING",)


@pytest.mark.unit
def test_primary_ticker_tie_breaks_alphabetically_and_limit_is_unique_ciks() -> None:
    holdings = pl.DataFrame(
        {
            "Ticker": ["ZZZ", "AAA"],
            "Name": ["One", "One"],
            "Asset Class": ["Equity", "Equity"],
            "Weight (%)": [1.0, 1.0],
        }
    )
    mapping = pl.DataFrame(
        {
            "ticker": ["ZZZ", "AAA"],
            "company_name": ["One", "One"],
            "cik": ["0000000001", "0000000001"],
        }
    )

    result = build_sec_universe(
        holdings,
        mapping,
        snapshot_id="snapshot",
        holdings_as_of_date=date(2026, 1, 1),
        company_limit=1,
    )
    assert result.members[0].primary_ticker == "AAA"

    with pytest.raises(ValueError, match="Only 1 unique"):
        build_sec_universe(
            holdings,
            mapping,
            snapshot_id="snapshot",
            holdings_as_of_date=date(2026, 1, 1),
            company_limit=2,
        )


def _reference_weights(rows: list[tuple[str, str, float]]) -> dict[str, float]:
    # Pre-refactor aggregation loop, kept verbatim in shape to pin float order.
    companies: dict[str, dict[str, object]] = {}
    for cik, ticker, weight in rows:
        company = companies.setdefault(cik, {"weights": {}})
        weights = company["weights"]
        assert isinstance(weights, dict)
        weights[ticker] = float(weights.get(ticker, 0.0)) + weight
    totals: dict[str, float] = {}
    for cik, company in companies.items():
        weights = company["weights"]
        assert isinstance(weights, dict)
        totals[cik] = sum(float(weight) for weight in weights.values())
    return totals


@pytest.mark.unit
def test_weight_sums_keep_row_and_first_seen_ticker_order() -> None:
    tickers = ["GOOGX", "GOOG", "googl", "BRK.B", "XYZ", "XYZ", "XYZ", "ZZZ", "AAA"]
    weights = [0.3, 0.2, 0.1, 0.6, 0.1, 0.2, 0.3, 0.3, 0.3]
    holdings = pl.DataFrame(
        {
            "Ticker": [*tickers, "NOPE"],
            "Name": ["x"] * 10,
            "Asset Class": ["Equity"] * 10,
            "Weight (%)": [*weights, 0.04],
        }
    )
    ciks = {
        "GOOGL": "0000000001",
        "GOOG": "0000000001",
        "GOOGX": "0000000001",
        "BRK-B": "0000000002",
        "XYZ": "0000000003",
        "ZZZ": "0000000004",
        "AAA": "0000000004",
    }
    mapping = pl.DataFrame(
        {
            "ticker": list(ciks),
            "company_name": ["A", "C", "X", "Berkshire", "Xyz", "Two Z", "Two A"],
            "cik": list(ciks.values()),
        }
    )

    result = build_sec_universe(
        holdings,
        mapping,
        snapshot_id="snapshot",
        holdings_as_of_date=date(2026, 1, 1),
        company_limit=4,
    )

    expected = _reference_weights(
        [
            (ciks[normalize_ticker(t)], normalize_ticker(t), w)
            for t, w in zip(tickers, weights, strict=True)
        ]
    )
    # Order-sensitive sums: row order per ticker, first-seen order per company.
    assert expected["0000000003"] == 0.1 + 0.2 + 0.3 != 0.6
    assert expected["0000000001"] == 0.6 != 0.2 + 0.1 + 0.3
    by_cik = {member.cik: member for member in result.members}
    assert {cik: m.weight_pct for cik, m in by_cik.items()} == expected
    assert [(m.rank, m.cik) for m in result.members] == [
        (1, "0000000003"),
        (2, "0000000001"),
        (3, "0000000002"),
        (4, "0000000004"),
    ]
    assert [m.primary_ticker for m in result.members] == [
        "XYZ",
        "GOOGX",
        "BRK-B",
        "AAA",
    ]
    assert by_cik["0000000001"].ticker_aliases == ("GOOG", "GOOGL", "GOOGX")
    assert by_cik["0000000004"].ticker_aliases == ("AAA", "ZZZ")
    assert by_cik["0000000004"].company_name == "Two Z"
    assert result.unmapped_tickers == ("NOPE",)


class _Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, str, dict[str, Any]]] = []

    def warning(self, event: str, **kwargs: Any) -> None:
        self.events.append(("warning", event, kwargs))

    def info(self, event: str, **kwargs: Any) -> None:
        self.events.append(("info", event, kwargs))


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    recorder = _Recorder()
    monkeypatch.setattr(sec_universe, "logger", recorder)
    return recorder


def _universe(
    weights: dict[str, float], company_limit: int, ciks: dict[str, str] | None = None
) -> UniverseBuildResult:
    holdings = pl.DataFrame(
        {
            "Ticker": list(weights),
            "Name": list(weights),
            "Asset Class": ["Equity"] * len(weights),
            "Weight (%)": list(weights.values()),
        }
    )
    ciks = ciks or {"AAA": "1", "BBB": "2", "CCC": "3"}
    mapping = pl.DataFrame(
        {
            "ticker": list(ciks),
            "company_name": list(ciks),
            "cik": [cik.zfill(10) for cik in ciks.values()],
        }
    )
    return build_sec_universe(
        holdings,
        mapping,
        snapshot_id="snapshot",
        holdings_as_of_date=date(2026, 1, 1),
        company_limit=company_limit,
    )


@pytest.mark.unit
def test_heavy_unmapped_ticker_inside_the_cut_rejects(log: _Recorder) -> None:
    weights = {"AAA": 5.0, "BBB": 3.0, "CCC": 1.0, "ZZZ": 4.0, "YYY": 0.5}
    with pytest.raises(ValueError, match=r"top 2 with weight >= 0\.05%: ZZZ \(4\.0%\)"):
        _universe(weights, 2)
    # Below the cut (CCC ranks 3rd at 1.0) it is only logged.
    assert _universe({**weights, "ZZZ": 0.9}, 2).unmapped_tickers == ("YYY", "ZZZ")


@pytest.mark.unit
def test_tie_with_last_member_counts_as_inside_the_cut(log: _Recorder) -> None:
    with pytest.raises(ValueError, match="ZZZ"):
        _universe({"AAA": 5.0, "BBB": 3.0, "ZZZ": 3.0}, 2)


@pytest.mark.unit
def test_light_unmapped_ticker_inside_the_cut_is_logged(log: _Recorder) -> None:
    limit = sec_universe.UNMAPPED_WEIGHT_LIMIT_PCT
    assert limit == 0.05
    weights = {"AAA": 0.06, "BBB": 0.03, "CCC": 0.02, "ZZZ": 0.04, "YYY": 0.01}

    result = _universe(weights, 2)

    assert [m.primary_ticker for m in result.members] == ["AAA", "BBB"]
    (event,) = [e for e in log.events if e[1] == "universe_unmapped_weight"]
    assert event[0] == "info"
    assert event[2]["unmapped_in_cut_weight_pct"] == 0.04
    assert event[2]["unmapped_in_cut_share_pct"] == pytest.approx(100 * 0.04 / 0.13)
    assert event[2]["unmapped_in_cut_tickers"] == ["ZZZ"]
    assert event[2]["unmapped_weight_pct"] == pytest.approx(0.05)


@pytest.mark.unit
def test_unmapped_weight_sums_rows_of_one_ticker(log: _Recorder) -> None:
    holdings = {"AAA": 5.0, "BBB": 3.0, "CCC": 1.0}
    frame = pl.DataFrame(
        {
            "Ticker": [*holdings, "zzz", "ZZZ"],
            "Name": ["x"] * 5,
            "Asset Class": ["Equity"] * 5,
            "Weight (%)": [*holdings.values(), 0.03, 0.03],
        }
    )
    mapping = pl.DataFrame(
        {"ticker": ["AAA", "BBB"], "company_name": ["A", "B"], "cik": ["1", "2"]}
    )
    # 0.06 total would still rank below BBB: only logged.
    result = build_sec_universe(
        frame,
        mapping,
        snapshot_id="s",
        holdings_as_of_date=date(2026, 1, 1),
        company_limit=2,
    )
    assert result.unmapped_tickers == ("CCC", "ZZZ")
    (event,) = [e for e in log.events if e[1] == "universe_unmapped_weight"]
    assert event[2]["unmapped_weight_pct"] == pytest.approx(1.06)
    assert event[2]["unmapped_in_cut_weight_pct"] == 0.0


@pytest.mark.unit
def test_duplicate_sec_tickers_warn_and_first_row_wins(log: _Recorder) -> None:
    ciks = {"AAA": "1", "BBB": "2"}
    holdings = pl.DataFrame(
        {
            "Ticker": ["AAA", "BBB", "BRK.B"],
            "Name": ["x"] * 3,
            "Asset Class": ["Equity"] * 3,
            "Weight (%)": [5.0, 3.0, 1.0],
        }
    )
    mapping = pl.DataFrame(
        {
            "ticker": [*ciks, "BRK-B", "BRK.B", "AAA"],
            "company_name": ["A", "B", "Berk", "Berk", "Other"],
            "cik": ["1", "2", "9", "9", "7"],
        }
    )

    result = build_sec_universe(
        holdings,
        mapping,
        snapshot_id="s",
        holdings_as_of_date=date(2026, 1, 1),
        company_limit=3,
    )

    assert [(m.cik, m.company_name) for m in result.members] == [
        ("1", "A"),
        ("2", "B"),
        ("9", "Berk"),
    ]
    warnings = [e[1:] for e in log.events if e[0] == "warning"]
    assert warnings == [
        (
            "sec_ticker_mapping_duplicate",
            {"ticker": "AAA", "ciks": ["1", "7"], "conflicting": True, "kept_cik": "1"},
        ),
        (
            "sec_ticker_mapping_duplicate",
            {
                "ticker": "BRK-B",
                "ciks": ["9", "9"],
                "conflicting": False,
                "kept_cik": "9",
            },
        ),
    ]
