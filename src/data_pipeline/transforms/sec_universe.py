from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

import polars as pl

from src.data_pipeline.contracts.ingestion import UniverseMember
from src.utils.logger import get_logger

logger = get_logger(__name__)

_TICKER_SEPARATOR = re.compile(r"[./_\s]+")

# An unmapped holding at least this heavy (IVV `Weight (%)`) that would rank
# inside the top-N rejects the universe: a company silently left out.
UNMAPPED_WEIGHT_LIMIT_PCT = 0.05


@dataclass(frozen=True)
class UniverseBuildResult:
    """Ranked SEC universe plus holdings tickers that did not map."""

    members: tuple[UniverseMember, ...]
    unmapped_tickers: tuple[str, ...]


def normalize_ticker(value: str) -> str:
    """Normalize common ticker separators for an exact SEC join."""

    return _TICKER_SEPARATOR.sub("-", value.strip().upper())


def build_sec_universe(
    holdings: pl.DataFrame,
    ticker_mapping: pl.DataFrame,
    *,
    snapshot_id: str,
    holdings_as_of_date: date,
    company_limit: int,
) -> UniverseBuildResult:
    """Build a deterministic company universe aggregated by CIK.

    Same inputs must give byte-identical members: they are written to the
    snapshot's `universe.jsonl` and drive incremental membership.
    """

    if not 1 <= company_limit <= 500:
        raise ValueError("company_limit must be between 1 and 500")

    normalized_holdings = holdings.with_columns(
        pl.col("Ticker")
        .map_elements(normalize_ticker, return_dtype=pl.String)
        .alias("ticker_normalized")
    )
    normalized_mapping = ticker_mapping.with_columns(
        pl.col("ticker")
        .map_elements(normalize_ticker, return_dtype=pl.String)
        .alias("ticker_normalized")
    )
    _warn_duplicate_tickers(normalized_mapping)
    normalized_mapping = normalized_mapping.unique(
        subset=["ticker_normalized"], keep="first"
    )

    joined = normalized_holdings.join(
        normalized_mapping,
        on="ticker_normalized",
        how="left",
    )
    unmapped_weights = _ticker_weights(joined.filter(pl.col("cik").is_null()))
    mapped = joined.filter(pl.col("cik").is_not_null())

    rows = mapped.select(
        "cik",
        "company_name",
        pl.col("ticker_normalized").alias("ticker"),
        pl.col("Weight (%)").alias("weight_pct"),
    ).to_dicts()

    # Per CIK: first row's name; ticker weights summed in row order. The
    # company weight sums tickers in first-seen order (float order matters).
    company_names: dict[str, str] = {}
    ticker_weights: dict[str, dict[str, float]] = {}
    for row in rows:
        cik = str(row["cik"])
        ticker = str(row["ticker"])
        company_names.setdefault(cik, str(row["company_name"]))
        weights = ticker_weights.setdefault(cik, {})
        weights[ticker] = weights.get(ticker, 0.0) + float(row["weight_pct"])

    ranked: list[tuple[str, str, str, tuple[str, ...], float]] = []
    for cik, weights in ticker_weights.items():
        aliases = tuple(sorted(weights))
        primary = min(aliases, key=lambda ticker: (-weights[ticker], ticker))
        ranked.append(
            (cik, company_names[cik], primary, aliases, sum(weights.values()))
        )

    ranked.sort(key=lambda item: (-item[4], item[0]))
    if len(ranked) < company_limit:
        raise ValueError(
            f"Only {len(ranked)} unique mapped CIKs are available; "
            f"company_limit={company_limit}"
        )

    cut = ranked[:company_limit]
    _check_unmapped_in_cut(
        unmapped_weights,
        cut_weight=cut[-1][4],
        members_weight=sum(item[4] for item in cut),
        company_limit=company_limit,
    )

    members = tuple(
        UniverseMember(
            snapshot_id=snapshot_id,
            holdings_as_of_date=holdings_as_of_date,
            rank=rank,
            cik=cik,
            company_name=company_name,
            primary_ticker=primary_ticker,
            ticker_aliases=aliases,
            weight_pct=weight,
        )
        for rank, (cik, company_name, primary_ticker, aliases, weight) in enumerate(
            cut, start=1
        )
    )
    return UniverseBuildResult(
        members=members, unmapped_tickers=tuple(sorted(unmapped_weights))
    )


def _warn_duplicate_tickers(mapping: pl.DataFrame) -> None:
    """Log SEC tickers that normalize to one key; the first row wins."""

    duplicates = (
        mapping.filter(pl.col("ticker_normalized").is_duplicated())
        .group_by("ticker_normalized", maintain_order=True)
        .agg(pl.col("cik"))
    )
    for ticker, ciks in duplicates.iter_rows():
        logger.warning(
            "sec_ticker_mapping_duplicate",
            ticker=ticker,
            ciks=[str(cik) for cik in ciks],
            conflicting=len(set(ciks)) > 1,
            kept_cik=str(ciks[0]),
        )


def _ticker_weights(rows: pl.DataFrame) -> dict[str, float]:
    """Total weight per normalized ticker (null weights count as 0)."""

    weights: dict[str, float] = {}
    for ticker, weight in rows.select(
        "ticker_normalized", pl.col("Weight (%)").cast(pl.Float64)
    ).iter_rows():
        if ticker is not None:
            weights[ticker] = weights.get(ticker, 0.0) + (weight or 0.0)
    return weights


def _check_unmapped_in_cut(
    unmapped_weights: dict[str, float],
    *,
    cut_weight: float,
    members_weight: float,
    company_limit: int,
) -> None:
    """Log unmapped weight ranking inside the top-N; reject heavy ones."""

    # Ties with the last member count as inside: the order would be arbitrary.
    in_cut = {t: w for t, w in unmapped_weights.items() if w >= cut_weight}
    in_cut_weight = sum(in_cut.values(), 0.0)
    total = members_weight + in_cut_weight
    share = 100.0 * in_cut_weight / total if total > 0 else 0.0
    logger.info(
        "universe_unmapped_weight",
        company_limit=company_limit,
        unmapped_tickers=len(unmapped_weights),
        unmapped_weight_pct=sum(unmapped_weights.values(), 0.0),
        unmapped_in_cut_tickers=sorted(in_cut),
        unmapped_in_cut_weight_pct=in_cut_weight,
        unmapped_in_cut_share_pct=share,
    )
    heavy = sorted(t for t, w in in_cut.items() if w >= UNMAPPED_WEIGHT_LIMIT_PCT)
    if heavy:
        raise ValueError(
            f"Unmapped IVV tickers would rank inside the top {company_limit} "
            f"with weight >= {UNMAPPED_WEIGHT_LIMIT_PCT}%: "
            + ", ".join(f"{t} ({in_cut[t]}%)" for t in heavy)
        )
