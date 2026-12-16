"""Company universe shared by retrieval and the eval sampler: GICS sector and
IVV weight decile of each universe company (Bronze universe snapshot + IVV
holdings), display names, and the SIC fallback sector."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

SNAPSHOTS_DIR = "universe_snapshots"
# Legal-form words dropped from the end of display names.
_LEGAL_TAIL = re.compile(
    r"(?:[\s,]+(?:inc|incorporated|corp|corporation|co|company|ltd|limited|plc|"
    r"holdings?|n\.?v|s\.?a|ag|se|public company|/[a-z]{2,3}/?)\.?)+$",
    re.IGNORECASE,
)
_LOWER_WORDS = frozenset({"and", "of", "the", "for", "&"})
# SEC conformed names drop the dot of a `.com` name: `AMAZON COM INC`.
_DOT_COM = re.compile(r"\s+COM$")


@dataclass(frozen=True, slots=True)
class CompanyProfile:
    cik: str
    name: str
    tickers: tuple[str, ...]
    sector: str | None  # GICS sector from IVV holdings `Sector`
    weight_pct: float
    size_decile: int  # 1 = largest weights ... 10 = smallest, within the universe


def display_name(name: str) -> str:
    """A name as people write it: legal tail dropped (`PFIZER INC` ->
    `Pfizer`, `ASML HOLDING NV` -> `ASML`, `& CO` dropped); all-caps names title-cased,
    keeping words of up to 3 letters as acronyms (`KLA`); a trailing `COM`
    gets its dot back (`AMAZON COM INC` -> `Amazon.com`)."""

    short = _LEGAL_TAIL.sub("", name).strip(" ,&") or name  # `ELI LILLY & CO`
    short = _DOT_COM.sub(".COM", short)
    if not short.isupper() or (" " not in short and len(short) <= 4):
        return short  # mixed case as filed, or a lone acronym (`ASML`)
    words = []
    for index, word in enumerate(short.split()):
        lower = word.lower()
        if lower in _LOWER_WORDS and index:
            words.append(lower)
        elif len(word) <= 3 and word.isalpha():
            words.append(word)
        else:
            words.append(word.capitalize())
    return " ".join(words)


def ticker_key(ticker: str) -> str:
    """Share-class punctuation dropped: `BRK B`, `BRK.B`, `BRK-B` -> `BRKB`."""

    return re.sub(r"[^A-Z0-9]", "", ticker.upper())


def latest_snapshot(bronze_dir: Path) -> Path:
    """Newest `snapshot_date_<ts>` folder holding a `universe.jsonl`."""

    folders = sorted((bronze_dir / SNAPSHOTS_DIR).glob("snapshot_date_*"))
    for folder in reversed(folders):
        if (folder / "universe.jsonl").is_file():
            return folder
    raise FileNotFoundError(f"no universe snapshot under {bronze_dir / SNAPSHOTS_DIR}")


def holdings_sectors(path: Path) -> dict[str, str]:
    """`ticker_key` -> `Sector` of the IVV holdings CSV (preamble skipped)."""

    if not path.is_file():
        return {}
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    start = next(
        (i for i, line in enumerate(lines) if "Ticker" in next(csv.reader([line]), [])),
        None,
    )
    if start is None:
        return {}
    sectors: dict[str, str] = {}
    for row in csv.DictReader(lines[start:]):
        ticker, sector = (row.get("Ticker") or "").strip(), (row.get("Sector") or "")
        if ticker and sector.strip() and ticker_key(ticker) not in sectors:
            sectors[ticker_key(ticker)] = sector.strip()
    return sectors


def load_universe(bronze_dir: Path) -> dict[str, CompanyProfile]:
    """Companies of the latest universe snapshot by CIK, with GICS sector
    (None when no holdings ticker matches) and IVV weight decile."""

    folder = latest_snapshot(bronze_dir)
    sectors = holdings_sectors(folder / "ivv_holdings.csv")
    with (folder / "universe.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    rows.sort(key=lambda row: (-float(row["weight_pct"]), row["cik"]))
    profiles: dict[str, CompanyProfile] = {}
    for index, row in enumerate(rows):
        tickers = tuple(
            dict.fromkeys([row["primary_ticker"], *row.get("ticker_aliases", ())])
        )
        sector = next(
            (sectors[ticker_key(t)] for t in tickers if ticker_key(t) in sectors), None
        )
        profiles[row["cik"]] = CompanyProfile(
            cik=row["cik"],
            name=row["company_name"],
            tickers=tickers,
            sector=sector,
            weight_pct=float(row["weight_pct"]),
            size_decile=1 + index * 10 // len(rows),
        )
    return profiles


# (first SIC code, last SIC code, sector named as IVV holdings name it); the
# first matching range wins, so narrow ranges come before their division.
_SIC_SECTORS: tuple[tuple[int, int, str], ...] = (
    (1300, 1399, "Energy"),
    (1000, 1499, "Materials"),
    (2830, 2836, "Health Care"),
    (2900, 2999, "Energy"),
    (3570, 3579, "Information Technology"),
    (3600, 3699, "Information Technology"),
    (3710, 3716, "Consumer Discretionary"),
    (3840, 3851, "Health Care"),
    (3800, 3899, "Information Technology"),
    (2000, 2199, "Consumer Staples"),
    (2200, 2399, "Consumer Discretionary"),
    (2700, 2799, "Communication"),
    (2400, 3499, "Materials"),
    (3500, 3799, "Industrials"),
    (3900, 3999, "Consumer Discretionary"),
    (100, 999, "Consumer Staples"),
    (1500, 1799, "Industrials"),
    (4800, 4899, "Communication"),
    (4900, 4999, "Utilities"),
    (4000, 5199, "Industrials"),
    (5400, 5499, "Consumer Staples"),
    (5200, 5999, "Consumer Discretionary"),
    (6500, 6553, "Real Estate"),
    (6798, 6798, "Real Estate"),
    (6000, 6799, "Financials"),
    (7370, 7379, "Information Technology"),
    (7800, 7899, "Communication"),
    (8000, 8099, "Health Care"),
    (7000, 7999, "Consumer Discretionary"),
    (8100, 8999, "Industrials"),
)


def sic_sector(sic: str | None) -> str | None:
    """A GICS-like sector for an SIC code (fallback when IVV has none)."""

    if not sic or not sic.isdigit():
        return None
    code = int(sic)
    return next((name for low, high, name in _SIC_SECTORS if low <= code <= high), None)


def company_sector(profile: CompanyProfile | None, sic: str | None) -> str | None:
    """The IVV holdings sector, else the SIC fallback."""

    return (profile.sector if profile else None) or sic_sector(sic)
