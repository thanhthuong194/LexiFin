"""Companies outside the universe, for unanswerable eval questions."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

from src.evals.sampling_data import rank
from src.rag_engine.retrieval.companies import normalize_name
from src.rag_engine.universe import (
    CompanyProfile,
    display_name,
    latest_snapshot,
    ticker_key,
)

# Distinct non-universe companies at the top of SEC's list (roughly by size)
# that outside picks draw from: recognisable names only.
SEC_TOP = 200


@dataclass(frozen=True, slots=True)
class OutsideCompany:
    name: str
    tickers: tuple[str, ...]
    aliases: tuple[str, ...]
    country: str  # `US-listed` for SEC-listed picks (ADRs included)


# Well-known companies of smaller markets that file nothing with the SEC
# (no ADR registrants), with home-exchange tickers.
OUTSIDE_CURATED: tuple[OutsideCompany, ...] = (
    OutsideCompany("Vinamilk", ("VNM",), ("Vietnam Dairy Products",), "Vietnam"),
    OutsideCompany("FPT", ("FPT",), ("FPT Corporation",), "Vietnam"),
    OutsideCompany("Vingroup", ("VIC",), ("Tập đoàn Vingroup",), "Vietnam"),
    OutsideCompany("Masan Group", ("MSN",), ("Masan",), "Vietnam"),
    OutsideCompany("Hoa Phat Group", ("HPG",), ("Hòa Phát",), "Vietnam"),
    OutsideCompany("Vietcombank", ("VCB",), ("Ngân hàng Ngoại thương",), "Vietnam"),
    OutsideCompany("PTT", ("PTT",), ("PTT Public Company",), "Thailand"),
    OutsideCompany("CP All", ("CPALL",), ("7-Eleven Thailand",), "Thailand"),
    OutsideCompany("Siam Cement Group", ("SCC",), ("SCG",), "Thailand"),
    OutsideCompany("Airports of Thailand", ("AOT",), (), "Thailand"),
    OutsideCompany("Orlen", ("PKN",), ("PKN Orlen",), "Poland"),
    OutsideCompany("PKO Bank Polski", ("PKO",), ("PKO BP",), "Poland"),
    OutsideCompany("CD Projekt", ("CDR",), (), "Poland"),
    OutsideCompany("LPP", ("LPP",), (), "Poland"),
    OutsideCompany("Bank Central Asia", ("BBCA",), ("BCA",), "Indonesia"),
    OutsideCompany("Astra International", ("ASII",), ("Astra",), "Indonesia"),
    OutsideCompany("GoTo", ("GOTO",), ("Gojek", "Tokopedia"), "Indonesia"),
    OutsideCompany("SM Investments", ("SM",), (), "Philippines"),
    OutsideCompany("Ayala", ("AC",), ("Ayala Corporation",), "Philippines"),
    OutsideCompany("Jollibee Foods", ("JFC",), ("Jollibee",), "Philippines"),
    OutsideCompany("Maybank", ("1155",), ("Malayan Banking",), "Malaysia"),
    OutsideCompany("Public Bank", ("1295",), (), "Malaysia"),
    OutsideCompany("CEZ", ("CEZ",), ("ČEZ", "CEZ Group"), "Czechia"),
    OutsideCompany("Komercni banka", ("KOMB",), ("Komerční banka",), "Czechia"),
    OutsideCompany("Falabella", ("FALABELLA",), (), "Chile"),
    OutsideCompany("Cencosud", ("CENCOSUD",), (), "Chile"),
    OutsideCompany("OTP Bank", ("OTP",), (), "Hungary"),
    OutsideCompany("MOL Group", ("MOL",), (), "Hungary"),
    OutsideCompany("Banca Transilvania", ("TLV",), (), "Romania"),
)


def _sec_outside(excluded: Collection[str], path: Path) -> list[OutsideCompany]:
    """The first SEC_TOP companies of `company_tickers.json` whose CIK is not
    `excluded`, with display names; every ticker of a CIK in list order."""

    if not path.is_file():
        return []
    entries = json.loads(path.read_text(encoding="utf-8"))
    names: dict[str, str] = {}
    tickers: dict[str, list[str]] = {}
    for entry in entries.values():  # file order: largest first
        cik = f"{int(entry['cik_str']):010d}"
        if cik in excluded:
            continue
        if cik not in names:
            if len(names) == SEC_TOP:
                continue
            names[cik] = display_name(entry["title"])
            tickers[cik] = []
        tickers[cik].append(entry["ticker"])
    return [
        OutsideCompany(names[cik], tuple(tickers[cik]), (), "US-listed")
        for cik in names
    ]


def outside_companies(
    universe: Mapping[str, CompanyProfile],
    bronze_dir: Path,
    count: int,
    seed: int,
    corpus_ciks: Collection[str] = (),
) -> list[OutsideCompany]:
    """`count` companies the corpus lacks: half curated foreign ones, half
    large US-listed ones outside the universe and `corpus_ciks`; never a
    universe company (by CIK, ticker or name)."""

    taken = {normalize_name(p.name) for p in universe.values()}
    symbols = {ticker_key(t) for p in universe.values() for t in p.tickers}

    def outside(company: OutsideCompany) -> bool:
        return normalize_name(company.name) not in taken and not symbols.intersection(
            ticker_key(t) for t in company.tickers
        )

    folder = latest_snapshot(bronze_dir)
    pools = (
        list(OUTSIDE_CURATED),
        _sec_outside({*universe, *corpus_ciks}, folder / "company_tickers.json"),
    )
    picked: list[OutsideCompany] = []
    for number, pool in enumerate(pools):
        wanted = (count + 1) // 2 if number == 0 else count - len(picked)
        ordered = sorted(
            (c for c in pool if outside(c)), key=lambda c: rank(seed, c.name)
        )
        picked.extend(ordered[:wanted])
    return picked
