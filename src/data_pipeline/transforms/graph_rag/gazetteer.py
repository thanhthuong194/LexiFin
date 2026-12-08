"""Layer-2 gazetteer: known names and tickers found in text (spec step 1).

Names match on whole words after folding (ASCII, lowercase, legal-form words
made canonical: `Corporation` = `Corp`), so `NVIDIA CORP`, `Nvidia Corporation`
and `NVIDIA's` all hit one entry. One Aho-Corasick automaton over the folded
token stream finds every candidate; the longest wins on overlap.

Precision rules (common words must not flood; checked on the 5 pilot
companies' texts):
- a name match needs an uppercase letter in the text (`public storage` is
  prose, `Public Storage` a name);
- a one-word short name (the name without its legal suffix) must not be a
  common word of the corpus (`target`, `block`: `common_words`), and is
  kept only for layer-1 companies and members, not for the ~10k SEC
  registrants (`Eastern Co` -> `Eastern District`, `City Holding` -> `City`);
  the full form with its suffix (`Target Corp`) still matches;
- a one-word company name directly followed by a capitalised word is part of
  a longer name (`Southern Methodist University`) and does not match;
- a one-word name of at most 3 characters matches only for a filer's own
  members and only as written (`Mac`); global ones are tickers (`RTX`, `Q2`);
- company-scoped layer-1 members (`<cik>:<label>:<name>`) match only in their
  own filer's text; standard places (`geo:*`) match by display name only
  (their local names are codes such as `DC`, `EC`);
- tickers match only uppercase, in parentheses (`Apple (AAPL)`) or after an
  exchange prefix (`NYSE: KO`, the prefix itself is not a company mention);
  not in parentheses when an acronym of the words before (`Federal Trade
  Commission (FTC)`, `noncontrolling interests (NCI)`) or inside a name
  (`Holdco (UK) Limited`).
A surface naming several entities gives a hit with `entity_id=None`; a
global ID (registrant, standard place) beats a filer's member of its type.
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import ahocorasick  # type: ignore[import-not-found]

from src.data_pipeline.storage.iceberg import (
    open_gold_catalog_read_only,
    open_silver_catalog_read_only,
    scan_batches,
)

EntryKind = Literal["name", "ticker"]

# Layer-1 member label -> layer-2 node type (docs/data/graph_rag_model.md).
MEMBER_NODE_TYPES = {
    "Customer": "Company",
    "Acquisition": "Company",
    "Investee": "Company",
    "Counterparty": "Company",
    "LegalEntity": "Company",
    "Product": "Product",
    "Segment": "Segment",
    "LegalCase": "LegalCase",
    "Geography": "Geography",
    "Person": "Person",
}

_TOKEN = re.compile(r"[^\W_]+|&")
# Legal-form words folded to one spelling, in names and in text alike.
_CANONICAL = {
    "incorporated": "inc",
    "corporation": "corp",
    "company": "co",
    "companies": "co",
    "limited": "ltd",
}
# Dropped from the end of a name for its short form (`Apple Inc.` -> `apple`).
_LEGAL = frozenset(
    {
        "inc", "corp", "co", "ltd", "plc", "llc", "lp", "sa", "nv", "ag", "se",
        "com", "holdings", "holding", "group", "class", "a", "b", "c",
    }
)  # fmt: skip
# Suffix words a company match extends over when written capitalised
# (`Microsoft` + ` Corporation`); single letters never (`Apple, a leader`).
_EXTEND = frozenset(
    {"inc", "corp", "co", "ltd", "plc", "llc", "lp", "sa", "nv", "ag", "se", "com"}
)
_STRICT_LENGTH = 3
_MAX_GAP = 2  # ", " or "." between a name and its legal suffix
_MEMBER_SUFFIX = re.compile(r"(Segment)?Member$")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TICKER = r"([A-Z][A-Z0-9]{0,4}(?:[.\-][A-Z]{1,2})?)"
_EXCHANGE = r"(?:NYSE|NASDAQ|Nasdaq)(?: American| Global Select Market)?\s*:\s*"
_PAREN_TICKER = re.compile(rf"\(\s*(?:{_EXCHANGE})?{_TICKER}\s*\)")
_EXCHANGE_TICKER = re.compile(rf"(?<!\()\b{_EXCHANGE}{_TICKER}(?![\w.\-])")
_EXCHANGE_PREFIX = re.compile(rf"\b{_EXCHANGE}(?={_TICKER})")
_ROMAN = re.compile(r"^[IVXLC]+$")
_MIN_PAREN_TICKER = 2
# Words an acronym skips: "Securities and Exchange Commission (SEC)".
_ACRONYM_GLUE = frozenset({"and", "of", "the", "for", "on", "in", "s"})


@dataclass(frozen=True)
class GazetteerEntry:
    surface: str
    entity_id: str
    node_type: str
    kind: EntryKind = "name"
    scope: str | None = None  # a filer CIK: matches only in that filer's text
    # Whether a one-word short form (`Eastern Co` -> `eastern`) may match:
    # off for the ~10k SEC registrants, on for layer-1 companies and members.
    one_word: bool = True


@dataclass(frozen=True)
class GazetteerHit:
    start: int  # character offsets in the text, end exclusive
    end: int
    text: str
    node_type: str
    entity_id: str | None  # None when the surface names several entities
    candidates: tuple[str, ...]
    kind: EntryKind


@dataclass(frozen=True)
class _Token:
    start: int
    end: int
    raw: str
    folded: str


def _fold(raw: str) -> str:
    if raw == "&":
        return "and"
    ascii_text = unicodedata.normalize("NFKD", raw).encode("ascii", "ignore").decode()
    word = (ascii_text or raw).lower()
    return _CANONICAL.get(word, word)


def _tokens(text: str) -> list[_Token]:
    return [
        _Token(m.start(), m.end(), m.group(), _fold(m.group()))
        for m in _TOKEN.finditer(text)
    ]


def name_key(name: str) -> str:
    """Folded words of a name: `NVIDIA Corporation` -> `nvidia corp`."""

    return " ".join(token.folded for token in _tokens(name))


def short_key(name: str) -> str:
    """The name key without leading `the` and trailing legal-form words."""

    words = name_key(name).split()
    while words and words[-1] in _LEGAL:
        words.pop()
    while words and words[0] == "the":
        words.pop(0)
    return " ".join(words)


def _ticker_key(ticker: str) -> str:
    return re.sub(r"[.\-/ ]", "", ticker.upper())


def common_words(
    texts: Iterable[str], *, min_count: int = 2, min_share: float = 0.25
) -> frozenset[str]:
    """Folded words written in lowercase at least `min_count` times and in at
    least `min_share` of their occurrences: ordinary words, not names."""

    lower: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for text in texts:
        for token in _tokens(text):
            total[token.folded] += 1
            if token.raw.islower():
                lower[token.folded] += 1
    return frozenset(
        word
        for word, count in lower.items()
        if count >= min_count and count >= min_share * total[word]
    )


@dataclass(frozen=True)
class _Surface:
    entity_id: str
    node_type: str
    scope: str | None
    exact: str | None  # short one-word names: the only accepted spelling


class Gazetteer:
    """Entries compiled into a name automaton and a ticker table."""

    def __init__(
        self, entries: Iterable[GazetteerEntry], common: Collection[str] = ()
    ) -> None:
        names: dict[str, set[_Surface]] = {}
        tickers: dict[str, set[_Surface]] = {}
        for entry in entries:
            if entry.kind == "ticker":
                surface = _Surface(entry.entity_id, entry.node_type, entry.scope, None)
                tickers.setdefault(_ticker_key(entry.surface), set()).add(surface)
                continue
            for key in {name_key(entry.surface), short_key(entry.surface)}:
                exact = _one_word_rule(entry, key, common)
                if exact is not False:
                    names.setdefault(key, set()).add(
                        _Surface(entry.entity_id, entry.node_type, entry.scope, exact)
                    )
        self._tickers = tickers
        self._names = names
        self._automaton = ahocorasick.Automaton()
        for key in names:
            self._automaton.add_word(f" {key} ", key)
        if names:
            self._automaton.make_automaton()

    def __len__(self) -> int:
        return len(self._names) + len(self._tickers)

    def find(self, text: str, cik: str | None = None) -> list[GazetteerHit]:
        """Non-overlapping hits in `text` of the filer `cik`, in text order."""

        tokens = _tokens(text)
        exchanges = [m.span() for m in _EXCHANGE_PREFIX.finditer(text)]
        candidates = [
            hit
            for hit in self._name_hits(text, tokens, cik)
            if all(hit.end <= a or hit.start >= b for a, b in exchanges)
        ]
        candidates += self._ticker_hits(text, cik)
        candidates.sort(key=lambda h: (-(h.end - h.start), h.start))
        chosen: list[GazetteerHit] = []
        for hit in candidates:
            if all(hit.end <= c.start or hit.start >= c.end for c in chosen):
                chosen.append(hit)
        return sorted(chosen, key=lambda h: h.start)

    def _name_hits(
        self, text: str, tokens: list[_Token], cik: str | None
    ) -> Iterator[GazetteerHit]:
        if not tokens or not self._names:
            return
        stream = " " + " ".join(t.folded for t in tokens) + " "
        index: dict[int, int] = {}
        position = 1
        for i, token in enumerate(tokens):
            index[position] = i
            position += len(token.folded) + 1
        for last, key in self._automaton.iter(stream):
            first = index[last - len(key) - 1 + 1]
            stop = first + key.count(" ") + 1
            span = tokens[first:stop]
            raw = text[span[0].start : span[-1].end]
            surfaces = [
                s
                for s in self._names[key]
                if (s.scope is None or s.scope == cik)
                and (s.exact is None or s.exact == span[0].raw)
            ]
            if not surfaces or not any(c.isupper() for c in raw):
                continue
            node_type, entity_id, ids = _resolve(surfaces)
            if node_type == "Company":
                while stop < len(tokens) and _extends(text, tokens, stop):
                    stop += 1
                if stop == first + 1 and _inside_name(text, tokens, stop):
                    continue
            start, end = span[0].start, tokens[stop - 1].end
            yield GazetteerHit(
                start, end, text[start:end], node_type, entity_id, ids, "name"
            )

    def _ticker_hits(self, text: str, cik: str | None) -> Iterator[GazetteerHit]:
        for pattern in (_PAREN_TICKER, _EXCHANGE_TICKER):
            for match in pattern.finditer(text):
                ticker = match.group(1)
                if pattern is _PAREN_TICKER and not _paren_ticker(text, match):
                    continue
                surfaces = [
                    s
                    for s in self._tickers.get(_ticker_key(ticker), ())
                    if s.scope is None or s.scope == cik
                ]
                if not surfaces:
                    continue
                node_type, entity_id, ids = _resolve(surfaces)
                yield GazetteerHit(
                    match.start(1),
                    match.end(1),
                    ticker,
                    node_type,
                    entity_id,
                    ids,
                    "ticker",
                )


def _one_word_rule(
    entry: GazetteerEntry, key: str, common: Collection[str]
) -> str | None | Literal[False]:
    """False to drop the key; else the only accepted spelling (None = any)."""

    words = key.split()
    if len(words) != 1:
        return None if words else False
    if key in common or (not entry.one_word and key != name_key(entry.surface)):
        return False
    if len(key) > _STRICT_LENGTH:
        return None
    if entry.scope is None:
        return False  # `RTX`, `Q2`: global short names are tickers, not names
    return next((t.raw for t in _tokens(entry.surface) if t.folded == key), False)


def _extends(text: str, tokens: list[_Token], stop: int) -> bool:
    token = tokens[stop]
    gap = text[tokens[stop - 1].end : token.start]
    return (
        token.folded in _EXTEND
        and (token.raw[0].isupper() or token.folded == "com")
        and len(gap) <= _MAX_GAP
        and not gap.strip(" ,.")
    )


def _inside_name(text: str, tokens: list[_Token], stop: int) -> bool:
    """A one-word company name followed by a capitalised word is part of a
    longer name (`Southern Methodist University`, `Oracle Cloud`)."""

    if stop >= len(tokens):
        return False
    following = tokens[stop]
    return (
        text[tokens[stop - 1].end : following.start] == " "
        and following.raw[0].isupper()
    )


def _paren_ticker(text: str, match: re.Match[str]) -> bool:
    """A bare `(XYZ)` is a ticker unless it is a list mark, a roman numeral,
    part of a name (`Holdco (UK) Limited`) or an acronym of the words before
    it: their initials (`Federal Trade Commission (FTC)`) or, for lowercase
    words, their letters in order (`noncontrolling interests (NCI)`)."""

    ticker = match.group(1)
    if not match.group(0)[1:].lstrip().startswith(ticker):
        return True  # after an exchange prefix
    if len(ticker) < _MIN_PAREN_TICKER or _ROMAN.match(ticker):
        return False
    after = _tokens(text[match.end() : match.end() + 20])
    if after and after[0].folded in _EXTEND and after[0].raw[0].isupper():
        return False
    return not _acronym(ticker, text[max(0, match.start() - 200) : match.start()])


def _acronym(ticker: str, before: str) -> bool:
    letters = "".join(c for c in ticker if c.isalpha()).lower()
    words = [w for w in _tokens(before) if w.folded not in _ACRONYM_GLUE]
    words = words[-len(letters) :] if letters else []
    if not words:
        return False
    if "".join(w.raw[0] for w in words).lower() == letters:
        return True
    for start in range(len(words)):
        tail = words[start:]
        if tail[0].folded[0] == letters[0] and all(w.raw.islower() for w in tail):
            return _subsequence(letters, "".join(w.folded for w in tail))
    return False


def _subsequence(needle: str, haystack: str) -> bool:
    rest = iter(haystack)
    return all(c in rest for c in needle)


def _resolve(surfaces: list[_Surface]) -> tuple[str, str | None, tuple[str, ...]]:
    """Node type, the entity ID when unambiguous, and every candidate ID."""

    # A registrant or standard place beats a filer's member of its type.
    global_types = {s.node_type for s in surfaces if s.scope is None}
    surfaces = [
        s for s in surfaces if s.scope is None or s.node_type not in global_types
    ]
    ids = tuple(sorted({s.entity_id for s in surfaces}))
    types = Counter(s.node_type for s in surfaces)
    node_type = min(types, key=lambda t: (-types[t], t))
    return node_type, ids[0] if len(ids) == 1 else None, ids


# Builders from the real sources.


def cik_id(cik: str | int) -> str:
    return f"cik:{int(cik):010d}"


def ticker_entries(records: Iterable[Mapping[str, Any]]) -> list[GazetteerEntry]:
    """SEC `company_tickers.json` rows (`cik_str`, `ticker`, `title`)."""

    entries: list[GazetteerEntry] = []
    for record in records:
        entity = cik_id(record["cik_str"])
        entries.append(
            GazetteerEntry(record["title"], entity, "Company", one_word=False)
        )
        entries.append(GazetteerEntry(record["ticker"], entity, "Company", "ticker"))
    return entries


def company_entries(rows: Iterable[Mapping[str, Any]]) -> list[GazetteerEntry]:
    """(`cik`, `company_name`) rows: layer-1 companies or Silver header names
    (every name a CIK filed under, so former names too)."""

    return [
        GazetteerEntry(row["company_name"], cik_id(row["cik"]), "Company")
        for row in rows
    ]


def member_names(local_name: str) -> str:
    """`AlbertsonsCompaniesIncMember` -> `Albertsons Companies Inc`."""

    return _CAMEL.sub(" ", _MEMBER_SUFFIX.sub("", local_name)).strip()


def member_entries(rows: Iterable[Mapping[str, Any]]) -> list[GazetteerEntry]:
    """Layer-1 `members` rows with role `entity`: display name and local
    names; standard geography (`geo:*`) is global, the rest scoped to its CIK."""

    entries: list[GazetteerEntry] = []
    for row in rows:
        node_type = MEMBER_NODE_TYPES.get(row["label"])
        if row["role"] != "entity" or node_type is None:
            continue
        member = row["member_id"]
        scope = None if member.startswith("geo:") else row["cik"]
        surfaces = {row["display_name"]}
        if scope is not None:  # standard places: local names are codes (`DC`)
            surfaces |= {member_names(name) for name in row["local_names"] or ()}
        entries += [
            GazetteerEntry(surface, member, node_type, scope=scope)
            for surface in sorted(surfaces)
            if surface
        ]
    return entries


def geo_entries(rows: Iterable[Mapping[str, str]]) -> list[GazetteerEntry]:
    """`config/graph_rag_geo_names.csv` rows (`vocabulary`, `code`, `name`)."""

    return [
        GazetteerEntry(
            row["name"], f"geo:{row['vocabulary']}:{row['code']}", "Geography"
        )
        for row in rows
    ]


def latest_company_tickers(bronze_dir: Path) -> Path:
    """`company_tickers.json` of the latest universe snapshot under Bronze
    (`<bronze>/sec_filings`)."""

    paths = sorted(bronze_dir.glob("universe_snapshots/*/company_tickers.json"))
    if not paths:
        raise FileNotFoundError(f"no company_tickers.json under {bronze_dir}")
    return paths[-1]


def read_source_entries(
    *,
    tickers_path: Path,
    gold_dir: Path,
    silver_dir: Path,
    geo_path: Path,
) -> list[GazetteerEntry]:
    """Every gazetteer entry: SEC tickers, layer-1 companies and members,
    Silver header names, geography names."""

    with tickers_path.open(encoding="utf-8") as handle:
        entries = ticker_entries(json.load(handle).values())
    with open_gold_catalog_read_only(gold_dir) as catalog:
        companies = catalog.load_table("graph_rag.companies")
        entries += company_entries(_read(companies, ["cik", "company_name"]))
        members = catalog.load_table("graph_rag.members")
        columns = ["member_id", "cik", "label", "display_name", "role", "local_names"]
        entries += member_entries(_read(members, columns))
    with open_silver_catalog_read_only(silver_dir) as catalog:
        headers = catalog.load_table("sec_filings.filing_entities")
        names = {
            (r["cik"], r["company_name"])
            for r in _read(headers, ["cik", "company_name"])
        }
        entries += company_entries(
            {"cik": cik, "company_name": name} for cik, name in sorted(names)
        )
    with geo_path.open(encoding="utf-8", newline="") as handle:
        entries += geo_entries(csv.DictReader(handle))
    return entries


def _read(table: Any, columns: list[str]) -> Iterator[dict[str, Any]]:
    for batch in scan_batches(table, columns):
        yield from batch.to_pylist()
