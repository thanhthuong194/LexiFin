"""Where a text names a company, and the order it names companies in.

Shared by `checks` (writer drafts) and `graph_match` (answers, passages):
whole-word matching on lowercased, ASCII-folded text (`đ` as `d`), tickers
case-sensitive.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from src.evals.numbers import value_tokens
from src.evals.testset import CompanyRef, whole_number
from src.rag_engine.retrieval.companies import normalize_name

# A ranking listed lowest first: the question or answer asks for the lowest.
LOWEST = re.compile(
    r"\b(lowest|smallest|least|fewest|bottom)\b|thấp nhất|nhỏ nhất|ít nhất",
    re.IGNORECASE,
)
# Company naming: tickers of at least TICKER_MIN letters, distinctive name
# words of at least NAME_WORD_MIN letters not in GENERIC_NAME_WORDS.
TICKER_MIN = 2
NAME_WORD_MIN = 4
GENERIC_NAME_WORDS = frozenset(
    {"american", "america", "international", "national", "united", "general",
     "first", "financial", "energy", "corporation", "company", "industries",
     "technologies", "technology", "systems", "services", "global", "bank",
     "bancorp", "bancshares", "foods", "food", "electric", "power", "capital",
     "communications", "health", "healthcare", "resources", "brands",
     "partners", "trust", "realty", "properties", "pharmaceuticals",
     "insurance", "motors", "airlines", "materials", "products", "solutions",
     "entertainment", "worldwide", "north", "south", "west", "east",
     "pacific", "southern", "northern", "western", "eastern", "platforms",
     "group", "holdings", "enterprises", "investment", "investments",
     "management", "networks", "software", "semiconductor", "devices",
     "scientific", "medical", "therapeutics", "petroleum", "chemical",
     "chemicals", "manufacturing", "markets", "stores", "restaurants",
     "hotels", "resorts", "water", "utilities", "data", "digital", "life",
     "home", "homes", "auto", "automotive", "mobile", "media", "royal",
     "standard", "street", "state", "city", "river", "lake", "mountain",
     "union", "federal", "mutual", "republic", "interactive", "labs",
     "laboratories", "instruments", "aerospace", "industrial", "logistics",
     "income", "real", "estate", "equity", "fund", "funds", "news", "cruise",
     "waste", "light", "gas", "oil", "property", "computer", "computers",
     "semiconductors", "beverage", "beverages", "micro", "super"}
)  # fmt: skip
# SEC conformed names end in a state code: `CORP/TX`, `CO/`, `INC /DE/`.
_STATE_SUFFIX = re.compile(r"\s*/[A-Za-z]{0,3}/?\s*$")
# Final words of a name that only say where (T-MOBILE US, INC.).
COUNTRY_WORDS = frozenset(("us", "usa"))
_D = str.maketrans("đĐ", "dD")


def company_name(name: str) -> str:
    """`normalize_name` after an SEC state suffix: `VALERO ENERGY CORP/TX`
    -> `valero energy`, `WALT DISNEY CO/` -> `walt disney`."""

    return normalize_name(_STATE_SUFFIX.sub("", name))


def name_phrases(company: CompanyRef) -> list[str]:
    """Phrases naming the company: each name, alias and former name
    (`company_name`), without a final country word (`t mobile` for T-MOBILE
    US), and each distinctive word of them (4+ letters, not in
    GENERIC_NAME_WORDS): `hormel` for HORMEL FOODS, `disney` for WALT DISNEY."""

    phrases: list[str] = []
    for name in (company.name, *company.aliases, *company.former_names):
        if phrase := company_name(name):
            phrases.append(phrase)
            head, _, last = phrase.rpartition(" ")
            if head and last in COUNTRY_WORDS:
                phrases.append(head)
            phrases += [
                w
                for w in phrase.split()
                if len(w) >= NAME_WORD_MIN
                and w not in GENERIC_NAME_WORDS
                and not w.isdigit()
            ]
    return list(dict.fromkeys(phrases))


def names_company(text: str, company: CompanyRef) -> bool:
    """Named by a ticker of 2+ letters, a name phrase (`name_phrases`)."""

    return bool(mention_positions(text, company))


def _fold(text: str) -> str:
    """`text` lowercased and ASCII-folded char by char (same length; `đ` -> `d`)."""

    return "".join(
        (unicodedata.normalize("NFKD", c).encode("ascii", "ignore").decode() or " ")[:1]
        for c in text.translate(_D).lower()
    )


def mention_positions(text: str, company: CompanyRef) -> list[int]:
    """Offsets in `text` where it names the company (as `names_company`)."""

    folded = _fold(text)
    found: list[int] = []
    for phrase in name_phrases(company):
        joined = r"[^a-z0-9]*".join(map(_name_word, phrase.split()))
        pattern = rf"(?<![a-z0-9]){joined}(?![a-z0-9])"
        found += [m.start() for m in re.finditer(pattern, folded)]
    for ticker in company.tickers:
        if len(ticker) >= TICKER_MIN:
            pattern = rf"(?<![A-Za-z0-9]){re.escape(ticker)}(?![A-Za-z0-9])"
            found += [m.start() for m in re.finditer(pattern, text)]
    return sorted(set(found))


def _name_word(word: str) -> str:
    """Regex of a name word: `and` also as `&` (AT&T), a final `s` also
    after an apostrophe (Lowe's for `lowes`)."""

    if word == "and":
        return "(?:and|&)"
    if len(word) > 2 and word.endswith("s"):
        return re.escape(word[:-1]) + "[' ]?s"
    return re.escape(word)


# A company's value: (plain decimal, XBRL decimals).
Value = tuple[str, str | None]


def _company_position(
    text: str, company: CompanyRef, value: Value | None
) -> int | None:
    """Where `text` places the company: its mention nearest the first
    statement of its `value`, else its last mention."""

    mentions = mention_positions(text, company)
    if not mentions:
        return None
    tokens = [] if value is None else value_tokens(text, *value, any_sign=True)
    found = next(
        (m.start() for t in tokens if (m := whole_number(t).search(text))), None
    )
    if found is None:
        return mentions[-1]
    return min(mentions, key=lambda m: abs(m - found))


def asks_lowest(*texts: str) -> bool:
    """A question or answer about the lowest (en/vi): a ranking may then
    list companies lowest first."""

    return any(LOWEST.search(t) for t in texts)


def in_order(
    text: str,
    companies: Sequence[CompanyRef],
    values: Sequence[Value | None] = (),
    *,
    reverse: bool = False,
) -> bool:
    """`text` names every company in this order (each placed by its mention
    nearest its value, `values` parallel to `companies`), or in the reverse
    order when `reverse` (the question asks for the lowest)."""

    padded = [*values, *[None] * len(companies)][: len(companies)]
    found = [
        _company_position(text, c, v) for c, v in zip(companies, padded, strict=True)
    ]
    positions = [p for p in found if p is not None]
    if len(set(positions)) < len(found):
        return False
    return positions == sorted(positions) or (
        reverse and positions == sorted(positions, reverse=True)
    )
