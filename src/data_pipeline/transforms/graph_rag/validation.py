"""Code checks on extracted claims (no LLM)."""

from __future__ import annotations

import re
from collections.abc import Collection

from src.data_pipeline.contracts.graph_rag.layer2 import ClaimDraft, Mention, Pair
from src.data_pipeline.transforms.graph_rag.schema import Layer2Schema, Relation

_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-"})
_SPACE = re.compile(r"\s+")


def normalized(text: str) -> str:
    """Curly quotes and dashes made plain, whitespace collapsed, lowercase."""

    return _SPACE.sub(" ", text.translate(_QUOTES)).strip().lower()


def quote_in_text(quote: str, text: str) -> bool:
    """The quote is a verbatim (normalized) substring of the text."""

    needle = normalized(quote)
    return bool(needle) and needle in normalized(text)


# Qualifiers whose value is a short code (status=completed, kind=vie,
# role=plaintiff, basis=director), not text copied from the quote.
CODED_QUALIFIERS = frozenset({"status", "kind", "role", "basis"})

_NUMBER = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(thousand|million|billion|trillion)?", re.IGNORECASE
)
_SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}


def oriented(draft: ClaimDraft, pair: Pair) -> tuple[Mention, Mention | None]:
    """(subject, object) of the claim: the pair's mentions, swapped back when
    the relation reads from the pair's object to its subject."""

    if draft.swapped and pair.object is not None:
        return pair.object, pair.subject
    return pair.subject, pair.object


def domain_ok(relation: Relation, subject_type: str, object_type: str) -> bool:
    """Domain/range admit the two types (either way round when symmetric)."""

    forward = subject_type in relation.subject and object_type in relation.object
    backward = object_type in relation.subject and subject_type in relation.object
    return forward or (relation.symmetric and backward)


def _numbers(text: str) -> set[float]:
    """Every number of the text, raw and multiplied by a scale word after it."""

    found: set[float] = set()
    for digits, scale in _NUMBER.findall(text):
        value = float(digits.replace(",", ""))
        found.add(value)
        if scale:
            found.add(value * _SCALES[scale.lower()])
    return found


def value_in_quote(value: str, quote: str) -> bool:
    """The value is in the quote as text, or every number of it is
    ("18%" ~ "18 percent", "$5 billion" ~ "$5.0 billion" ~ "$5,000 million")."""

    if normalized(value) in normalized(quote):
        return True
    wanted = [
        _numbers(digits + " " + scale) for digits, scale in _NUMBER.findall(value)
    ]
    have = _numbers(quote)
    return bool(wanted) and all(values & have for values in wanted)


def _quote_reason(draft: ClaimDraft, pair: Pair, unit_text: str) -> str | None:
    quote = draft.quote or ""
    if not quote:
        return "quote_missing"
    if not quote_in_text(quote, unit_text):
        return "quote_not_in_text"
    mentions = (pair.subject, pair.object) if pair.item == "pair" else ()
    if any(
        m is not None
        and m.source != "filer"
        and normalized(m.text) not in normalized(quote)
        for m in mentions
    ):
        return "mention_not_in_quote"
    if any(
        key not in CODED_QUALIFIERS and not value_in_quote(value, quote)
        for key, value in draft.qualifiers.items()
    ):
        return "qualifier_not_in_quote"
    return None


def _type_reason(
    draft: ClaimDraft, pair: Pair, relation: Relation, risk_codes: Collection[str]
) -> str | None:
    if pair.item == "text":
        if relation.item != "text":
            return "relation_not_allowed"
        if not draft.risk_codes or any(c not in risk_codes for c in draft.risk_codes):
            return "risk_code_unknown"
        return None
    if relation.name not in pair.allowed:
        return "relation_not_allowed"
    subject, obj = oriented(draft, pair)
    if obj is None or not domain_ok(relation, subject.node_type, obj.node_type):
        return "domain_range"
    return None


def reject_reason(
    draft: ClaimDraft,
    pair: Pair,
    unit_text: str,
    schema: Layer2Schema,
    risk_codes: Collection[str],
) -> str | None:
    """Why a relation draft fails the code checks, None when it passes.

    OTHER and none drafts pass through. A filer mention found by rule ("we")
    is not looked for in the quote ("our", "the Company" say the same).
    """

    if draft.verdict != "relation":
        return None
    relation = next((r for r in schema.relations if r.name == draft.relation), None)
    if relation is None:
        return "relation_unknown"
    return _quote_reason(draft, pair, unit_text) or _type_reason(
        draft, pair, relation, risk_codes
    )
