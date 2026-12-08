from __future__ import annotations

from typing import Any

import pytest

from src.data_pipeline.contracts.graph_rag.layer2 import ClaimDraft, Mention, Pair
from src.data_pipeline.transforms.graph_rag.schema import load_schema
from src.data_pipeline.transforms.graph_rag.validation import (
    oriented,
    reject_reason,
    value_in_quote,
)

SCHEMA = load_schema()
TEXT = (
    "Sales to Apple accounted for 18% of our revenue. "
    "Amy Hood, Executive Vice President and Chief Financial Officer."
)
QUOTE = "Sales to Apple accounted for 18% of our revenue."
RISKS = {"operations.supply_chain"}


def _mention(text: str, node_type: str, source: str = "gazetteer") -> Mention:
    start = TEXT.find(text)
    return Mention(
        cik="1",
        text_sha256="c" * 64,
        start=max(start, 0),
        end=max(start, 0) + len(text),
        text=text,
        node_type=node_type,
        source=source,  # type: ignore[arg-type]
        score=1.0,
        sentence=0,
    )


FILER = _mention("our", "Company", "filer")
APPLE = _mention("Apple", "Company")
AMY = _mention("Amy Hood", "Person")


def _pair(subject: Mention, obj: Mention | None, item: str = "pair") -> Pair:
    allowed = (
        SCHEMA.allowed(subject.node_type, obj.node_type) if obj else ("EXPOSED_TO",)
    )
    return Pair(
        cik="1",
        text_sha256="c" * 64,
        item=item,  # type: ignore[arg-type]
        subject=subject,
        object=obj,
        allowed=allowed,
        window=(0, len(TEXT)),
    )


def _draft(relation: str = "CUSTOMER_OF", **extra: Any) -> ClaimDraft:
    fields: dict[str, Any] = {"quote": QUOTE, "swapped": True, **extra}
    return ClaimDraft(pair_id="p", verdict="relation", relation=relation, **fields)


def _reason(draft: ClaimDraft, pair: Pair | None = None) -> str | None:
    return reject_reason(draft, pair or _pair(FILER, APPLE), TEXT, SCHEMA, RISKS)


def test_valid_relation_passes_and_orientation_follows_swap() -> None:
    draft = _draft(qualifiers={"revenue_share": "18 percent", "kind": "goods"})
    assert _reason(draft) is None
    assert oriented(draft, _pair(FILER, APPLE)) == (APPLE, FILER)


def test_other_and_none_pass_through() -> None:
    assert _reason(ClaimDraft(pair_id="p", verdict="other", quote="nowhere")) is None
    assert _reason(ClaimDraft(pair_id="p", verdict="none")) is None


@pytest.mark.parametrize(
    ("draft", "reason"),
    [
        (_draft("NOT_A_RELATION"), "relation_unknown"),
        (_draft(quote=None), "quote_missing"),
        (_draft(quote="Sales to Apple fell."), "quote_not_in_text"),
        (_draft(quote="accounted for 18% of our revenue."), "mention_not_in_quote"),
        (_draft(qualifiers={"revenue_share": "20%"}), "qualifier_not_in_quote"),
        (_draft("OFFERS"), "relation_not_allowed"),
    ],
)
def test_each_reject_reason(draft: ClaimDraft, reason: str) -> None:
    assert _reason(draft) == reason


def test_domain_range_after_swap() -> None:
    quote = "Amy Hood, Executive Vice President and Chief Financial Officer."
    pair = _pair(AMY, FILER)
    assert _reason(_draft("OFFICER_OF", quote=quote, swapped=False), pair) is None
    swapped = _draft("OFFICER_OF", quote=quote, swapped=True)
    assert _reason(swapped, pair) == "domain_range"


def test_text_item_risk_codes() -> None:
    item = _pair(FILER, None, "text")
    known = _draft("EXPOSED_TO", risk_codes=("operations.supply_chain",))
    assert _reason(known, item) is None
    unknown = _draft("EXPOSED_TO", risk_codes=("made.up",))
    assert _reason(unknown, item) == "risk_code_unknown"
    assert _reason(_draft("CUSTOMER_OF"), item) == "relation_not_allowed"


@pytest.mark.parametrize(
    ("value", "quote", "found"),
    [
        ("18%", "accounted for 18 percent of revenue", True),
        ("$5 billion", "a $5.0 billion revolving credit agreement", True),
        ("$5,000 million", "a $5 billion facility", True),
        ("$5 billion", "a $50 billion facility", False),
        ("Bain Capital", "sold to “Bain   Capital”", True),
        ("GPUs", "chips", False),
    ],
)
def test_value_in_quote(value: str, quote: str, found: bool) -> None:
    assert value_in_quote(value, quote) is found
