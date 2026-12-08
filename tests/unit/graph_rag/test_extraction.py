from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from src.data_pipeline.contracts.graph_rag.layer2 import Mention, Pair
from src.data_pipeline.transforms.graph_rag import extraction
from src.data_pipeline.transforms.graph_rag.extraction import (
    PROMPTS,
    MissedPair,
    extract,
    extractor_version,
)
from src.data_pipeline.transforms.graph_rag.inputs import TextUnit
from src.data_pipeline.transforms.graph_rag.schema import SCHEMA_PATH, load_schema
from src.llm import Message
from src.llm.types import TextBlock
from tests.llm_support import FakeChat, reply

SCHEMA = load_schema()
SHA = "b" * 64
TEXT = (
    "Sales to Apple accounted for 18% of our revenue. "
    "We compete with Google in search. Microsoft is a partner."
)
RISKS = {"operations.supply_chain": "Dependence on few suppliers."}


def _text(message: Message) -> str:
    block = message.content[0]
    assert isinstance(block, TextBlock)
    return block.text


def _unit() -> TextUnit:
    return TextUnit(
        cik="0000000001",
        text_sha256=SHA,
        text=TEXT,
        company_name="Acme Corp",
        form="10-K",
        filing_date=date(2025, 2, 1),
        fiscal_year=2024,
        fiscal_period="FY",
        section_topic="business",
        section_title="Item 1. Business",
    )


def _mention(text: str, node_type: str = "Company") -> Mention:
    start = 0 if text == "we" else TEXT.index(text)
    return Mention(
        cik="0000000001",
        text_sha256=SHA,
        start=start,
        end=start + len(text),
        text=text,
        node_type=node_type,
        source="filer" if text == "we" else "gazetteer",
        score=1.0,
        sentence=0,
    )


def _pair(obj: str) -> Pair:
    return Pair(
        cik="0000000001",
        text_sha256=SHA,
        item="pair",
        subject=_mention("we"),
        object=_mention(obj),
        allowed=SCHEMA.allowed("Company", "Company"),
        window=(0, len(TEXT)),
    )


def _text_item() -> Pair:
    return Pair(
        cik="0000000001",
        text_sha256=SHA,
        item="text",
        subject=_mention("we"),
        object=None,
        allowed=("EXPOSED_TO",),
        window=(0, len(TEXT)),
    )


def _answer(index: int, relation: str, **extra: Any) -> dict[str, Any]:
    return {
        "index": index,
        "relation": relation,
        "other_phrase": extra.get("other_phrase", ""),
        "reversed": extra.get("reversed", False),
        "qualifiers": extra.get("qualifiers", []),
        "quote": extra.get("quote", ""),
    }


def _reply(pairs: list[dict[str, Any]], **extra: Any) -> Any:
    return reply(json.dumps({"pairs": pairs, "missed": [], **extra}))


def test_answers_become_drafts_with_swaps_other_and_none() -> None:
    pairs = [_pair("Apple"), _pair("Google"), _pair("Microsoft")]
    chat = FakeChat(
        [
            _reply(
                [
                    _answer(
                        1,
                        "CUSTOMER_OF",
                        reversed=True,
                        quote="Sales to Apple accounted for 18% of our revenue.",
                        qualifiers=[
                            {"key": "revenue_share", "value": "18%"},
                            {"key": "kind", "value": " "},
                        ],
                    ),
                    _answer(
                        2,
                        "COMPETES_WITH",
                        reversed=True,
                        quote="We compete with Google in search.",
                    ),
                    _answer(
                        3,
                        "OTHER",
                        other_phrase="partner",
                        quote="Microsoft is a partner.",
                    ),
                ],
                missed=[
                    {
                        "subject": "Google",
                        "relation": "OTHER",
                        "object": "Microsoft",
                        "quote": "x",
                    }
                ],
            )
        ]
    )
    drafts, missed = extract(chat, SCHEMA, _unit(), pairs, risk_codes={})
    customer, competes, other = drafts
    assert customer.relation == "CUSTOMER_OF" and customer.swapped
    assert customer.qualifiers == {"revenue_share": "18%"}
    assert customer.llm_called and customer.verdict == "relation"
    assert competes.relation == "COMPETES_WITH" and not competes.swapped  # symmetric
    assert other.verdict == "other" and other.other_phrase == "partner"
    assert missed == [MissedPair("Google", "OTHER", "Microsoft", "x")]


def test_prompt_carries_definitions_rules_and_context() -> None:
    chat = FakeChat([_reply([_answer(1, "none")])])
    drafts, _ = extract(chat, SCHEMA, _unit(), [_pair("Apple")], risk_codes={})
    assert drafts[0].verdict == "none"
    messages, options = chat.calls[0]
    assert options is not None and options.system is not None
    system = options.system
    customer = SCHEMA.relation("CUSTOMER_OF")
    for part in (customer.definition, customer.example, customer.counterexample):
        assert part in system
    assert "OFFERS, never SUPPLIER_OF" in system
    assert "Acme Corp (10-K, filed 2025-02-01" in system
    assert "Item 1. Business" in system
    assert "Risk codes" not in system
    # Only the pair's allowed relations are defined (fewer tokens per call).
    assert SCHEMA.relation("OFFICER_OF").definition not in system
    user = _text(messages[0])
    assert TEXT in user
    assert '1. subject "we" [Company] | object "Apple" [Company]' in user
    assert options.output_schema is not None
    answer = options.output_schema.json_schema["$defs"]["PairAnswer"]
    assert "COMPETES_WITH" in answer["properties"]["relation"]["enum"]
    assert "OFFICER_OF" not in answer["properties"]["relation"]["enum"]


def test_unanswered_pair_is_rejected() -> None:
    chat = FakeChat([_reply([])])
    drafts, _ = extract(chat, SCHEMA, _unit(), [_pair("Apple")], risk_codes={})
    assert drafts[0].verdict == "rejected"
    assert drafts[0].reject_reason == extraction.NO_ANSWER


def test_text_item_gives_one_draft_per_risk_code() -> None:
    risks = [
        {"code": "operations.supply_chain", "quote": "Microsoft is a partner."},
        {"code": "operations.supply_chain", "quote": "dup"},
    ]
    chat = FakeChat([_reply([_answer(1, "none")], risks=risks)])
    drafts, _ = extract(
        chat, SCHEMA, _unit(), [_text_item(), _pair("Apple")], risk_codes=RISKS
    )
    assert [d.verdict for d in drafts] == ["none", "relation"]
    assert drafts[1].relation == "EXPOSED_TO"
    assert drafts[1].risk_codes == ("operations.supply_chain",)
    assert drafts[1].pair_id.endswith(":text")
    options = chat.calls[0][1]
    assert options is not None and options.system is not None
    assert "- operations.supply_chain: Dependence on few suppliers." in options.system


def test_text_item_without_risks_is_none_and_needs_codes() -> None:
    chat = FakeChat([_reply([], risks=[])])
    drafts, _ = extract(chat, SCHEMA, _unit(), [_text_item()], risk_codes=RISKS)
    assert [d.verdict for d in drafts] == ["none"]
    with pytest.raises(ValueError, match="risk codes"):
        extract(chat, SCHEMA, _unit(), [_text_item()], risk_codes={})


def test_many_pairs_are_split_and_cross_batch_missed_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(extraction, "MAX_PAIRS_PER_CALL", 2)
    pairs = [_pair("Apple"), _pair("Google"), _pair("Microsoft")]
    missed_apple = {
        "subject": "we",
        "relation": "OTHER",
        "object": "apple",
        "quote": "",
    }
    chat = FakeChat(
        [
            _reply([_answer(1, "none"), _answer(2, "none")]),
            _reply([_answer(1, "none")], missed=[missed_apple]),
        ]
    )
    drafts, missed = extract(chat, SCHEMA, _unit(), pairs, risk_codes={})
    assert [d.pair_id for d in drafts] == [p.pair_id for p in pairs]
    assert missed == [] and len(chat.calls) == 2
    assert "1. subject" in _text(chat.calls[1][0][0])  # renumbered per call


def test_extractor_version_tracks_schema_prompts_and_models(tmp_path: Path) -> None:
    base = extractor_version(SCHEMA_PATH, PROMPTS, ["m1"])
    assert base == extractor_version(SCHEMA_PATH, PROMPTS, ["m1"])
    assert base != extractor_version(SCHEMA_PATH, PROMPTS, ["m2"])
    assert base != extractor_version(SCHEMA_PATH, (*PROMPTS, "x"), ["m1"])
    copy = tmp_path / "schema.toml"
    copy.write_bytes(SCHEMA_PATH.read_bytes() + b"\n")
    assert base != extractor_version(copy, PROMPTS, ["m1"])
