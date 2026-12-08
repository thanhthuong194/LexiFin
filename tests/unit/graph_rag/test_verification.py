from __future__ import annotations

import json
from typing import Any

from src.data_pipeline.contracts.graph_rag.layer2 import ClaimDraft, Mention, Pair
from src.data_pipeline.transforms.graph_rag.verification import needs_verify, verify
from src.llm.types import TextBlock
from tests.llm_support import FakeChat, reply

TEXT = "TSMC manufactures substantially all of our GPUs."


def _mention(text: str, start: int, source: str) -> Mention:
    return Mention(
        cik="1",
        text_sha256="d" * 64,
        start=start,
        end=start + len(text),
        text=text,
        node_type="Company",
        source=source,  # type: ignore[arg-type]
        score=1.0,
        sentence=0,
    )


PAIR = Pair(
    cik="1",
    text_sha256="d" * 64,
    item="pair",
    subject=_mention("our", 39, "filer"),
    object=_mention("TSMC", 0, "gazetteer"),
    allowed=("SUPPLIER_OF",),
    window=(0, len(TEXT)),
)


def _draft(pair_id: str = "p", **extra: Any) -> ClaimDraft:
    return ClaimDraft(
        pair_id=pair_id, verdict="relation", relation="SUPPLIER_OF", **extra
    )


def test_middle_band_and_disagreement_need_verify() -> None:
    assert needs_verify(_draft(screen_score=0.5), seed=1, sample_rate=0.0)
    assert not needs_verify(_draft(screen_score=0.9), seed=1, sample_rate=0.0)
    disagree = _draft(screen_relation="none", screen_score=0.95, llm_called=True)
    assert needs_verify(disagree, seed=1, sample_rate=0.0)
    agree = _draft(screen_relation="SUPPLIER_OF", screen_score=0.95, llm_called=True)
    assert not needs_verify(agree, seed=1, sample_rate=0.0)
    none = ClaimDraft(pair_id="p", verdict="none", screen_score=0.5)
    assert not needs_verify(none, seed=1, sample_rate=1.0)


def test_random_sample_is_seeded_and_near_its_rate() -> None:
    drafts = [_draft(f"p{i}") for i in range(2000)]
    first = [needs_verify(d, seed=7) for d in drafts]
    assert first == [needs_verify(d, seed=7) for d in drafts]
    assert first != [needs_verify(d, seed=8) for d in drafts]
    assert 150 < sum(first) < 250


def test_verify_asks_yes_no_about_the_oriented_claim() -> None:
    chat = FakeChat(
        [reply(json.dumps({"reason": "TSMC makes the GPUs.", "answer": "yes"}))]
    )
    draft = _draft(quote=TEXT, swapped=True, qualifiers={"supplies": "GPUs"})
    ok, reason = verify(chat, draft, PAIR, TEXT, definition="Subject supplies object.")
    assert ok and reason == "TSMC makes the GPUs."
    block = chat.calls[0][0][0].content[0]
    assert isinstance(block, TextBlock)
    assert '"TSMC" SUPPLIER_OF "our", supplies=GPUs' in block.text
    assert "Definition of SUPPLIER_OF: Subject supplies object." in block.text
    chat = FakeChat([reply(json.dumps({"reason": "No.", "answer": "no"}))])
    assert verify(chat, draft, PAIR, TEXT) == (False, "No.")
