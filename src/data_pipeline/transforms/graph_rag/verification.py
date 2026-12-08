"""Verify tier (layer-2 spec §4 step 5): a second model checks uncertain
claims and a seeded random sample with a yes/no question."""

from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel, Field

from src.data_pipeline.contracts.graph_rag.layer2 import ClaimDraft, Pair
from src.data_pipeline.transforms.graph_rag.validation import oriented
from src.llm import ChatModel, ChatOptions, Message, generate_structured

VERIFY_PROMPT = """You check one relation extracted from an SEC filing passage. \
Answer "yes" only when the quote itself states the relation between the two \
entities, in the given direction; otherwise "no". Give a one-sentence reason first."""

VERIFY_QUESTION = """Passage:
\"\"\"
{text}
\"\"\"

Quote: "{quote}"
Claim: "{subject}" {relation} "{object}"{qualifiers}
{definition}
Does the quote state this relation between these two entities?"""


class _Answer(BaseModel):
    reason: str = Field(description="One sentence")
    answer: Literal["yes", "no"]


def _sampled(key: str, seed: int, rate: float) -> bool:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < rate


def needs_verify(
    draft: ClaimDraft,
    *,
    seed: int,
    sample_rate: float = 0.1,
    band: tuple[float, float] = (0.3, 0.7),
) -> bool:
    """A relation draft goes to verify when its screen score lies in the middle
    band, the screen and LLM tiers disagree, or a seeded hash of its claim
    falls in the random sample (stable across runs)."""

    if draft.verdict != "relation":
        return False
    low, high = band
    if draft.screen_score is not None and low <= draft.screen_score <= high:
        return True
    if (
        draft.llm_called
        and draft.screen_relation is not None
        and draft.screen_relation != draft.relation
    ):
        return True
    key = f"{draft.pair_id}:{draft.relation}:{','.join(draft.risk_codes)}"
    return _sampled(key, seed, sample_rate)


def verify(
    chat: ChatModel,
    draft: ClaimDraft,
    pair: Pair,
    unit_text: str,
    *,
    definition: str = "",
) -> tuple[bool, str]:
    """(the quote states the claim, the model's reason). LLM errors propagate."""

    subject, obj = oriented(draft, pair)
    object_text = obj.text if obj is not None else ", ".join(draft.risk_codes)
    qualifiers = "".join(f", {k}={v}" for k, v in draft.qualifiers.items())
    question = VERIFY_QUESTION.format(
        text=unit_text,
        quote=draft.quote or "",
        subject=subject.text,
        relation=draft.relation,
        object=object_text,
        qualifiers=qualifiers,
        definition=f"Definition of {draft.relation}: {definition}"
        if definition
        else "",
    )
    answer, _ = generate_structured(
        chat, [Message.user(question)], _Answer, ChatOptions(system=VERIFY_PROMPT)
    )
    return answer.answer == "yes", answer.reason
