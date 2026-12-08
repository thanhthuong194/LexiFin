"""LLM tier of relation classification (layer-2 spec §4 step 4).

One structured call per text unit with its numbered candidate pairs (split
above `MAX_PAIRS_PER_CALL`). Per pair the model answers a relation the pair
admits, `OTHER` with a short phrase, or `none`, plus direction, qualifiers
and a verbatim quote; a `missed` list reports entity pairs the mention step
did not list (a recall signal, returned apart). A text item (EXPOSED_TO) is
answered with risk taxonomy codes, one draft per code.

Direction: `ClaimDraft` carries no mentions. `swapped=True` means the model
read the relation from `pair.object` to `pair.subject`, so the claim's
subject is `pair.object` and its object `pair.subject`
(`validation.oriented`). Symmetric relations are never swapped.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, create_model

from src.data_pipeline.contracts.graph_rag.layer2 import ClaimDraft, Pair
from src.data_pipeline.transforms.graph_rag.inputs import TextUnit
from src.data_pipeline.transforms.graph_rag.schema import Layer2Schema, Relation
from src.data_pipeline.transforms.graph_rag.validation import CODED_QUALIFIERS
from src.llm import ChatModel, ChatOptions, Message, generate_structured

MAX_PAIRS_PER_CALL = 40
OTHER = "OTHER"
NONE = "none"
NO_ANSWER = "no_answer"  # reject reason of a pair the model skipped

SYSTEM_PROMPT = """You classify relations in one passage of an SEC filing by \
{company} ({form}, filed {filing_date}, section "{section}"). "We", "our", "us" \
and "the Company" mean {company}.

For each numbered pair answer exactly one of:
- a relation from that pair's `allowed` list, when a sentence of the passage \
states it between the two entities;
- {other}, with a short phrase in `other_phrase`, when the passage states a real \
relation between the two entities that no allowed relation covers;
- {none}, when the passage states no relation between them.

Rules:
- No relation without a sentence that states it; co-occurrence is not a relation.
- The filer's own products and services are OFFERS, never SUPPLIER_OF.
- Generic markets, industries or groups ("the cloud market", "consumer \
electronics", "outsourcing partners", "our customers") are not Segments or \
Companies: answer {none}.
- `reversed` is true when the relation reads from the pair's object to its \
subject (e.g. pair "we" / "Apple" with "Apple buys from us": CUSTOMER_OF, \
reversed). Symmetric relations: reversed false.
- `quote`: the shortest sentence or clause stating the answer, copied exactly \
from the passage, naming both entities. Empty for {none}.
- Qualifiers: only keys of the chosen relation, only when stated; values copied \
from the quote ("18%", "$5 billion"), except {coded}, which take a short code.
- `missed`: pairs of named entities with a schema relation stated in the \
passage that are not in the numbered list. Usually empty.

Relations allowed for these pairs:
{relations}"""

RISK_PROMPT = """
Risk item: list every risk code below that the passage states {company} \
itself faces (not risks to the industry in general), each with an exact quote \
stating it. Empty list when the passage states none.

Risk codes:
{codes}"""

USER_PROMPT = """Passage:
\"\"\"
{text}
\"\"\"

Pairs:
{pairs}"""

PROMPTS = (SYSTEM_PROMPT, RISK_PROMPT, USER_PROMPT)


@dataclass(frozen=True)
class MissedPair:
    """An entity pair the model found that the mention step did not list."""

    subject: str
    relation: str
    object: str
    quote: str


class _Qualifier(BaseModel):
    key: str
    value: str


class _Missed(BaseModel):
    subject: str
    relation: str
    object: str
    quote: str


class _Risk(BaseModel):
    code: str
    quote: str


def extractor_version(
    schema_path: Path, prompts: Sequence[str], model_ids: Sequence[str]
) -> str:
    """sha256 hex over the schema file bytes, prompt templates and model ids."""

    digest = hashlib.sha256(schema_path.read_bytes())
    for part in (*prompts, *model_ids):
        encoded = part.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big") + encoded)
    return digest.hexdigest()


def _relation_block(relation: Relation) -> str:
    direction = "<->" if relation.symmetric else "->"
    qualifiers = ", ".join(relation.qualifiers) or "none"
    return (
        f"- {relation.name} ({'/'.join(relation.subject)} {direction} "
        f"{'/'.join(relation.object)}): {relation.definition}\n"
        f"  qualifiers: {qualifiers}\n"
        f"  example: {relation.example}\n"
        f"  not this: {relation.counterexample}"
    )


def system_prompt(
    schema: Layer2Schema,
    unit: TextUnit,
    risk_codes: Mapping[str, str] | None,
    relations: Collection[str],
) -> str:
    """The system prompt with only `relations` (the pairs' allowed ones); the
    risk section only when a text item is asked."""

    prompt = SYSTEM_PROMPT.format(
        company=unit.company_name,
        form=unit.form,
        filing_date=unit.filing_date.isoformat(),
        section=unit.section_title,
        other=OTHER,
        none=NONE,
        coded="/".join(sorted(CODED_QUALIFIERS)),
        relations="\n".join(
            _relation_block(r) for r in schema.relations if r.name in relations
        )
        or "(none)",
    )
    if risk_codes:
        codes = "\n".join(f"- {code}: {line}" for code, line in risk_codes.items())
        prompt += RISK_PROMPT.format(company=unit.company_name, codes=codes)
    return prompt


def _pair_line(index: int, pair: Pair, text: str) -> str:
    assert pair.object is not None
    subject, obj = pair.subject, pair.object
    line = (
        f'{index}. subject "{subject.text}" [{subject.node_type}] | object '
        f'"{obj.text}" [{obj.node_type}] | allowed: {", ".join(pair.allowed)}'
    )
    # A name occurring more than once is pinned by its sentence window.
    if text.count(subject.text) > 1 or text.count(obj.text) > 1:
        start, end = pair.window
        line += f' | in: "{" ".join(text[start:end].split())}"'
    return line


def _literal(values: Sequence[str]) -> Any:
    return Literal[tuple(dict.fromkeys(values))] if values else str


def _output_model(
    schema: Layer2Schema, pairs: Sequence[Pair], risk_codes: Sequence[str] | None
) -> type[BaseModel]:
    relations = [name for pair in pairs for name in pair.allowed]
    qualifier_keys = [q for name in relations for q in schema.relation(name).qualifiers]
    qualifier = create_model(
        "Qualifier", __base__=_Qualifier, key=(_literal(qualifier_keys), ...)
    )
    answer = create_model(
        "PairAnswer",
        index=(int, ...),
        relation=(_literal([*relations, OTHER, NONE]), ...),
        other_phrase=(str, Field(description="Short phrase, only for OTHER")),
        reversed=(bool, ...),
        qualifiers=(list[qualifier], ...),  # type: ignore[valid-type]
        quote=(str, ...),
    )
    names = [r.name for r in schema.relations if r.item == "pair"]
    missed = create_model(
        "Missed", __base__=_Missed, relation=(_literal([*names, OTHER]), ...)
    )
    fields: dict[str, Any] = {
        "pairs": (list[answer], ...),  # type: ignore[valid-type]
        "missed": (list[missed], ...),  # type: ignore[valid-type]
    }
    if risk_codes is not None:
        risk = create_model("Risk", __base__=_Risk, code=(_literal(risk_codes), ...))
        fields["risks"] = (list[risk], ...)  # type: ignore[valid-type]
    model: type[BaseModel] = create_model("Extraction", **fields)
    return model


def _draft(schema: Layer2Schema, pair: Pair, answer: Any) -> ClaimDraft:
    if answer.relation == NONE:
        return ClaimDraft(pair_id=pair.pair_id, verdict="none", llm_called=True)
    if answer.relation == OTHER:
        return ClaimDraft(
            pair_id=pair.pair_id,
            verdict="other",
            other_phrase=answer.other_phrase.strip() or None,
            quote=answer.quote or None,
            llm_called=True,
        )
    relation = schema.relation(answer.relation)
    qualifiers = {
        q.key: q.value.strip()
        for q in answer.qualifiers
        if q.key in relation.qualifiers and q.value.strip()
    }
    return ClaimDraft(
        pair_id=pair.pair_id,
        verdict="relation",
        relation=relation.name,
        quote=answer.quote,
        qualifiers=qualifiers,
        swapped=bool(answer.reversed) and not relation.symmetric,
        llm_called=True,
    )


def _call(
    chat: ChatModel,
    schema: Layer2Schema,
    unit: TextUnit,
    pairs: Sequence[Pair],
    risk: tuple[Pair, Mapping[str, str]] | None,
) -> tuple[list[ClaimDraft], list[MissedPair]]:
    text_item, codes = risk if risk is not None else (None, None)
    lines = [_pair_line(i, pair, unit.text) for i, pair in enumerate(pairs, 1)]
    if text_item is not None:
        lines.append("(risk item: answer in `risks`)")
    reply, _ = generate_structured(
        chat,
        [
            Message.user(
                USER_PROMPT.format(text=unit.text, pairs="\n".join(lines) or "(none)")
            )
        ],
        _output_model(schema, pairs, list(codes) if codes is not None else None),
        ChatOptions(
            system=system_prompt(
                schema, unit, codes, {name for p in pairs for name in p.allowed}
            )
        ),
    )
    output: Any = reply
    answers: dict[int, Any] = {}
    for answer in output.pairs:
        answers.setdefault(answer.index, answer)
    drafts = [
        _draft(schema, pair, answers[i])
        if i in answers
        else ClaimDraft(
            pair_id=pair.pair_id,
            verdict="rejected",
            llm_called=True,
            reject_reason=NO_ANSWER,
        )
        for i, pair in enumerate(pairs, 1)
    ]
    if text_item is not None:
        drafts += _risk_drafts(text_item, output.risks)
    missed = [
        MissedPair(m.subject, m.relation, m.object, m.quote) for m in output.missed
    ]
    return drafts, missed


def _risk_drafts(item: Pair, risks: Sequence[Any]) -> list[ClaimDraft]:
    relation = item.allowed[0] if item.allowed else "EXPOSED_TO"
    drafts: dict[str, ClaimDraft] = {}
    for risk in risks:
        drafts.setdefault(
            risk.code,
            ClaimDraft(
                pair_id=item.pair_id,
                verdict="relation",
                relation=relation,
                quote=risk.quote,
                risk_codes=(risk.code,),
                llm_called=True,
            ),
        )
    if not drafts:
        return [ClaimDraft(pair_id=item.pair_id, verdict="none", llm_called=True)]
    return list(drafts.values())


def extract(
    chat: ChatModel,
    schema: Layer2Schema,
    unit: TextUnit,
    pairs: Sequence[Pair],
    *,
    risk_codes: Mapping[str, str],
) -> tuple[list[ClaimDraft], list[MissedPair]]:
    """Drafts for every pair of one unit (in input order, text items last;
    one draft per risk code) and the deduplicated `missed` pairs.

    `risk_codes` maps taxonomy code -> one-line definition; it must be
    non-empty when a text item is passed. LLM errors propagate.
    """

    mention_pairs = [p for p in pairs if p.item == "pair"]
    text_items = [p for p in pairs if p.item == "text"]
    if text_items and not risk_codes:
        raise ValueError("text items need risk codes")
    if len(text_items) > 1:
        raise ValueError("at most one text item per unit")
    text_item = text_items[0] if text_items else None
    batches: list[tuple[Pair, ...]] = list(
        batched(mention_pairs, MAX_PAIRS_PER_CALL, strict=False)
    ) or [()]
    listed = {
        frozenset((p.subject.text.lower(), p.object.text.lower()))
        for p in mention_pairs
        if p.object is not None
    }
    drafts: list[ClaimDraft] = []
    missed: dict[tuple[str, str, str], MissedPair] = {}
    for number, batch in enumerate(batches):
        item = text_item if number == 0 else None
        if not batch and item is None:
            continue
        risk = (item, risk_codes) if item is not None else None
        batch_drafts, batch_missed = _call(chat, schema, unit, batch, risk)
        drafts += batch_drafts
        for found in batch_missed:
            # Another batch's pair is not missed by the mention step.
            if frozenset((found.subject.lower(), found.object.lower())) in listed:
                continue
            key = (found.subject.lower(), found.relation, found.object.lower())
            missed.setdefault(key, found)
    # Text-item drafts go last whatever the batching.
    drafts.sort(key=lambda d: text_item is not None and d.pair_id == text_item.pair_id)
    return drafts, list(missed.values())
