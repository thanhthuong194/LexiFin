"""Layer-2 candidate pairs of one text unit (spec step 3).

- (filer, mention): every non-filer mention whose type some relation admits
  with a Company; the filer side is the nearest filer mention within the
  window, else the implicit filer (an empty mention at offset 0: 10-K prose
  states most relations without naming the filer).
- (mention, mention): two non-filer mentions at most
  `schema.pair_window_sentences` sentences apart.
- One pair per entity pair per unit (the closest occurrence); entities are
  their gazetteer ID, else (type, lowercase text). Mentions in a list (more
  than `LIST_SIZE` of one type in a sentence) do not pair with each other.
- Pairs with a Segment need a keyword of an allowed relation (acquisition,
  divestiture) in their window.
- Orientation: the side the schema admits as subject; when both ways are
  admitted, the filer, else the earlier mention, with the relations of both
  directions (the extractor may swap). Symmetric pairs come once.
- A text item (EXPOSED_TO) for risk-factor and cybersecurity units.
- Signature pages: `signature_claims` parses `/s/ Name` + title records into
  OFFICER_OF / DIRECTOR_OF claims without an LLM.
"""

from __future__ import annotations

import bisect
import re
from collections import Counter
from dataclasses import dataclass

from src.data_pipeline.contracts.graph_rag.layer2 import ClaimDraft, Mention, Pair
from src.data_pipeline.transforms.graph_rag.gazetteer import cik_id
from src.data_pipeline.transforms.graph_rag.inputs import TextUnit
from src.data_pipeline.transforms.graph_rag.mentions import sentence_starts
from src.data_pipeline.transforms.graph_rag.schema import Layer2Schema

TEXT_ITEM_TOPICS = frozenset({"risk_factors", "cybersecurity"})
FILER_TYPE = "Company"
# More mentions of one type in a sentence form a list: they pair with the
# filer and other types, not with each other (n^2 pairs, mostly `none`).
LIST_SIZE = 3
KEYWORD_GATED_TYPES = frozenset({"Segment"})


def implicit_filer(unit: TextUnit) -> Mention:
    """The filer when the text does not name it: an empty span at 0."""

    return Mention(
        cik=unit.cik,
        text_sha256=unit.text_sha256,
        start=0,
        end=0,
        text="",
        node_type=FILER_TYPE,
        source="filer",
        score=1.0,
        sentence=0,
        entity_id=cik_id(unit.cik),
    )


def _entity_key(mention: Mention) -> tuple[str, ...]:
    if mention.entity_id is not None:
        return (mention.entity_id,)
    return (mention.node_type, mention.text.casefold())


def _orient(
    first: Mention, second: Mention, schema: Layer2Schema
) -> tuple[Mention, Mention, tuple[str, ...]] | None:
    forward = schema.allowed(first.node_type, second.node_type)
    backward = schema.allowed(second.node_type, first.node_type)
    if not forward and not backward:
        return None
    if not backward:
        return first, second, forward
    if not forward:
        return second, first, backward
    return first, second, tuple(dict.fromkeys(forward + backward))


@dataclass
class _Candidate:
    distance: tuple[int, int]
    subject: Mention
    object: Mention
    allowed: tuple[str, ...]


def _closest(
    unit: TextUnit, mentions: list[Mention], schema: Layer2Schema
) -> list[_Candidate]:
    """The closest admissible occurrence of each entity pair."""

    width = schema.pair_window_sentences
    filer_id = cik_id(unit.cik)
    filers = [m for m in mentions if m.entity_id == filer_id]
    others = sorted(
        (m for m in mentions if m.entity_id != filer_id), key=lambda m: m.start
    )
    best: dict[frozenset[tuple[str, ...]], _Candidate] = {}

    def offer(a: Mention, b: Mention) -> None:
        oriented = _orient(a, b, schema)
        if oriented is None:
            return
        key = frozenset({_entity_key(a), _entity_key(b)})
        distance = (abs(a.sentence - b.sentence), abs(a.start - b.start))
        if not a.text:
            distance = (width + 1, 0)  # a named filer nearby is better
        held = best.get(key)
        if held is None or distance < held.distance:
            best[key] = _Candidate(distance, *oriented)

    implicit = implicit_filer(unit)
    for mention in others:
        near = [f for f in filers if abs(f.sentence - mention.sentence) <= width]
        offer(
            min(
                near,
                key=lambda f: (
                    abs(f.sentence - mention.sentence),
                    abs(f.start - mention.start),
                ),
                default=implicit,
            ),
            mention,
        )
    listed = _listed(others)
    for i, first in enumerate(others):
        for second in others[i + 1 :]:
            if second.sentence - first.sentence > width:
                break
            same_list = (
                first.node_type == second.node_type
                and {
                    first.mention_id,
                    second.mention_id,
                }
                <= listed
            )
            if not same_list and _entity_key(first) != _entity_key(second):
                offer(first, second)
    return list(best.values())


def _listed(mentions: list[Mention]) -> set[str]:
    """Mentions in a list: a sentence naming more than `LIST_SIZE` entities
    of one type (`competitors include A, B, C and D`)."""

    counts = Counter((m.sentence, m.node_type) for m in mentions)
    return {
        m.mention_id for m in mentions if counts[m.sentence, m.node_type] > LIST_SIZE
    }


def _keyword_gate(schema: Layer2Schema) -> dict[str, re.Pattern[str]]:
    return {
        r.name: re.compile("|".join(f"(?:{k})" for k in r.keywords), re.IGNORECASE)
        for r in schema.relations
        if r.keywords
    }


def _gated_out(pair: Pair, text: str, gates: dict[str, re.Pattern[str]]) -> bool:
    """A pair with a gated type (Segment) needs some allowed relation's
    keyword in its window: the filer's own segments are named everywhere."""

    types = {pair.subject.node_type, pair.object.node_type if pair.object else ""}
    if not types & KEYWORD_GATED_TYPES:
        return False
    window = text[pair.window[0] : pair.window[1]]
    return not any(r in gates and gates[r].search(window) for r in pair.allowed)


def candidate_pairs(
    unit: TextUnit, mentions: list[Mention], schema: Layer2Schema
) -> list[Pair]:
    """Pairs of one unit in text order of their first named mention, then its
    text item if any."""

    starts = sentence_starts(unit.text)
    width = schema.pair_window_sentences
    pairs = [
        Pair(
            cik=unit.cik,
            text_sha256=unit.text_sha256,
            item="pair",
            subject=c.subject,
            object=c.object,
            allowed=c.allowed,
            window=_window(unit.text, starts, c.subject, c.object, width),
        )
        for c in _closest(unit, mentions, schema)
    ]
    gates = _keyword_gate(schema)
    pairs = [p for p in pairs if not _gated_out(p, unit.text, gates)]
    pairs.sort(key=lambda p: (min(_anchor(p.subject), _anchor(p.object)), p.pair_id))
    text_relations = tuple(r.name for r in schema.relations if r.item == "text")
    if unit.section_topic in TEXT_ITEM_TOPICS and text_relations:
        pairs.append(
            Pair(
                cik=unit.cik,
                text_sha256=unit.text_sha256,
                item="text",
                subject=implicit_filer(unit),
                object=None,
                allowed=text_relations,
                window=(0, len(unit.text)),
            )
        )
    return pairs


def _anchor(mention: Mention | None) -> int:
    if mention is None or mention.text == "":
        return 1 << 62
    return mention.start


def _window(
    text: str, starts: list[int], a: Mention, b: Mention | None, width: int
) -> tuple[int, int]:
    """Sentences hi - width .. lo + width of the pair's (named) mentions."""

    mentions = [m for m in (a, b) if m is not None and m.text]
    low = min(m.sentence for m in mentions)
    high = max(m.sentence for m in mentions)
    first = max(0, high - width)
    last = min(len(starts) - 1, low + width)
    end = starts[last + 1] if last + 1 < len(starts) else len(text)
    # A name the sentence splitter cut ("J.K. Simmons") stays whole.
    return min(starts[first], *(m.start for m in mentions)), max(
        end, *(m.end for m in mentions)
    )


# Signature pages.

_SIGNED = re.compile(r"^\W*/s/\s*(?P<name>.+?)\s*$", re.IGNORECASE | re.MULTILINE)
# Board seats only: "Senior Director of Corporate Accounting" is an employee.
_DIRECTOR = re.compile(
    r"\b(?<!Senior )(?<!Managing )(?<!Associate )Director\b(?!\s+of\b)"
    r"|\bChair(man|woman|person)?\b",
    re.IGNORECASE,
)
_OFFICER = re.compile(
    r"\b(Officer|President|Controller|Secretary|Treasurer|Counsel|Executive|"
    r"Principal|CEO|CFO|COO)\b",
    re.IGNORECASE,
)
_NOT_PERSON = re.compile(
    r"\d|\b(LLP|LLC|Inc|Corp|Corporation|Company|Ltd|plc|Attorney)\b", re.IGNORECASE
)
_PAREN = re.compile(r"\s*\([^)]*\)")
_LINE = re.compile(r"[^\n]+")
_MAX_NAME_WORDS = 6


@dataclass(frozen=True)
class _Signer:
    name_start: int
    name_end: int
    printed: tuple[int, int] | None  # the typed name line under the signature
    title_start: int
    title_end: int
    record_start: int


def _signers(text: str) -> list[_Signer]:
    signed = list(_SIGNED.finditer(text))
    signers = []
    for i, match in enumerate(signed):
        name = match.group("name")
        if _NOT_PERSON.search(name) or len(name.split()) > _MAX_NAME_WORDS:
            continue
        stop = signed[i + 1].start() if i + 1 < len(signed) else len(text)
        printed = title = None
        for line in _LINE.finditer(text, match.end(), stop):
            stripped = line.group().strip()
            if not stripped:
                continue
            offset = line.start() + line.group().index(stripped)
            if printed is None and stripped.casefold() == name.casefold():
                printed = (offset, offset + len(stripped))
            elif title is None and (
                _DIRECTOR.search(stripped) or _OFFICER.search(stripped)
            ):
                title = (offset, offset + len(stripped))
        if title is None:
            continue
        signers.append(
            _Signer(
                match.start("name"),
                match.end("name"),
                printed,
                title[0],
                title[1],
                match.start(),
            )
        )
    return signers


def signature_claims(unit: TextUnit) -> list[tuple[Pair, ClaimDraft]]:
    """OFFICER_OF / DIRECTOR_OF claims of each `/s/ Name` record with a
    title line: the quote runs from the signature line to the end of the
    title (or the printed name, whichever is later).

    A chair or director title gives DIRECTOR_OF; an officer title gives
    OFFICER_OF with `title` = the title line without parentheticals. One
    signer holding both gives two pairs: DIRECTOR_OF on the signed name,
    OFFICER_OF on the printed name line (or the whole `/s/` line when the
    record has none), so pair IDs stay distinct.
    """

    text = unit.text
    starts = sentence_starts(text)
    filer = implicit_filer(unit)
    claims: list[tuple[Pair, ClaimDraft]] = []
    for signer in _signers(text):
        title = text[signer.title_start : signer.title_end]
        roles = []
        if _DIRECTOR.search(title):
            roles.append("DIRECTOR_OF")
        if _OFFICER.search(_DIRECTOR.sub("", title)) or (
            not roles and _OFFICER.search(title)
        ):
            roles.append("OFFICER_OF")
        end = max(signer.title_end, signer.printed[1] if signer.printed else 0)
        quote = text[signer.record_start : end]
        for role in roles:
            span = (signer.name_start, signer.name_end)
            if role == "OFFICER_OF" and len(roles) > 1:
                span = signer.printed or (signer.record_start, signer.name_end)
            person = Mention(
                cik=unit.cik,
                text_sha256=unit.text_sha256,
                start=span[0],
                end=span[1],
                text=text[span[0] : span[1]],
                node_type="Person",
                source="ner",
                score=1.0,
                sentence=bisect.bisect_right(starts, span[0]) - 1,
            )
            pair = Pair(
                cik=unit.cik,
                text_sha256=unit.text_sha256,
                item="pair",
                subject=person,
                object=filer,
                allowed=(role,),
                window=(signer.record_start, end),
            )
            qualifiers = {}
            if role == "OFFICER_OF":
                qualifiers["title"] = _PAREN.sub("", title).strip(" ,")
            draft = ClaimDraft(
                pair_id=pair.pair_id,
                verdict="relation",
                relation=role,
                quote=quote,
                qualifiers=qualifiers,
                llm_called=False,
            )
            claims.append((pair, draft))
    return claims
