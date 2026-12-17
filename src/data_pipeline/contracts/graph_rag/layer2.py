"""Layer-2 records and Gold schemas (docs/plans/graphrag_layer2_spec.md §4–5).

Mentions and pairs are scratch Parquet under the run's work dir; claims,
entities, aliases and edges are Gold `graph_rag.*` tables. Entity IDs reuse
layer 1 where one exists: `cik:<10 digits>` for SEC registrants, layer-1
`member_id` for members, `geo:<vocabulary>:<code>` for places; layer 2
creates `ent:<type>:<normalized name>` for the rest (step 6).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pyarrow as pa

from src.data_pipeline.contracts.graph_rag.layer1 import _field

MentionSource = Literal["gazetteer", "ner", "filer"]
Verdict = Literal["relation", "other", "none", "rejected"]


@dataclass(frozen=True)
class Mention:
    """A span of a text unit naming an entity (spec step 1)."""

    cik: str  # filer of the text unit
    text_sha256: str
    start: int  # character offsets in the unit text, end exclusive
    end: int
    text: str
    node_type: str  # a schema node type
    source: MentionSource
    score: float  # 1.0 for gazetteer and filer mentions
    sentence: int  # index of the sentence holding `start`
    entity_id: str | None = None  # set when the gazetteer links it

    @property
    def mention_id(self) -> str:
        # The filer is part of it: boilerplate text repeats across filers.
        return f"{self.cik}:{self.text_sha256[:16]}:{self.start}:{self.end}"


@dataclass(frozen=True)
class Pair:
    """A candidate item to classify (spec step 3).

    `item="pair"`: two mentions and the relations their types admit.
    `item="text"`: the whole unit (EXPOSED_TO), with no object mention.
    """

    cik: str
    text_sha256: str
    item: Literal["pair", "text"]
    subject: Mention
    object: Mention | None
    allowed: tuple[str, ...]
    window: tuple[int, int]  # character span of the sentences shown with it

    @property
    def pair_id(self) -> str:
        if self.object is None:
            return f"{self.subject.mention_id}:text"
        return f"{self.subject.mention_id}>{self.object.mention_id}"


@dataclass
class ClaimDraft:
    """The verdict on one pair before validation and verify (spec steps 4–5).

    `relation` runs from subject to object as stored here: when the model
    says the relation reads the other way, the extractor swaps them.
    """

    pair_id: str
    verdict: Verdict
    relation: str | None = None
    other_phrase: str | None = None
    quote: str | None = None
    qualifiers: dict[str, str] = field(default_factory=dict)
    risk_codes: tuple[str, ...] = ()  # EXPOSED_TO items only
    swapped: bool = False
    screen_relation: str | None = None
    screen_score: float | None = None
    llm_called: bool = False
    verified: bool | None = None
    verify_reason: str | None = None
    reject_reason: str | None = None


_TEXTS = pa.list_(pa.string())

MENTIONS_SCHEMA = pa.schema(
    [
        _field("cik", pa.string()),
        _field("text_sha256", pa.string()),
        _field("start", pa.int32()),
        _field("end", pa.int32()),
        _field("text", pa.string()),
        _field("node_type", pa.string()),
        _field("source", pa.string()),
        _field("score", pa.float32()),
        _field("sentence", pa.int32()),
        _field("entity_id", pa.string(), nullable=True),
    ]
)

# One row per verdict: a relation, OTHER, none, or a rejected relation. A
# text item (EXPOSED_TO) has one row per risk code. Incremental by
# (cik, text_sha256); every row carries the extractor version it came from.
CLAIMS_SCHEMA = pa.schema(
    [
        _field("claim_id", pa.string()),  # pair_id, plus ":<risk code>" for text items
        _field("pair_id", pa.string()),
        _field("cik", pa.string()),
        _field("text_sha256", pa.string()),
        _field("item", pa.string()),
        _field("verdict", pa.string()),
        _field("relation", pa.string(), nullable=True),
        _field("other_phrase", pa.string(), nullable=True),
        _field("subject_text", pa.string()),
        _field("subject_type", pa.string()),
        _field("subject_entity_id", pa.string(), nullable=True),
        _field("object_text", pa.string(), nullable=True),
        _field("object_type", pa.string(), nullable=True),
        _field("object_entity_id", pa.string(), nullable=True),
        _field("quote", pa.string(), nullable=True),
        _field("qualifiers_json", pa.string()),
        _field("screen_relation", pa.string(), nullable=True),
        _field("screen_score", pa.float32(), nullable=True),
        _field("llm_called", pa.bool_()),
        _field("verified", pa.bool_(), nullable=True),
        _field("verify_reason", pa.string(), nullable=True),
        _field("reject_reason", pa.string(), nullable=True),
        _field("chunk_ids", _TEXTS),
        _field("filing_ids", _TEXTS),
        _field("filing_date", pa.date32()),
        _field("fiscal_year", pa.int32(), nullable=True),
        _field("fiscal_period", pa.string(), nullable=True),
        _field("section_topic", pa.string()),
        _field("extractor_version", pa.string()),
    ]
)

ENTITIES_SCHEMA = pa.schema(
    [
        _field("entity_id", pa.string()),
        _field("node_type", pa.string()),
        _field("name", pa.string()),
        _field("cik", pa.string(), nullable=True),
    ]
)

ENTITY_ALIASES_SCHEMA = pa.schema(
    [
        _field("entity_id", pa.string()),
        _field("alias", pa.string()),
    ]
)

EDGES_SCHEMA = pa.schema(
    [
        _field("subject_id", pa.string()),
        _field("relation", pa.string()),
        _field("object_id", pa.string()),
        _field("first_seen", pa.date32()),
        _field("last_seen", pa.date32()),
        _field("filings", pa.int32()),
        _field("texts", pa.int32()),
        _field("confidence", pa.float32()),
        _field("best_claim_id", pa.string()),
        # Null for signature-page claims (signatures are not RAG chunks).
        _field("best_chunk_id", pa.string(), nullable=True),
        _field("qualifiers_json", pa.string()),
    ]
)
