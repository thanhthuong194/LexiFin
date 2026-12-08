"""Layer-2 mentions of one text unit (spec step 1): gazetteer, NER, filer.

The gazetteer wins over NER on overlap. The filer is found by rule: `we`,
`our`, `us`, `the Company`/`the Registrant`, and its own names (gazetteer hits
of its CIK or its header name), all with source `filer` and its CIK ID.
"""

from __future__ import annotations

import bisect
import importlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Protocol

from src.data_pipeline.contracts.graph_rag.layer2 import Mention, MentionSource
from src.data_pipeline.transforms.graph_rag.gazetteer import (
    Gazetteer,
    GazetteerEntry,
    cik_id,
)
from src.data_pipeline.transforms.graph_rag.inputs import TextUnit
from src.data_pipeline.transforms.native_rag.sentences import split_sentences

GLINER_MODEL = "urchade/gliner_large-v2.1"
# Schema node type -> GLiNER label (RiskCategory and Segment are not NER).
NER_LABELS = {
    "Company": "organization",
    "Person": "person",
    "Product": "product",
    "Geography": "location",
    "Agreement": "agreement",
    "LegalCase": "legal case",
}
# `US` (United States) and `Us` are left out on purpose.
_FILER = re.compile(
    r"\b(?:[Ww]e|[Oo]urs?|us|[Oo]urselves|[Tt]he (?:Company|Registrant))\b"
)


@dataclass(frozen=True)
class NerSpan:
    start: int
    end: int
    node_type: str
    score: float


class NerModel(Protocol):
    def predict(self, texts: Sequence[str]) -> list[list[NerSpan]]:
        """Spans per text, character offsets into that text."""
        ...


class GlinerNer:
    """GLiNER on CPU or GPU; `gliner` (and `torch`) are imported on first use.

    Texts are cut at sentence ends into segments of at most `max_words`
    words (GLiNER truncates past ~384), predicted in batches.
    """

    def __init__(
        self,
        node_types: Iterable[str] = NER_LABELS,
        *,
        threshold: float = 0.5,
        model_name: str = GLINER_MODEL,
        batch_size: int = 8,
        max_words: int = 200,
    ) -> None:
        self._labels = {NER_LABELS[t]: t for t in node_types if t in NER_LABELS}
        self._threshold = threshold
        self._model_name = model_name
        self._batch_size = batch_size
        self._max_words = max_words
        self._model: Any = None

    def predict(self, texts: Sequence[str]) -> list[list[NerSpan]]:
        if self._model is None:
            # Optional `graph` extra: imported only when NER runs.
            gliner = importlib.import_module("gliner")
            self._model = gliner.GLiNER.from_pretrained(self._model_name)
        segments = [(i, start, piece) for i, text in enumerate(texts)
                    for start, piece in _segments(text, self._max_words)]  # fmt: skip
        results: list[list[NerSpan]] = [[] for _ in texts]
        if not segments:
            return results
        predictions = self._model.inference(
            [piece for _, _, piece in segments],
            list(self._labels),
            threshold=self._threshold,
            batch_size=self._batch_size,
        )
        for (i, offset, _), found in zip(segments, predictions, strict=True):
            results[i] += [
                NerSpan(
                    offset + e["start"],
                    offset + e["end"],
                    self._labels[e["label"]],
                    float(e["score"]),
                )
                for e in found
            ]
        return results


def _segments(text: str, max_words: int) -> list[tuple[int, str]]:
    """(offset, text) runs of whole sentences of at most `max_words` words
    (a longer sentence is its own segment)."""

    segments: list[tuple[int, str]] = []
    start = position = words = 0
    for sentence in split_sentences(text):
        count = len(sentence.split())
        if words and words + count > max_words:
            segments.append((start, text[start:position]))
            start, words = position, 0
        position += len(sentence)
        words += count
    if position > start and text[start:position].strip():
        segments.append((start, text[start:position]))
    return segments


def sentence_starts(text: str) -> list[int]:
    """Start offset of every sentence (`split_sentences`)."""

    starts, position = [], 0
    for sentence in split_sentences(text):
        starts.append(position)
        position += len(sentence)
    return starts or [0]


@lru_cache(maxsize=1024)
def _filer_names(company_name: str, cik: str) -> Gazetteer:
    return Gazetteer([GazetteerEntry(company_name, cik_id(cik), "Company")])


@dataclass(frozen=True)
class _Spans:
    unit: TextUnit
    starts: list[int]

    def mention(
        self, span: tuple[int, int], node_type: str, source: MentionSource
    ) -> Mention:
        start, end = span
        filer = cik_id(self.unit.cik)
        return Mention(
            cik=self.unit.cik,
            text_sha256=self.unit.text_sha256,
            start=start,
            end=end,
            text=self.unit.text[start:end],
            node_type=node_type,
            source=source,
            score=1.0,
            sentence=bisect.bisect_right(self.starts, start) - 1,
            entity_id=filer if source == "filer" else None,
        )


def find_mentions(
    unit: TextUnit, gazetteer: Gazetteer, ner: NerModel | None = None
) -> list[Mention]:
    """Every mention of the unit in text order, none overlapping: NER spans
    overlapping a gazetteer or filer mention (or a higher-scored NER span),
    or without a capital letter, are dropped."""

    spans = _Spans(unit, sentence_starts(unit.text))
    found = _gazetteer_mentions(spans, gazetteer)
    if ner is not None:
        [predicted] = ner.predict([unit.text])
        kept: list[Mention] = []
        for span in sorted(predicted, key=lambda s: (-s.score, s.start)):
            surface = unit.text[span.start : span.end]
            # No capital letter: a common noun (`tablets`, `gift cards`).
            if not any(c.isupper() for c in surface) or _overlaps(
                span.start, span.end, [*found, *kept]
            ):
                continue
            mention = spans.mention((span.start, span.end), span.node_type, "ner")
            kept.append(replace(mention, score=span.score))
        found += kept
    return sorted(found, key=lambda m: (m.start, m.end))


def _gazetteer_mentions(spans: _Spans, gazetteer: Gazetteer) -> list[Mention]:
    """Gazetteer hits, then the filer's header name and pronouns."""

    unit, filer = spans.unit, cik_id(spans.unit.cik)
    found: list[Mention] = []
    for hit in gazetteer.find(unit.text, unit.cik):
        source: MentionSource = "filer" if hit.entity_id == filer else "gazetteer"
        mention = spans.mention((hit.start, hit.end), hit.node_type, source)
        found.append(replace(mention, entity_id=hit.entity_id))
    filer_spans = [
        (hit.start, hit.end)
        for hit in _filer_names(unit.company_name, unit.cik).find(unit.text)
    ] + [m.span() for m in _FILER.finditer(unit.text)]
    for span in filer_spans:
        if not _overlaps(*span, found):
            found.append(spans.mention(span, "Company", "filer"))
    return found


def _overlaps(start: int, end: int, mentions: Sequence[Mention]) -> bool:
    return any(start < m.end and m.start < end for m in mentions)
