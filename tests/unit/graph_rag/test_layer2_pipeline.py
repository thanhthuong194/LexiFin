from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest

from src.data_pipeline.contracts.graph_rag.layer2 import Mention
from src.data_pipeline.pipelines.graph_rag.layer2 import (
    ExtractorVersionMismatch,
    MentionCache,
    Run,
    extract_claims,
    is_noise,
    rebuild_graph,
    stored_tables,
    unit_mentions,
)
from src.data_pipeline.quality.graph_rag.layer2_audit import (
    audit_layer2,
    coverage_markdown,
)
from src.data_pipeline.transforms.graph_rag.gazetteer import Gazetteer, GazetteerEntry
from src.data_pipeline.transforms.graph_rag.inputs import TextUnit, text_sha256
from src.data_pipeline.transforms.graph_rag.pairs import candidate_pairs
from src.data_pipeline.transforms.graph_rag.schema import load_schema
from src.llm import ChatOptions, ChatResult, LLMProviderError, Message
from tests.llm_support import FakeChat, reply

SCHEMA = load_schema()
FILER = "0000000001"
TEXT = "Sales to Apple Inc. accounted for 18% of our revenue in fiscal 2024."
SIGNATURE = "/s/ Jane Roe\nJane Roe\nChief Executive Officer and Director\n"
GAZETTEER = Gazetteer(
    [GazetteerEntry("Apple Inc.", "cik:0000320193", "Company", one_word=False)]
)


def _unit(text: str, topic: str) -> TextUnit:
    return TextUnit(
        cik=FILER,
        text_sha256=text_sha256(text),
        text=text,
        company_name="Acme Corp",
        form="10-K",
        filing_date=date(2025, 2, 1),
        fiscal_year=2024,
        fiscal_period="FY",
        section_topic=topic,
        section_title=topic,
        chunk_ids=[] if topic == "signatures" else ["chunk-1"],
        filing_ids=["filing-1"],
    )


def _answers(unit: TextUnit, mentions: dict[str, list[Mention]]) -> str:
    pairs = candidate_pairs(unit, mentions[f"{FILER}:{unit.text_sha256}"], SCHEMA)
    apple = next(i for i, p in enumerate(pairs, 1) if "Apple" in str(p))
    answers = [
        {
            "index": i,
            "relation": "none",
            "other_phrase": "",
            "reversed": False,
            "qualifiers": [],
            "quote": "",
        }
        for i in range(1, len(pairs) + 1)
    ]
    answers[apple - 1] |= {
        "relation": "CUSTOMER_OF",
        "reversed": pairs[apple - 1].subject.text != "Apple Inc.",
        "quote": "Sales to Apple Inc. accounted for 18% of our revenue",
        "qualifiers": [{"key": "revenue_share", "value": "18%"}],
    }
    return json.dumps({"pairs": answers, "missed": []})


def test_run_writes_claims_edges_and_resumes(tmp_path: Path) -> None:
    unit = _unit(TEXT, "business")
    signature = _unit(SIGNATURE, "signatures")
    mentions = unit_mentions([unit], GAZETTEER, None, MentionCache(tmp_path / "w"))
    chat = FakeChat([reply(_answers(unit, mentions))])
    run = Run(tmp_path / "gold", tmp_path / "w", SCHEMA, "v1", extract=chat)
    counts = extract_claims([unit], [signature], mentions, run)
    assert counts.units == 2 and len(chat.calls) == 1

    tables = rebuild_graph(tmp_path / "gold", SCHEMA)
    edges = {(e["subject_id"], e["relation"], e["object_id"]) for e in tables["edges"]}
    assert ("cik:0000320193", "CUSTOMER_OF", f"cik:{FILER}") in edges
    assert {e[1] for e in edges} >= {"OFFICER_OF", "DIRECTOR_OF"}
    # Signature claims name the filer implicitly: no blank name or alias.
    assert all(e["name"] for e in tables["entities"])
    assert all(a["alias"].lower() not in {"", "our"} for a in tables["entity_aliases"])
    texts = {u.text_sha256: u.text for u in (unit, signature)}
    stored = stored_tables(tmp_path / "gold")
    report = audit_layer2(stored, SCHEMA, texts.get)
    coverage = coverage_markdown(stored["claims"])
    assert report.status != "FAIL", report.checks
    assert "CUSTOMER_OF" in coverage

    again = extract_claims([unit], [signature], mentions, run)
    assert again.units == 0 and again.units_skipped == 2

    with pytest.raises(ExtractorVersionMismatch):
        run.version = "v2"
        extract_claims([unit], [], mentions, run)


class _Refusing:
    """A provider that rejects every call with one HTTP status."""

    provider, model = "fake", "fake-model"

    def __init__(self, status: int) -> None:
        self.status, self.calls = status, 0

    def generate(
        self, messages: Sequence[Message], options: ChatOptions | None = None
    ) -> ChatResult:
        self.calls += 1
        raise LLMProviderError(f"HTTP {self.status}", self.status)


@pytest.mark.parametrize(("status", "calls", "failed"), [(429, 1, 0), (413, 2, 2)])
def test_quota_stops_and_too_large_skips(
    tmp_path: Path, status: int, calls: int, failed: int
) -> None:
    units = [_unit(TEXT, "business"), _unit(TEXT + " Again.", "business")]
    mentions = unit_mentions(units, GAZETTEER, None, MentionCache(tmp_path / "w"))
    chat = _Refusing(status)
    signature = _unit(SIGNATURE, "signatures")
    run = Run(tmp_path / "gold", tmp_path / "w", SCHEMA, "v1", extract=chat)
    counts = extract_claims(units, [signature], mentions, run)
    assert chat.calls == calls and counts.units_failed == failed
    assert bool(counts.stopped) == (status == 429)
    # The signature unit (no LLM) is kept; failed units stay for the next run.
    assert counts.units == 1 and stored_tables(tmp_path / "gold")["claims"]


def test_mention_cache_skips_done_units(tmp_path: Path) -> None:
    unit = _unit(TEXT, "business")
    cache = MentionCache(tmp_path)
    first = unit_mentions([unit], GAZETTEER, None, cache)
    assert cache.done() == {f"{FILER}:{unit.text_sha256}"}
    empty = Gazetteer([])
    assert unit_mentions([unit], empty, None, cache) == first


def test_noise_filter_drops_titles_and_plural_words() -> None:
    common = {"chief", "executive", "officer", "customers", "office"}

    def ner(text: str, node_type: str = "Person") -> Mention:
        return Mention(FILER, "s", 0, len(text), text, node_type, "ner", 0.9, 0)

    assert is_noise(ner("Chief Executive Officer"), common)
    assert is_noise(ner("Customers", "Company"), common)
    assert is_noise(ner("Board of Directors", "Company"), common)
    assert not is_noise(ner("Amy Hood"), common)
    assert not is_noise(ner("Office", "Product"), common)
