from __future__ import annotations

import json
import random
import threading
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import httpx2
import openai
import pytest

from src.data_pipeline.contracts.graph_rag.layer2 import Mention
from src.data_pipeline.pipelines.graph_rag import layer2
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
from tests.llm_support import FakeChat, KeyedChat, reply

SCHEMA = load_schema()
FILER = "0000000001"
TEXT = "Sales to Apple Inc. accounted for 18% of our revenue in fiscal 2024."
SIGNATURE = "/s/ Jane Roe\nJane Roe\nChief Executive Officer and Director\n"
GAZETTEER = Gazetteer(
    [GazetteerEntry("Apple Inc.", "cik:0000320193", "Company", one_word=False)]
)


def _unit(text: str, topic: str, cik: str = FILER) -> TextUnit:
    return TextUnit(
        cik=cik,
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


def _answers(
    unit: TextUnit,
    mentions: dict[str, list[Mention]],
    share: str = "18%",
    missed: Sequence[dict[str, str]] = (),
) -> str:
    pairs = candidate_pairs(unit, mentions[f"{unit.cik}:{unit.text_sha256}"], SCHEMA)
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
        "quote": f"Sales to Apple Inc. accounted for {share} of our revenue",
        "qualifiers": [{"key": "revenue_share", "value": share}],
    }
    return json.dumps({"pairs": answers, "missed": list(missed)})


def test_mention_cache_reads_a_unit_from_one_shard(tmp_path: Path) -> None:
    unit = _unit(TEXT, "business")
    cache = MentionCache(tmp_path / "w")
    first = unit_mentions([unit], GAZETTEER, None, cache)
    assert first[f"{unit.cik}:{unit.text_sha256}"]
    # A stop after the shard but before done.txt: the rerun writes it again.
    cache.done_path.write_text("", encoding="utf-8")
    again = unit_mentions([unit], GAZETTEER, None, cache)
    assert len(list(cache.dir.glob("part-*.parquet"))) == 2 and again == first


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
    """A provider that rejects every call with one HTTP status (None: timeout)."""

    provider, model = "fake", "fake-model"

    def __init__(self, status: int | None) -> None:
        self.status, self.calls = status, 0

    def generate(
        self, messages: Sequence[Message], options: ChatOptions | None = None
    ) -> ChatResult:
        self.calls += 1
        if self.status is None:
            request = httpx2.Request("POST", "http://slow/v1/chat/completions")
            raise LLMProviderError("timed out", None) from openai.APITimeoutError(
                request
            )
        raise LLMProviderError(f"HTTP {self.status}", self.status)


@pytest.mark.parametrize(
    ("status", "calls", "failed"), [(429, 1, 0), (413, 2, 2), (None, 2, 2)]
)
def test_quota_stops_and_too_large_skips(
    tmp_path: Path, status: int | None, calls: int, failed: int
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


def _many_units() -> list[TextUnit]:
    """Units of two filers, each naming a distinct revenue share."""

    return [
        _unit(
            f"Sales to Apple Inc. accounted for {n}% of our revenue in fiscal 2024.",
            "business",
            cik,
        )
        for n, cik in enumerate([FILER, "0000000002"] * 4, start=10)
    ]


def _keyed_chat(
    units: Sequence[TextUnit], mentions: dict[str, list[Mention]]
) -> KeyedChat:
    """Answers by the share in the prompt after a random delay, so workers
    finish out of order."""

    answers = {}
    for n, unit in enumerate(units, start=10):
        missed = [
            {"subject": f"Maker {n}", "relation": "CUSTOMER_OF", "object": "Buyer"}
            | {"quote": f"Maker {n} sells to Buyer"}
        ]
        answers[f"{n}%"] = _answers(unit, mentions, f"{n}%", missed)
    jitter = random.Random(3)
    lock = threading.Lock()

    def answer(prompt: str) -> ChatResult:
        with lock:
            delay = jitter.random() / 50
        time.sleep(delay)
        share = next(key for key in answers if f" {key} " in prompt)
        return reply(answers[share])

    return KeyedChat(answer)


def test_workers_give_the_same_claims_and_missed_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(layer2, "UNITS_PER_COMMIT", 3)
    units = _many_units()
    signature = _unit(SIGNATURE, "signatures")
    outputs = []
    for workers in (1, 4):
        work = tmp_path / f"w{workers}"
        mentions = unit_mentions(units, GAZETTEER, None, MentionCache(work))
        run = Run(
            tmp_path / f"gold{workers}",
            work,
            SCHEMA,
            "v1",
            extract=_keyed_chat(units, mentions),
        )
        counts = extract_claims(units, [signature], mentions, run, workers=workers)
        assert counts.units == len(units) + 1 and counts.missed == len(units)
        claims = stored_tables(tmp_path / f"gold{workers}")["claims"]
        missed = (work / "missed_pairs.jsonl").read_text(encoding="utf-8")
        outputs.append((counts, claims, missed))
    (one, claims_one, missed_one), (four, claims_four, missed_four) = outputs
    assert one == four
    assert claims_one == claims_four
    assert {c["object_entity_id"] for c in claims_one} >= {f"cik:{FILER}"}
    assert missed_one == missed_four and missed_one.count("\n") == len(units)


class _QuotaAfter:
    """Answers `allowed` calls, then every call fails with HTTP 429."""

    provider, model = "fake", "fake-model"

    def __init__(self, inner: KeyedChat, allowed: int) -> None:
        self.inner, self.allowed = inner, allowed
        self.lock = threading.Lock()

    def generate(
        self, messages: Sequence[Message], options: ChatOptions | None = None
    ) -> ChatResult:
        with self.lock:
            self.allowed -= 1
            refused = self.allowed < 0
        if refused:
            raise LLMProviderError("HTTP 429", 429)
        return self.inner.generate(messages, options)


@pytest.mark.parametrize("workers", [1, 3])
def test_quota_stop_loses_and_repeats_no_unit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    monkeypatch.setattr(layer2, "UNITS_PER_COMMIT", 2)
    units = _many_units()
    mentions = unit_mentions(units, GAZETTEER, None, MentionCache(tmp_path / "w"))
    keyed = _keyed_chat(units, mentions)
    gold = tmp_path / "gold"
    first = Run(gold, tmp_path / "w", SCHEMA, "v1", extract=_QuotaAfter(keyed, 3))
    stopped = extract_claims(units, [], mentions, first, workers=workers)
    assert stopped.stopped and 0 < stopped.units < len(units)
    done = {c["text_sha256"] for c in stored_tables(gold)["claims"]}
    assert len(done) == stopped.units

    rest = Run(gold, tmp_path / "w", SCHEMA, "v1", extract=keyed)
    resumed = extract_claims(units, [], mentions, rest, workers=workers)
    assert resumed.units_skipped == stopped.units
    assert stopped.units + resumed.units == len(units)
    claims = stored_tables(gold)["claims"]
    assert len({c["claim_id"] for c in claims}) == len(claims)
    assert {c["text_sha256"] for c in claims} == {u.text_sha256 for u in units}
