from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest

from src.data_pipeline.pipelines.graph_rag.layer2 import (
    MentionCache,
    Run,
    corpus_common_words,
    extract_claims,
    stored_tables,
    unit_mentions,
)
from src.data_pipeline.quality.graph_rag.layer2_audit import audit_layer2
from src.data_pipeline.transforms.graph_rag.gazetteer import (
    Gazetteer,
    GazetteerEntry,
    common_words,
)
from src.data_pipeline.transforms.graph_rag.inputs import (
    SLICES,
    TextUnit,
    company_names,
    read_filings,
    read_text_units,
    slice_filings,
    text_units,
    unit_keys,
    unit_texts,
)
from src.data_pipeline.transforms.graph_rag.pairs import candidate_pairs
from src.data_pipeline.transforms.graph_rag.schema import load_schema
from src.data_pipeline.transforms.graph_rag.screen import ScreenScore
from tests.native_rag_support import gold_chunk, write_chunks


def _row(chunk: str, filing: str, day: int, **overrides: Any) -> dict[str, Any]:
    row = {
        "chunk_id": chunk,
        "filing_id": filing,
        "cik": "0000000001",
        "company_name": "Acme Corp",
        "form": "10-K",
        "filing_date": date(2025, 1, day),
        "fiscal_year": 2024,
        "fiscal_period": "FY",
        "section_topic": "risk_factors",
        "section_title": "Item 1A. Risk Factors",
        "chunk_kind": "text",
        "text": "We depend on a few suppliers.",
    }
    return row | overrides


def test_repeated_text_is_one_unit_with_every_chunk() -> None:
    rows = [
        _row("q:1", "q", 20, form="10-Q"),
        _row("k:1", "k", 5),
        _row("k:2", "k", 5),
    ]
    [unit] = text_units(rows, load_schema())
    # Context from the earliest filing; every carrier kept for citation.
    assert unit.form == "10-K"
    assert unit.chunk_ids == ["q:1", "k:1", "k:2"]
    assert unit.filing_ids == ["q", "k"]


def test_same_text_of_two_filers_stays_apart() -> None:
    rows = [_row("a:1", "a", 1), _row("b:1", "b", 1, cik="0000000002")]
    assert len(text_units(rows, load_schema())) == 2


def test_filtered_sections_need_a_keyword() -> None:
    rows = [
        _row("n:1", "k", 1, section_topic="financial_statements"),
        _row(
            "n:2",
            "k",
            1,
            section_topic="financial_statements",
            text="Transactions with related parties were $5 million.",
        ),
        _row("t:1", "k", 1, chunk_kind="table"),
        _row("o:1", "k", 1, section_topic="controls"),
    ]
    assert [u.chunk_ids for u in text_units(rows, load_schema())] == [["n:2"]]


# Slices over Gold chunks.
SHARED = "Sales to Apple Inc. accounted for 18% of our revenue."
FILINGS = {  # filing_id -> (cik, form, filing_date, texts)
    "k23": ("0000000001", "10-K", date(2023, 2, 1), [SHARED, "Old risk at Apple Inc."]),
    "k24": ("0000000001", "10-K", date(2024, 2, 1), [SHARED, "New risk."]),
    "q24": ("0000000001", "10-Q", date(2024, 5, 1), [SHARED, "Quarter risk."]),
    "e22": ("0000000001", "8-K", date(2022, 1, 3), ["Old event."]),
    "e24": ("0000000001", "8-K", date(2024, 6, 1), ["New event at Apple Inc."]),
    "b24": ("0000000002", "10-K", date(2024, 3, 1), ["We sell to Apple Inc."]),
}


@pytest.fixture
def gold(tmp_path: Path) -> Path:
    chunks = [
        gold_chunk(filing_id, i, len(texts), filed, text, cik=cik).model_copy(
            update={
                "filing_id": filing_id,
                "form": form,
                "section_topic": "8k_event" if form == "8-K" else "risk_factors",
                "company_name": "Acme Inc" if filing_id == "e24" else "Acme Corp",
            }
        )
        for filing_id, (cik, form, filed, texts) in FILINGS.items()
        for i, text in enumerate(texts, 1)
    ]
    write_chunks(tmp_path / "gold", chunks)
    return tmp_path / "gold"


def test_slices_are_disjoint_filings(gold: Path) -> None:
    filings = read_filings(gold)
    slices = {name: slice_filings(filings, name) for name in SLICES}
    assert slices["latest"] == {"k24", "e24", "b24"}
    assert slices["older10k"] == {"k23"}
    assert slices["rest"] == {"q24", "e22"}
    assert slices["all"] == set(FILINGS)
    # Names come from each filer's newest filing.
    assert company_names(filings) == {
        "0000000001": "Acme Inc",
        "0000000002": "Acme Corp",
    }


def test_slice_units_equal_full_run_units(gold: Path) -> None:
    schema = load_schema()
    full = read_text_units(gold, schema)
    filings = read_filings(gold)
    seen: set[tuple[str, str]] = set()
    for name in ("latest", "older10k", "rest"):
        keys = unit_keys(gold, schema, slice_filings(filings, name))
        units = read_text_units(gold, schema, keys=keys)
        assert units == [u for u in full if (u.cik, u.text_sha256) in keys]
        seen |= keys
    assert seen == {(u.cik, u.text_sha256) for u in full}
    # The shared text keeps the context of its earliest filing, whatever slice.
    latest = unit_keys(gold, schema, slice_filings(filings, "latest"), ["0000000001"])
    [shared] = [
        u for u in read_text_units(gold, schema, keys=latest) if u.text == SHARED
    ]
    assert (shared.filing_date, shared.filing_ids) == (
        date(2023, 2, 1),
        ["k23", "k24", "q24"],
    )


def test_unit_texts_give_the_full_run_common_words(gold: Path) -> None:
    schema = load_schema()
    full = read_text_units(gold, schema)
    texts = list(unit_texts(gold, schema))
    assert sorted(texts) == sorted(u.text for u in full)
    assert common_words(texts) == common_words(u.text for u in full)


def test_common_words_file_covers_every_filer(gold: Path, tmp_path: Path) -> None:
    schema = load_schema()
    words = corpus_common_words(tmp_path / "w", gold, schema)
    assert words == common_words(u.text for u in read_text_units(gold, schema))
    path = tmp_path / "w" / "mentions" / "common_words.txt"
    assert path.read_text(encoding="utf-8") == "".join(f"{w}\n" for w in sorted(words))
    path.write_text("cached\n", encoding="utf-8")
    assert corpus_common_words(tmp_path / "w", gold, schema) == {"cached"}


def _claims(units: list[TextUnit], work: Path, gold: Path) -> list[dict[str, Any]]:
    schema = load_schema()
    gazetteer = Gazetteer(
        [GazetteerEntry("Apple Inc.", "cik:0000320193", "Company", one_word=False)]
    )
    mentions = unit_mentions(units, gazetteer, None, MentionCache(work))
    pairs = [
        p
        for u in units
        for p in candidate_pairs(u, mentions[f"{u.cik}:{u.text_sha256}"], schema)
    ]
    assert pairs
    scores = {p.pair_id: ScreenScore("none", 0.0) for p in pairs}
    run = Run(gold, work, schema, "v1", extract=None, screen_scores=scores)
    extract_claims(units, [], mentions, run)
    return sorted(stored_tables(gold)["claims"], key=lambda r: r["claim_id"])


def test_slice_claims_equal_full_run_claims(gold: Path, tmp_path: Path) -> None:
    schema = load_schema()
    keys = unit_keys(gold, schema, slice_filings(read_filings(gold), "latest"))
    full = _claims(read_text_units(gold, schema), tmp_path / "a", tmp_path / "ga")
    part = _claims(
        read_text_units(gold, schema, keys=keys), tmp_path / "b", tmp_path / "gb"
    )
    assert part == [r for r in full if (r["cik"], r["text_sha256"]) in keys]
    assert 0 < len(part) < len(full)
    # The audit reads only the units with claims.
    claimed = {(r["cik"], r["text_sha256"]) for r in part}
    texts = {u.text_sha256: u.text for u in read_text_units(gold, schema, keys=claimed)}
    assert {sha for _, sha in claimed} == set(texts)
    assert audit_layer2(stored_tables(tmp_path / "gb"), schema, texts.get).status != (
        "FAIL"
    )
