from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from src.data_pipeline.pipelines.graph_rag.schema_probe import (
    ProbeResult,
    cohen_kappa,
    probe,
    sample_units,
    write_outputs,
)
from src.data_pipeline.transforms.graph_rag.inputs import TextUnit
from src.data_pipeline.transforms.graph_rag.schema import load_schema
from src.data_pipeline.transforms.graph_rag.validation import quote_in_text
from tests.llm_support import FakeChat, reply

TEXT = "Sales to Apple accounted for 18% of revenue. We rely on “TSMC” to make chips."


def _unit(
    sha: str = "a" * 64, topic: str = "business", cik: str = "0000000001"
) -> TextUnit:
    return TextUnit(
        cik=cik,
        text_sha256=sha,
        text=TEXT,
        company_name="Acme Corp",
        form="10-K",
        filing_date=date(2025, 1, 1),
        fiscal_year=2024,
        fiscal_period="FY",
        section_topic=topic,
        section_title="Item 1. Business",
        chunk_ids=["c1"],
        filing_ids=["f1"],
    )


def _relation(obj: str, phrase: str, quote: str) -> dict[str, str]:
    return {
        "subject": "Acme",
        "subject_type": "company",
        "relation": phrase,
        "object": obj,
        "object_type": "company",
        "quote": quote,
    }


def test_open_relations_are_mapped_and_quotes_checked(tmp_path: Path) -> None:
    found = {
        "relations": [
            _relation(
                "Apple", "sells to", "Sales to Apple accounted for 18% of revenue."
            ),
            _relation("TSMC", "makes chips for", 'We rely on "TSMC" to make chips.'),
            _relation("Moon", "lands on", "We landed on the moon."),
        ]
    }
    labels = {
        "labels": [
            {"index": 0, "relation": "CUSTOMER_OF"},
            {"index": 1, "relation": "SUPPLIER_OF"},
            {"index": 2, "relation": "OTHER"},
        ]
    }
    chat = FakeChat([reply(json.dumps(found)), reply(json.dumps(labels))])
    rows, failed = probe(chat, load_schema(), [_unit()], concurrency=1)
    assert failed == []
    assert [(r.label, r.quote_valid) for r in rows] == [
        ("CUSTOMER_OF", True),
        ("SUPPLIER_OF", True),  # curly quotes normalised
        ("OTHER", False),  # not in the text
    ]
    summary = write_outputs(
        tmp_path,
        ProbeResult([_unit()], rows, failed, [["lands on"]]),
        annotation_size=10,
        seed=1,
    )
    assert summary["other_share"] == pytest.approx(1 / 3, abs=1e-3)
    assert (tmp_path / "annotation.csv").read_text().count("\n") == 4


def test_text_without_relations_makes_one_call() -> None:
    chat = FakeChat([reply(json.dumps({"relations": []}))])
    rows, _ = probe(chat, load_schema(), [_unit()], concurrency=1)
    assert rows == [] and len(chat.calls) == 1


def test_sample_keeps_every_stratum() -> None:
    units = [_unit(f"{i:064d}", "risk_factors") for i in range(100)]
    units.append(_unit("f" * 64, "properties"))
    picked = sample_units(units, 10, seed=1)
    assert {u.section_topic for u in picked} == {"risk_factors", "properties"}
    assert picked == sample_units(units, 10, seed=1)


def test_kappa() -> None:
    assert cohen_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]) == 1.0
    assert cohen_kappa(["A", "A", "B", "B"], ["A", "B", "A", "B"]) == 0.0


def test_quote_needs_text() -> None:
    assert not quote_in_text("  ", "anything")
