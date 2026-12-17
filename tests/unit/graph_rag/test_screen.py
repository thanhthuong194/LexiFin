from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.data_pipeline.contracts.graph_rag.layer2 import ClaimDraft, Mention, Pair
from src.data_pipeline.transforms.graph_rag.inputs import TextUnit
from src.data_pipeline.transforms.graph_rag.schema import Screen, load_schema
from src.data_pipeline.transforms.graph_rag.screen import (
    Graded,
    ScreenScore,
    calibration,
    export_pairs,
    read_scores,
    route,
    unscored,
)

SCHEMA = load_schema()
SHA = "e" * 64
TEXT = "Intro sentence. Acme sells Widget Pro to Apple. Tail."
WINDOW = (16, 47)
THRESHOLDS = Screen(drop_below=0.2, keep_above=0.8)


def _mention(text: str, node_type: str) -> Mention:
    start = TEXT.index(text)
    return Mention(
        cik="1",
        text_sha256=SHA,
        start=start,
        end=start + len(text),
        text=text,
        node_type=node_type,
        source="ner",
        score=0.9,
        sentence=1,
    )


ACME = _mention("Acme", "Company")
WIDGET = _mention("Widget Pro", "Product")
APPLE = _mention("Apple", "Company")


def _pair(subject: Mention, obj: Mention) -> Pair:
    return Pair(
        cik="1",
        text_sha256=SHA,
        item="pair",
        subject=subject,
        object=obj,
        allowed=SCHEMA.allowed(subject.node_type, obj.node_type),
        window=WINDOW,
    )


def _unit() -> TextUnit:
    return TextUnit(
        cik="1",
        text_sha256=SHA,
        text=TEXT,
        company_name="Acme",
        form="10-K",
        filing_date=date(2025, 1, 1),
        fiscal_year=2024,
        fiscal_period="FY",
        section_topic="business",
        section_title="Business",
    )


def test_export_spans_are_relative_to_the_window(tmp_path: Path) -> None:
    text_item = Pair(
        cik="1",
        text_sha256=SHA,
        item="text",
        subject=ACME,
        object=None,
        allowed=("EXPOSED_TO",),
        window=(0, len(TEXT)),
    )
    implicit = _pair(replace(ACME, start=0, end=0, text="", source="filer"), WIDGET)
    path = tmp_path / "out" / "pairs.parquet"
    pair = _pair(ACME, WIDGET)
    assert export_pairs({("1", SHA): _unit()}, [pair, text_item, implicit], path) == 1
    (row,) = pq.read_table(path).to_pylist()
    assert row["pair_id"] == pair.pair_id
    window = row["window"]
    assert window[row["subject_start"] : row["subject_end"]] == "Acme"
    assert window[row["object_start"] : row["object_end"]] == "Widget Pro"
    assert row["allowed"] == ["ACQUIRED", "DIVESTED", "OFFERS"]


def test_export_rejects_mentions_outside_the_window(tmp_path: Path) -> None:
    outside = Pair(
        cik="1",
        text_sha256=SHA,
        item="pair",
        subject=ACME,
        object=APPLE,
        allowed=("CUSTOMER_OF",),
        window=(0, 20),
    )
    with pytest.raises(ValueError, match="outside window"):
        export_pairs({("1", SHA): _unit()}, [outside], tmp_path / "p.parquet")


def test_read_scores(tmp_path: Path) -> None:
    path = tmp_path / "scores.parquet"
    table = pa.table(
        {
            "pair_id": ["a", "b"],
            "relation": ["OFFERS", "none"],
            "score": [0.9, 0.0],
            "reversed": [True, False],
        }
    )
    pq.write_table(table, path)
    assert read_scores(path) == {
        "a": ScreenScore("OFFERS", 0.9, True),
        "b": ScreenScore("none", 0.0, False),
    }


def _route(pair: Pair, score: ScreenScore | None) -> tuple[str, ClaimDraft | None]:
    scores = {pair.pair_id: score} if score else {}
    decision, draft = route(scores, pair, THRESHOLDS, schema=SCHEMA, unit_text=TEXT)
    return decision, draft


def test_routing() -> None:
    offers = _pair(ACME, WIDGET)
    decision, draft = _route(offers, ScreenScore("OFFERS", 0.9))
    assert decision == "keep"
    assert draft is not None and draft.relation == "OFFERS"
    assert draft.quote == "Acme sells Widget Pro to Apple."
    assert draft.screen_score == 0.9
    assert _route(offers, ScreenScore("OFFERS", 0.5)) == ("llm", None)
    assert _route(offers, None) == ("llm", None)
    assert _route(offers, ScreenScore("OFFERS", 0.9, True)) == ("llm", None)  # range
    dropped, none = _route(offers, ScreenScore("OFFERS", 0.1))
    assert dropped == "drop" and none is not None and none.verdict == "none"
    assert _route(offers, ScreenScore("none", 0.99))[0] == "drop"
    # CUSTOMER_OF needs qualifiers: never kept by the screen.
    customer = _pair(ACME, APPLE)
    assert _route(customer, ScreenScore("CUSTOMER_OF", 0.99)) == ("llm", None)
    # Not among the pair's allowed relations.
    assert _route(offers, ScreenScore("CUSTOMER_OF", 0.99)) == ("llm", None)


def test_calibration_counts_lost_relations_and_kept_agreement() -> None:
    graded = [
        Graded(ScreenScore("CUSTOMER_OF", 0.1, False), None, False),
        Graded(ScreenScore("CUSTOMER_OF", 0.15, False), "CUSTOMER_OF", True),
        Graded(ScreenScore("OFFERS", 0.6, False), "OFFERS", True),
        Graded(ScreenScore("OFFERS", 0.7, False), None, False),
    ]
    low, high = calibration(graded, [0.2, 0.65])
    assert (low["dropped"], low["lost"], low["lost_share"]) == (2, 1, 0.5)
    assert (low["kept"], low["kept_agree"]) == (2, 0.5)
    assert (high["kept"], high["kept_agree"]) == (1, 0.0)


def test_unscored_lists_screenable_pairs_without_a_score() -> None:
    scored, missing = _pair(ACME, WIDGET), _pair(ACME, APPLE)
    implicit = replace(scored, subject=replace(ACME, text=""))
    scores = {scored.pair_id: ScreenScore("none", 0.1)}
    # The implicit-filer pair is never exported, so it needs no score.
    assert unscored([scored, missing, implicit], scores) == [missing.pair_id]
