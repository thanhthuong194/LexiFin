from __future__ import annotations

import random
import string
from pathlib import Path
from typing import Any

import pytest

from src.data_pipeline.transforms.graph_rag import resolution
from src.data_pipeline.transforms.graph_rag.resolution import (
    MIN_SPLINK_RECORDS,
    MergeCandidate,
    mention_key,
    resolve,
)

APPLE = "cik:0000320193"
FILER = "0001018724"


def _claim(
    obj: str, obj_type: str = "Company", obj_id: str | None = None, **extra: Any
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "verdict": "relation",
        "cik": FILER,
        "subject_text": "Amazon",
        "subject_type": "Company",
        "subject_entity_id": f"cik:{FILER}",
        "object_text": obj,
        "object_type": obj_type,
        "object_entity_id": obj_id,
        "verified": None,
        "reject_reason": None,
    }
    return row | extra


def _no_overrides(tmp_path: Path) -> Path:
    return tmp_path / "missing.csv"


def _overrides(tmp_path: Path, *rows: str) -> Path:
    path = tmp_path / "overrides.csv"
    path.write_text("left,right,decision\n" + "".join(f"{r}\n" for r in rows))
    return path


def test_keys_linked_provisional_person_and_risk() -> None:
    assert mention_key(_claim("Apple", obj_id=APPLE), "object") == APPLE
    assert mention_key(_claim("Foxconn Technology Co., Ltd."), "object") == (
        "ent:company:foxconn technology"
    )
    person = _claim("Andy Jassy", "Person", subject_type="Person")
    assert mention_key(person, "object") == f"ent:person:{FILER}:andy jassy"
    assert (
        mention_key(_claim("cyber.breach", "RiskCategory"), "object")
        == "risk:cyber.breach"
    )


def test_exact_names_merge_into_the_linked_cik(tmp_path: Path) -> None:
    claims = [
        _claim("Apple", obj_id=APPLE),
        _claim("Apple Inc."),
        _claim("Foxconn"),
        _claim("Foxconn Ltd."),
        _claim("Kindle", "Product"),
    ]
    result = resolve(claims, overrides_path=_no_overrides(tmp_path))

    assert result.mapping["ent:company:apple"] == APPLE
    assert result.mapping["ent:company:foxconn"] == "ent:company:foxconn"
    entities = {row["entity_id"]: row for row in result.entities}
    assert entities[APPLE]["cik"] == "0000320193"
    assert entities["ent:product:kindle"]["node_type"] == "Product"
    aliases = {row["alias"] for row in result.aliases if row["entity_id"] == APPLE}
    assert aliases == {"Apple", "Apple Inc."}
    foxconn = {
        row["alias"]
        for row in result.aliases
        if row["entity_id"] == "ent:company:foxconn"
    }
    assert foxconn == {"Foxconn", "Foxconn Ltd."}


def test_two_ciks_never_merge(tmp_path: Path) -> None:
    claims = [
        _claim("Acme", obj_id="cik:0000000001"),
        _claim("Acme Corp", obj_id="cik:0000000002"),
        _claim("Acme Inc."),
    ]
    result = resolve(claims, overrides_path=_no_overrides(tmp_path))

    assert result.mapping["cik:0000000001"] == "cik:0000000001"
    assert result.mapping["cik:0000000002"] == "cik:0000000002"
    assert result.mapping["ent:company:acme"] == "cik:0000000001"


def test_skips_claims_without_edges(tmp_path: Path) -> None:
    claims = [
        _claim("Refuted", verified=False),
        _claim("Rejected", verdict="rejected", reject_reason="quote_not_in_text"),
        _claim("Other", verdict="other"),
    ]
    assert resolve(claims, overrides_path=_no_overrides(tmp_path)).mapping == {}


def test_band_pairs_go_to_the_adjudicator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def scored(_: object) -> list[MergeCandidate]:
        return [
            MergeCandidate("ent:company:a", "ent:company:b", "a", "b", "Company", 0.95),
            MergeCandidate("ent:company:c", "ent:company:d", "c", "d", "Company", 0.7),
            MergeCandidate("ent:company:e", "ent:company:f", "e", "f", "Company", 0.6),
        ]

    monkeypatch.setattr(resolution, "score_pairs", scored)
    asked: list[str] = []

    def adjudicate(candidate: MergeCandidate) -> bool:
        asked.append(candidate.left)
        return candidate.left == "ent:company:c"

    claims = [_claim(name) for name in "abcdef"]
    result = resolve(
        claims, adjudicate=adjudicate, overrides_path=_no_overrides(tmp_path)
    )

    assert asked == ["ent:company:c", "ent:company:e"]
    assert result.mapping["ent:company:b"] == "ent:company:a"
    assert result.mapping["ent:company:d"] == "ent:company:c"
    assert result.mapping["ent:company:f"] == "ent:company:f"
    assert [m.right for m in result.merges] == ["ent:company:b", "ent:company:d"]


def test_overrides_split_and_merge(tmp_path: Path) -> None:
    claims = [
        _claim("Apex", obj_id="cik:0000000009"),
        _claim("Apex Inc."),
        _claim("Kortexa"),
        _claim("Meridian"),
    ]
    path = _overrides(
        tmp_path,
        "cik:0000000009,ent:company:apex,split",
        "ent:company:kortexa,ent:company:meridian,merge",
    )
    result = resolve(claims, overrides_path=path)

    assert result.mapping["ent:company:apex"] == "ent:company:apex"
    assert result.mapping["ent:company:meridian"] == "ent:company:kortexa"


def test_overrides_reject_unknown_decisions(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="merge or split"):
        resolve([_claim("A")], overrides_path=_overrides(tmp_path, "a,b,maybe"))


def _splink_claims() -> list[dict[str, Any]]:
    rng = random.Random(3)
    claims = []
    for i in range(70):
        name = "".join(rng.choice(string.ascii_lowercase) for _ in range(9))
        cik = f"{i % 4:010d}"
        claims.append(_claim(f"{name.title()} Inc.", cik=cik))
        claims.append(
            _claim(f"{name.title()}a Holdings", cik=cik)
        )  # one-letter variant
    return claims


def test_splink_merges_spelling_variants(tmp_path: Path) -> None:
    claims = _splink_claims()
    result = resolve(claims, overrides_path=_no_overrides(tmp_path))
    again = resolve(claims, overrides_path=_no_overrides(tmp_path))

    assert len({mention_key(c, "object") for c in claims}) >= MIN_SPLINK_RECORDS
    assert result.mapping == again.mapping
    objects = {mention_key(c, "object") for c in claims}
    assert len({result.mapping[key] for key in objects}) == 70
