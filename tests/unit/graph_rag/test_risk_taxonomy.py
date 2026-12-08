from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from src.data_pipeline.pipelines.graph_rag.risk_taxonomy import (
    draft,
    risk_statement,
    sample_statements,
    write_draft,
)
from tests.llm_support import FakeChat, reply

SUPPLY = [
    "We depend on a limited number of suppliers for key components.",
    "Disruptions in our supply chain could harm our results of operations.",
]
CYBER = [
    "A cyberattack or data breach could damage our reputation and business.",
    "Security incidents affecting our systems could expose customer data.",
]


def _embed(texts: Sequence[str]) -> list[list[float]]:
    return [[1.0, 0.1] if "suppl" in t else [0.1, 1.0] for t in texts]


def _name(group: str, code: str, *, is_risk: bool = True) -> str:
    return json.dumps(
        {
            "is_risk": is_risk,
            "group": group,
            "code": code,
            "title": "T",
            "definition": "D.",
        }
    )


def test_risk_statement_takes_a_heading_like_first_sentence() -> None:
    text = "We depend on a limited number of suppliers for key components. More text."
    assert risk_statement(text) == SUPPLY[0]
    assert risk_statement("• the demand for our products; or") is None
    assert risk_statement("Short.") is None


def test_clusters_are_named_and_same_codes_merge(tmp_path: Path) -> None:
    chat = FakeChat(
        [
            reply(_name("operations", "operations.Supply Chain")),
            reply(_name("cybersecurity_privacy", "cyber_breach")),
        ]
    )
    codes, dropped = draft(SUPPLY + CYBER, _embed, chat, clusters=2)
    assert [c.code for c in codes] == [
        "cybersecurity_privacy.cyber_breach",
        "operations.supply_chain",
    ]
    assert {c.statements for c in codes} == {2} and dropped == []
    write_draft(tmp_path, codes, dropped)
    assert (
        'code = "operations.supply_chain"'
        in (tmp_path / "risk_taxonomy_draft.toml").read_text()
    )


def test_non_risk_clusters_are_dropped() -> None:
    chat = FakeChat([reply(_name("operations", "x", is_risk=False))])
    codes, dropped = draft(SUPPLY, _embed, chat, clusters=1)
    assert codes == [] and len(dropped) == 1


def test_sample_is_capped_per_company_and_stable() -> None:
    by_company = {"a": {f"risk {i}" for i in range(20)}, "b": {"risk b"}}
    sample = sample_statements(by_company, 5, seed=1)
    assert len(sample) == 6 and sample == sample_statements(by_company, 5, seed=1)
