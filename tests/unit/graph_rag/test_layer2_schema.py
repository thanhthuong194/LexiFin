from __future__ import annotations

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.data_pipeline.transforms.graph_rag.schema import (
    REPOSITORY_ROOT,
    load_schema,
)

DERIVATION = REPOSITORY_ROOT / "docs" / "plans" / "graphrag_layer2_schema_derivation.md"


def _derivation_ids() -> set[str]:
    rows = re.findall(
        r"^\| ([^|]+?) \|", DERIVATION.read_text(encoding="utf-8"), re.MULTILINE
    )
    return {row.strip() for row in rows}


def test_every_relation_traces_to_derivation_rows() -> None:
    schema = load_schema()
    ids = _derivation_ids()
    for relation in schema.relations:
        missing = set(relation.sources) - ids
        assert not missing, f"{relation.name}: {missing} not in the derivation table"


def test_allowed_relations_follow_domain_and_range() -> None:
    schema = load_schema()
    assert "OFFICER_OF" in schema.allowed("Person", "Company")
    assert "OFFICER_OF" not in schema.allowed("Company", "Person")
    # Symmetric relations admit either order; EXPOSED_TO is a text item.
    assert "FAMILY_OF" in schema.allowed("Person", "Person")
    assert "EXPOSED_TO" not in schema.allowed("Company", "RiskCategory")
    assert schema.allowed("Geography", "Product") == ()


def test_keyword_pattern_is_case_insensitive() -> None:
    pattern = load_schema().keyword_pattern()
    assert pattern.search("Transactions with Related Parties")
    assert pattern.search("Sales to one customer accounted for 12% of revenue")
    assert not pattern.search("Revenue increased due to higher volumes.")


def test_unknown_node_type_rejects(tmp_path: Path) -> None:
    text = (REPOSITORY_ROOT / "config" / "graph_rag_layer2.toml").read_text()
    bad = tmp_path / "schema.toml"
    bad.write_text(text.replace('object = ["Product"]', 'object = ["Gadget"]', 1))
    with pytest.raises(ValidationError, match="unknown node types"):
        load_schema(bad)
