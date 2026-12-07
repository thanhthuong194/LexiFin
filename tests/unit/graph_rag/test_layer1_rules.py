"""Layer-1 rules: the repo config loads; bad config raises."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.data_pipeline.pipelines.graph_rag.rules import RULES_PATH, load_rules

pytestmark = pytest.mark.unit


def test_repo_rules_load() -> None:
    rules = load_rules()

    assert "StatementBusinessSegmentsAxis" in {a.axis for a in rules.axes}
    assert rules.metrics[0].concepts[:2] == (
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
    )
    assert rules.geo_names[("country", "CA")] == "Canada"
    assert rules.geo_names[("stpr", "CA")] == "California"


def test_unknown_key_raises(tmp_path: Path) -> None:
    path = tmp_path / "rules.toml"
    path.write_text("unknown = 1\n" + RULES_PATH.read_text(encoding="utf-8"))

    with pytest.raises(ValidationError, match="unknown"):
        load_rules(path)


def test_bad_regex_raises(tmp_path: Path) -> None:
    path = tmp_path / "rules.toml"
    text = RULES_PATH.read_text(encoding="utf-8")
    path.write_text(text.replace("pattern = '", "pattern = '(", 1))

    # re.error is not a ValueError, so pydantic lets it through unwrapped.
    with pytest.raises(ValidationError, match="bad regex"):
        load_rules(path)
