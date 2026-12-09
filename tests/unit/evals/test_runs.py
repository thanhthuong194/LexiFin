from __future__ import annotations

import pytest

from src.evals.runs import differences

pytestmark = pytest.mark.unit


def test_differences_names_changed_keys_and_questions_first() -> None:
    old = {"questions": {"sha256": "a"}, "split": None, "limit": 10, "label": "x"}
    new = {"questions": {"sha256": "b"}, "split": "dev", "limit": 10, "label": "y"}
    # `label` is not a resume key; keys missing from `new` are not compared.
    assert differences(old, new, ("split", "limit")) == [
        "questions",
        "split",
    ]
    assert differences(old, {"limit": 10}, ("split", "limit")) == []
