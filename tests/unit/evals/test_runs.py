from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from src.evals.runs import (
    STRUCTURED_DEFAULTS,
    differences,
    paired_compare,
    sign_flip_p,
    structured_config,
)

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


def test_structured_config_recorded_and_old_runs_resume() -> None:
    args = argparse.Namespace(
        metrics_gold_dir=None,
        layer1_gold_dir=Path("/gold"),
        universe_bronze_dir=Path("/bronze"),
        graph_url="bolt://x",
        no_text=True,
    )
    found = structured_config(args)
    assert found == {
        "metrics_gold_dir": None,
        "layer1_gold_dir": "/gold",
        "universe_bronze_dir": "/bronze",
        "graph_url": True,
        "text": False,
    }
    assert structured_config(argparse.Namespace()) == STRUCTURED_DEFAULTS
    relative = structured_config(argparse.Namespace(layer1_gold_dir=Path("gold")))
    assert relative["layer1_gold_dir"] == str(Path("gold").resolve())
    keys = ("split", *STRUCTURED_DEFAULTS)
    old = {"questions": {"sha256": "a"}, "split": None}  # written before R13
    native = {"questions": {"sha256": "a"}, "split": None, **STRUCTURED_DEFAULTS}
    graph = {"questions": {"sha256": "a"}, "split": None, **found}
    # Flags an old run never recorded are unknown: any value resumes.
    assert differences(old, native, keys) == []
    assert differences(old, graph, keys) == []
    moved = graph | {"layer1_gold_dir": "/other"}
    assert differences(graph, moved, keys) == ["layer1_gold_dir"]
    assert differences(native, graph, keys) == [
        "layer1_gold_dir",
        "universe_bronze_dir",
        "graph_url",
        "text",
    ]
    assert differences(graph, graph, keys) == []


def write_run(
    run_dir: Path, sha: str = "a", languages: tuple[str, ...] = ("en",)
) -> Path:
    run_dir.mkdir()
    config = {"questions": {"sha256": sha}, "languages": list(languages), "limit": None}
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return run_dir


def test_sign_flip_p() -> None:
    assert sign_flip_p([]) == 1.0
    assert sign_flip_p([0.0, 0.0]) == 1.0
    assert sign_flip_p([1.0] * 12) < 0.001  # 2/4096 flips reach the mean
    assert sign_flip_p([1.0, -1.0, 1.0, -1.0]) == 1.0
    assert sign_flip_p([0.5, 0.2, 0.1]) == sign_flip_p([0.5, 0.2, 0.1])  # seeded


def test_paired_compare(tmp_path: Path) -> None:
    a, b = write_run(tmp_path / "a"), write_run(tmp_path / "b")
    rows: dict[Path, dict[tuple[str, str], dict[str, float | None]]] = {
        a: {
            ("q1", "en"): {"m": 0.0},
            ("q2", "en"): {"m": 0.0},
            ("q3", "en"): {"m": 1.0},
        },
        b: {("q1", "en"): {"m": 1.0}, ("q2", "en"): {"m": 1.0, "n": None}},
    }
    text = paired_compare(
        [a, b], rows.__getitem__, ("m", "n"), {"question_type": {"q1": "x", "q2": "y"}}
    )
    assert "2 (question, language) pairs scored in every run" in text
    # Half the sign patterns reach the observed mean.
    assert "| m | 0.000 (2) | 1.000 (2); Δ +1.000, p 0.488 |" in text
    assert "| n |" not in text  # no run has a value
    assert "### x" in text and "### y" in text
    other = write_run(tmp_path / "c", sha="b")
    with pytest.raises(ValueError, match="question set"):
        paired_compare([a, other], rows.__getitem__, ("m",))
    vi = write_run(tmp_path / "d", languages=("en", "vi"))
    with pytest.raises(ValueError, match="languages"):
        paired_compare([a, vi], rows.__getitem__, ("m",))
    empty = write_run(tmp_path / "e")
    rows[empty] = {("q9", "en"): {"m": 1.0}}
    with pytest.raises(ValueError, match="no \\(question, language\\) pair"):
        paired_compare([a, empty], rows.__getitem__, ("m",))
