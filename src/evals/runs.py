"""Run setup shared by `eval_retrieval.py` and `eval_answers.py`: arguments,
run directory, config.json and the checks a resumed run must pass."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

from src.data_pipeline.storage.bronze import sha256_file
from src.evals.testset import LANGUAGES, Split
from src.rag_engine.retrieval.retriever import Retriever


def add_set_arguments(parser: argparse.ArgumentParser, evals: Path) -> None:
    """Question set, data and run directory arguments."""

    parser.add_argument(
        "--questions", type=Path, default=evals / "sets" / "v1.2" / "questions.jsonl"
    )
    parser.add_argument("--data-dir", type=Path, default=evals.parent / "data")
    parser.add_argument("--gold-dir", type=Path, help="Default: --data-dir")
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=LANGUAGES)
    parser.add_argument(
        "--split",
        choices=get_args(Split),
        help="Only questions of this split (v2+ sets)",
    )
    parser.add_argument("--limit", type=int, help="First N questions (of the split)")
    parser.add_argument("--label", default="run")
    parser.add_argument("--out-dir", type=Path, default=evals / "runs")


def questions_entry(path: Path, count: int) -> dict[str, Any]:
    return {"path": str(path), "sha256": sha256_file(path), "count": count}


def new_run_dir(out_dir: Path, name: str) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_dir = out_dir / f"{stamp}_{name}"
    run_dir.mkdir(parents=True)
    return run_dir


def read_config(run_dir: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(
        (run_dir / "config.json").read_text(encoding="utf-8")
    )
    return loaded


def differences(
    old: dict[str, Any], new: dict[str, Any], keys: Sequence[str]
) -> list[str]:
    """`keys` entries (and the questions' sha256) a resumed run changes."""

    changed = [
        k for k in keys if k in new and json.dumps(old.get(k)) != json.dumps(new[k])
    ]
    if "questions" in new and old["questions"]["sha256"] != new["questions"]["sha256"]:
        changed.insert(0, "questions")
    return changed


def retriever_models(retriever: Retriever) -> dict[str, str | None]:
    return {
        "query": retriever.chat.model if retriever.chat else None,
        "embedding": retriever.embedder.model,
        "rerank": retriever.reranker.model if retriever.reranker else None,
    }
