"""Run setup shared by `eval_retrieval.py` and `eval_answers.py`: arguments,
run directory, config.json and the checks a resumed run must pass."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

import numpy as np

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


# Structured retrieval flags in config.json (R13) and their values when
# off; runs written before they were recorded are not compared on them.
STRUCTURED_DEFAULTS: dict[str, Any] = {
    "metrics_gold_dir": None,
    "layer1_gold_dir": None,
    "universe_bronze_dir": None,
    "graph_url": False,
    "text": True,
}


def structured_config(args: argparse.Namespace) -> dict[str, Any]:
    """The structured retrieval flags of a run (paths as resolved absolute
    str, or None)."""

    def path(name: str) -> str | None:
        value = getattr(args, name, None)
        return None if value is None else str(Path(value).resolve())

    return {
        "metrics_gold_dir": path("metrics_gold_dir"),
        "layer1_gold_dir": path("layer1_gold_dir"),
        "universe_bronze_dir": path("universe_bronze_dir"),
        "graph_url": bool(getattr(args, "graph_url", None)),
        "text": not getattr(args, "no_text", False),
    }


def differences(
    old: dict[str, Any], new: dict[str, Any], keys: Sequence[str]
) -> list[str]:
    """`keys` entries (and the questions' sha256) a resumed run changes; a
    structured flag missing from `old` (runs before R13) is unknown, so not
    compared."""

    changed = [
        k
        for k in keys
        if k in new
        and not (k in STRUCTURED_DEFAULTS and k not in old)
        and json.dumps(old.get(k)) != json.dumps(new[k])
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


# Paired comparison (R26)


def same_set(run_dirs: Sequence[Path]) -> list[dict[str, Any]]:
    """The runs' configs; ValueError unless they share the question set,
    languages, split and limit."""

    configs = [read_config(d) for d in run_dirs]
    shared = {
        json.dumps(
            [c["questions"]["sha256"], c["languages"], c.get("split"), c.get("limit")]
        )
        for c in configs
    }
    if len(shared) > 1:
        raise ValueError("runs differ in question set, languages, split or limit")
    return configs


DRAWS = 10_000
SEED = 0
Pair = tuple[str, str]  # (question ID, language)
MetricRows = Mapping[Pair, Mapping[str, float | None]]


def sign_flip_p(diffs: Sequence[float], draws: int = DRAWS) -> float:
    """Two-sided p of a paired sign-flip randomization test (seeded): the
    share of random sign assignments whose |mean| reaches the observed one."""

    values = np.asarray(diffs, dtype=float)
    if not values.size or not values.any():
        return 1.0
    observed = abs(values.mean())
    rng = np.random.default_rng(SEED)
    signs = rng.choice((-1.0, 1.0), size=(draws, values.size))
    means = np.abs((signs * values).mean(axis=1))
    return float((np.count_nonzero(means >= observed - 1e-12) + 1) / (draws + 1))


def _cell(values: Sequence[float]) -> str:
    return f"{np.mean(values):.3f} ({len(values)})" if values else "–"


def _compare_table(
    names: Sequence[str],
    rows: Sequence[MetricRows],
    pairs: Sequence[Pair],
    metrics: Sequence[str],
    max_p: float,
) -> list[str]:
    lines = [
        "| metric | " + " | ".join(names) + " |",
        "|" + "---|" * (len(names) + 1),
    ]
    for metric in metrics:
        base = [rows[0][p].get(metric) for p in pairs]
        if all(v is None for r in rows for v in (r[p].get(metric) for p in pairs)):
            continue
        cells = [_cell([v for v in base if v is not None])]
        for other in rows[1:]:
            values = [other[p].get(metric) for p in pairs]
            diffs = [
                b - a
                for a, b in zip(base, values, strict=True)
                if a is not None and b is not None
            ]
            cell = _cell([v for v in values if v is not None])
            if diffs:
                p_value = sign_flip_p(diffs)
                mark = "*" if p_value < max_p else ""
                cell += f"; Δ {np.mean(diffs):+.3f}, p {p_value:.3f}{mark}"
            cells.append(cell)
        lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    return [*lines, ""]


def paired_compare(
    run_dirs: Sequence[Path],
    metric_rows: Callable[[Path], MetricRows],
    metrics: Sequence[str],
    dimensions: Mapping[str, Mapping[str, str]] | None = None,
    max_p: float = 0.05,
) -> str:
    """Per metric, the mean (rows) of each run on the (question, language)
    pairs scored in every run, and each run's paired difference and
    sign-flip p against the first run; then the same per value of each
    dimension (name -> question ID -> value). Runs must share the question
    set, languages, split and limit; otherwise ValueError."""

    same_set(run_dirs)
    rows = [metric_rows(d) for d in run_dirs]
    common = set(rows[0])
    for found in rows[1:]:
        common &= set(found)
    pairs = sorted(common)
    if not pairs:
        raise ValueError("no (question, language) pair is scored in every run")
    names = [d.name for d in run_dirs]
    lines = [
        "# Runs compared",
        "",
        (
            f"{len(pairs)} (question, language) pairs scored in every run. Cells: "
            f"mean (rows); Δ and p against {names[0]} (paired sign-flip test, "
            f"{DRAWS} draws, seed {SEED}); * p < {max_p}."
        ),
        "",
        "## Overall",
        "",
        *_compare_table(names, rows, pairs, metrics, max_p),
    ]
    for dimension, values in (dimensions or {}).items():
        lines += [f"## By {dimension}", ""]
        for value in sorted({values.get(q, "-") for q, _ in pairs}):
            chosen = [p for p in pairs if values.get(p[0], "-") == value]
            lines += [f"### {value}", ""]
            lines += _compare_table(names, rows, chosen, metrics, max_p)
    return "\n".join(lines)
