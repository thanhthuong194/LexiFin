from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

from src.data_pipeline.pipelines.graph_rag.layer1 import build_layer1, connect
from src.data_pipeline.pipelines.graph_rag.rules import load_rules
from src.data_pipeline.quality.graph_rag.layer1_audit import audit_layer1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build GraphRAG layer 1 (graph_rag.* Gold) from Silver, then audit"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPOSITORY_ROOT / "data",
        help="Silver root (default: <repo>/data)",
    )
    parser.add_argument(
        "--gold-dir", type=Path, default=None, help="Gold root (default: --data-dir)"
    )
    parser.add_argument("--memory", default="4GB", help="DuckDB memory limit")
    parser.add_argument(
        "--threads", type=int, default=None, help="DuckDB threads (default: every CPU)"
    )
    parser.add_argument(
        "--tmp-dir",
        type=Path,
        default=None,
        help="DuckDB spill directory (default: system temp)",
    )
    parser.add_argument(
        "--coverage",
        type=Path,
        default=None,
        help="Coverage report path (default: <gold-dir>/graph_rag_layer1_coverage.md)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only audit the stored tables (read-only)",
    )
    return parser.parse_args()


def main() -> int:
    """Exit 0 when the audit has no FAIL, else 1."""

    args = parse_args()
    gold_dir = args.gold_dir or args.data_dir
    with tempfile.TemporaryDirectory(dir=args.tmp_dir) as tmp:
        con = connect(args.memory, Path(tmp), args.threads)
        if not args.check_only:
            summary = build_layer1(con, args.data_dir, gold_dir, load_rules())
            print(json.dumps(asdict(summary), indent=2))
        report = audit_layer1(
            con,
            args.data_dir,
            gold_dir,
            args.coverage or gold_dir / "graph_rag_layer1_coverage.md",
        )
    for check in report.checks:
        print(f"{check.status:4} {check.name}: {check.detail}")
        for sample in check.samples:
            print(f"       {sample}")
    print(f"audit: {report.status}")
    return 1 if report.status == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
