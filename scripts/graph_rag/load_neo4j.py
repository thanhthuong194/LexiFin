from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

from src.rag_engine.graph.neo4j_store import connect, load_gold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load GraphRAG Gold (layer-1 companies and edges, layer-2 "
        "entities and edges) into Neo4j"
    )
    parser.add_argument(
        "--gold-dir",
        type=Path,
        default=REPOSITORY_ROOT / "data",
        help="Gold root (default: <repo>/data)",
    )
    parser.add_argument(
        "--uri", default=None, help="Bolt URL (default: NEO4J_URI from .env)"
    )
    parser.add_argument(
        "--database", default=None, help="Neo4j database (default: the server's)"
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Delete every loaded node first (rows removed from Gold do not linger)",
    )
    return parser.parse_args()


def main() -> int:
    """Exit 0 when every existing table loaded; missing tables are listed."""

    args = parse_args()
    with (
        connect(args.uri) as driver,
        driver.session(database=args.database) as session,
    ):
        summary = load_gold(session, args.gold_dir, replace=args.replace)
    print(json.dumps(asdict(summary), indent=2))
    for table in summary.skipped:
        print(f"skipped {table}: not in Gold yet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
