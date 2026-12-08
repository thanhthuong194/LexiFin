from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

from src.data_pipeline.pipelines.graph_rag.risk_taxonomy import (
    draft,
    read_statements,
    write_draft,
)
from src.llm import get_chat, get_embedder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draft the layer 2 risk taxonomy from risk-factor headings "
        "(embed, cluster, name clusters) for user review"
    )
    parser.add_argument("--gold-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--per-company", type=int, default=10)
    parser.add_argument("--clusters", type=int, default=80)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--profile", default="extract", help="[chat.<name>]")
    parser.add_argument("--embedding-profile", default="default")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    statements = read_statements(args.gold_dir, args.per_company, args.seed)
    embedder = get_embedder(args.embedding_profile)
    codes, dropped = draft(
        statements,
        lambda texts: embedder.embed_documents(list(texts)),
        get_chat(args.profile, cache_dir=args.out_dir / "llm_cache"),
        args.clusters,
    )
    write_draft(args.out_dir, codes, dropped)
    print(
        json.dumps(
            {
                "statements": len(statements),
                "codes": len(codes),
                "not_risks": len(dropped),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
