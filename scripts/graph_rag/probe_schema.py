from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

from src.data_pipeline.pipelines.graph_rag.schema_probe import (
    ProbeResult,
    cluster_phrases,
    cohen_kappa,
    embed_with,
    other_phrases,
    probe,
    sample_units,
    write_outputs,
)
from src.data_pipeline.transforms.graph_rag.inputs import read_text_units
from src.data_pipeline.transforms.graph_rag.schema import load_schema
from src.llm import LLMError, get_chat, get_embedder

PILOT_CIKS = ("0000320193", "0001018724", "0001045810", "0001652044", "0000789019")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Layer 2 schema test: open extraction on a stratified sample, "
        "OTHER share, OTHER clusters, annotation sample (or kappa of a filled one)"
    )
    parser.add_argument(
        "--gold-dir", type=Path, help="Gold root with native_rag.chunks"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ciks", nargs="+", default=list(PILOT_CIKS))
    parser.add_argument("--sample", type=int, default=300)
    parser.add_argument("--annotation", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--profile", default="extract", help="[chat.<name>]")
    parser.add_argument("--embedding-profile", default="default")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--cluster-distance", type=float, default=0.35, help="Cosine distance cut"
    )
    parser.add_argument(
        "--kappa",
        type=Path,
        help="Filled annotation.csv: print Cohen's kappa of user_label vs agent_label",
    )
    return parser.parse_args()


def kappa(path: Path) -> int:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [
            r for r in csv.DictReader(stream) if r["user_label"] and r["agent_label"]
        ]
    user = [r["user_label"].strip() for r in rows]
    agent = [r["agent_label"].strip() for r in rows]
    print(json.dumps({"rows": len(rows), "kappa": round(cohen_kappa(user, agent), 3)}))
    return 0


def main() -> int:
    args = parse_args()
    if args.kappa:
        return kappa(args.kappa)
    if args.gold_dir is None:
        raise SystemExit("--gold-dir is required")
    schema = load_schema()
    units = sample_units(
        read_text_units(args.gold_dir, schema, args.ciks), args.sample, args.seed
    )
    chat = get_chat(args.profile, cache_dir=args.out_dir / "llm_cache")
    rows, failed = probe(chat, schema, units, args.concurrency)
    phrases = other_phrases(rows)
    try:
        clusters = (
            cluster_phrases(
                phrases,
                embed_with(get_embedder(args.embedding_profile)),
                args.cluster_distance,
            )
            if phrases
            else []
        )
    except LLMError as error:  # labels stand without clusters; rerun later
        print(f"OTHER clusters skipped, embedding failed: {error}")
        clusters = [[f"(not clustered: embedding failed) {p}"] for p in phrases[:30]]
    summary = write_outputs(
        args.out_dir,
        ProbeResult(units, rows, failed, clusters),
        annotation_size=args.annotation,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
