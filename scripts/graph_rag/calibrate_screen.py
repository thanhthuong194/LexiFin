"""Calibrate the GLiREL screen thresholds (spec §4 step 4, phase 3a).

The LLM tier labels every scored pair of a stratified sample of units; the
report shows, per threshold, the LLM relations a drop would lose and how
often the LLM agrees with pairs a keep would skip it for. Set the chosen
values in `[screen]` of config/graph_rag_layer2.toml.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

from src.data_pipeline.pipelines.graph_rag.layer2 import MentionCache, is_noise
from src.data_pipeline.pipelines.graph_rag.schema_probe import sample_units
from src.data_pipeline.transforms.graph_rag.extraction import extract
from src.data_pipeline.transforms.graph_rag.gazetteer import common_words
from src.data_pipeline.transforms.graph_rag.inputs import read_text_units
from src.data_pipeline.transforms.graph_rag.pairs import candidate_pairs
from src.data_pipeline.transforms.graph_rag.schema import load_schema
from src.data_pipeline.transforms.graph_rag.screen import (
    Graded,
    calibration,
    read_scores,
)
from src.data_pipeline.transforms.graph_rag.validation import reject_reason
from src.llm import get_chat

THRESHOLDS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gold-dir", type=Path, required=True)
    parser.add_argument(
        "--work-dir", type=Path, required=True, help="build_layer2 work dir"
    )
    parser.add_argument("--screen-scores", type=Path, required=True)
    parser.add_argument("--ciks", nargs="+", required=True)
    parser.add_argument("--sample", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--extract-profile", default="extract")
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    schema = load_schema()
    scores = read_scores(args.screen_scores)
    units = read_text_units(args.gold_dir, schema, args.ciks)
    common = common_words(u.text for u in units)
    cache = MentionCache(args.work_dir)
    mentions = cache.read({f"{u.cik}:{u.text_sha256}" for u in units})
    pairs_of = {
        u.text_sha256: [
            p
            for p in candidate_pairs(
                u,
                [
                    m
                    for m in mentions[f"{u.cik}:{u.text_sha256}"]
                    if not is_noise(m, common)
                ],
                schema,
            )
            if p.pair_id in scores
        ]
        for u in units
    }
    sample = sample_units(
        [u for u in units if pairs_of[u.text_sha256]], args.sample, args.seed
    )
    chat = get_chat(args.extract_profile)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    graded: list[Graded] = []
    with (args.out_dir / "graded.jsonl").open("w", encoding="utf-8") as out:
        for n, unit in enumerate(sample, 1):
            pairs = pairs_of[unit.text_sha256]
            by_id = {p.pair_id: p for p in pairs}
            drafts, _ = extract(chat, schema, unit, pairs, risk_codes={})
            for draft in drafts:
                pair = by_id[draft.pair_id]
                ok = draft.verdict == "relation" and not reject_reason(
                    draft, pair, unit.text, schema, ()
                )
                relation = draft.relation if ok else None
                score = scores[draft.pair_id]
                symmetric = relation is not None and schema.relation(relation).symmetric
                agrees = relation == score.relation and (
                    symmetric or draft.swapped == score.reversed
                )
                graded.append(Graded(score, relation, agrees))
                out.write(
                    json.dumps(
                        {
                            "pair_id": draft.pair_id,
                            "screen": score._asdict(),
                            "llm_relation": relation,
                            "swapped": draft.swapped,
                            "quote": draft.quote,
                        }
                    )
                    + "\n"
                )
            print(f"{n}/{len(sample)} units, {len(graded)} pairs graded", flush=True)
    rows = calibration(graded, THRESHOLDS)
    relations = sum(g.llm_relation is not None for g in graded)
    lines = [
        f"# Screen calibration: {len(sample)} units, {len(graded)} pairs, "
        + f"{relations} LLM relations",
        "",
        "| threshold | dropped | lost | lost_share | kept | kept_agree |",
        "|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['threshold']} | {r['dropped']} | {r['lost']} | {r['lost_share']:.1%} "
        f"| {r['kept']} | {r['kept_agree']:.1%} |"
        for r in rows
    ]
    (args.out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
