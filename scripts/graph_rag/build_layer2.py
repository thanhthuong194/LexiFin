"""Build GraphRAG layer 2 (graph_rag.claims/entities/entity_aliases/edges).

Steps and models: docs/plans/graphrag_layer2_spec.md §4, §9. Mentions are
cached under --work-dir (delete it after a gazetteer change); claims are
appended per batch, so a stopped run resumes where it left off.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

from src.data_pipeline.pipelines.graph_rag.layer2 import (
    MentionCache,
    Run,
    current_version,
    extract_claims,
    load_risk_codes,
    rebuild_graph,
    signature_units,
    stored_tables,
    unit_mentions,
)
from src.data_pipeline.pipelines.graph_rag.rules import GEO_NAMES_PATH
from src.data_pipeline.quality.graph_rag.layer2_audit import (
    audit_layer2,
    coverage_markdown,
)
from src.data_pipeline.transforms.graph_rag.gazetteer import (
    Gazetteer,
    common_words,
    latest_company_tickers,
    read_source_entries,
)
from src.data_pipeline.transforms.graph_rag.inputs import TextUnit, read_text_units
from src.data_pipeline.transforms.graph_rag.mentions import GlinerNer
from src.data_pipeline.transforms.graph_rag.pairs import candidate_pairs
from src.data_pipeline.transforms.graph_rag.schema import load_schema
from src.data_pipeline.transforms.graph_rag.screen import export_pairs, read_scores
from src.llm import get_chat
from src.llm.config import load_profiles


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True, help="Silver root")
    parser.add_argument("--gold-dir", type=Path, required=True, help="Gold root")
    parser.add_argument(
        "--bronze-dir",
        type=Path,
        required=True,
        help="SEC Bronze (holds universe_snapshots/) for company_tickers.json",
    )
    parser.add_argument("--work-dir", type=Path, required=True, help="Scratch dir")
    parser.add_argument("--ciks", nargs="+", default=None, help="Default: every filer")
    parser.add_argument("--no-ner", action="store_true", help="Gazetteer mentions only")
    parser.add_argument(
        "--export-screen",
        type=Path,
        default=None,
        help="Write the mention pairs for the screen notebook, then stop",
    )
    parser.add_argument(
        "--screen-scores",
        type=Path,
        default=None,
        help="GLiREL scores from notebooks/kaggle/graph_rag_screen.ipynb (required "
        "to extract)",
    )
    parser.add_argument("--extract-profile", default="extract")
    parser.add_argument(
        "--verify-profile", default="verify", help="'none' skips verify"
    )
    parser.add_argument("--llm-cache-dir", type=Path, default=None)
    parser.add_argument(
        "--check-only", action="store_true", help="Only audit the stored tables"
    )
    return parser.parse_args()


def read_units(
    args: argparse.Namespace, ciks: list[str] | None
) -> tuple[list[TextUnit], list[TextUnit]]:
    schema = load_schema()
    units = read_text_units(args.gold_dir, schema, ciks)
    names = {u.cik: u.company_name for u in units}
    return units, signature_units(args.data_dir, ciks or sorted(names), names)


def write_audit(
    args: argparse.Namespace, tables: dict[str, list[dict[str, Any]]]
) -> int:
    claim_ciks = sorted({r["cik"] for r in tables["claims"]})
    units, signatures = read_units(args, claim_ciks)
    texts = {u.text_sha256: u.text for u in (*units, *signatures)}
    report = audit_layer2(tables, load_schema(), texts.get)
    coverage = coverage_markdown(tables["claims"])
    (args.gold_dir / "graph_rag_layer2_coverage.md").write_text(
        coverage, encoding="utf-8"
    )
    for check in report.checks:
        print(f"{check.status:4} {check.name}: {check.detail} {list(check.samples)}")
    print(json.dumps({name: len(rows) for name, rows in tables.items()}))
    print(f"audit: {report.status}")
    return 1 if report.status == "FAIL" else 0


def main() -> int:
    """Exit 0 when the audit has no FAIL, 1 on FAIL, 3 when extraction stopped
    early (quota) or skipped units: rerun to continue."""

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    if args.check_only:
        return write_audit(args, stored_tables(args.gold_dir))
    args.work_dir.mkdir(parents=True, exist_ok=True)
    schema = load_schema()
    units, signatures = read_units(args, args.ciks)
    print(f"units: {len(units)} text, {len(signatures)} signature")
    entries = read_source_entries(
        tickers_path=latest_company_tickers(args.bronze_dir),
        gold_dir=args.gold_dir,
        silver_dir=args.data_dir,
        geo_path=GEO_NAMES_PATH,
    )
    common = common_words(u.text for u in units)
    gazetteer = Gazetteer(entries, common)
    ner = None if args.no_ner else GlinerNer([t.name for t in schema.node_types])
    mentions = unit_mentions(units, gazetteer, ner, MentionCache(args.work_dir), common)
    if args.export_screen is not None:
        pairs = [
            p
            for u in units
            for p in candidate_pairs(u, mentions[f"{u.cik}:{u.text_sha256}"], schema)
        ]
        by_key = {(u.cik, u.text_sha256): u for u in units}
        print(f"screen pairs: {export_pairs(by_key, pairs, args.export_screen)}")
        return 0
    if args.screen_scores is None:
        print(
            "extraction needs --screen-scores (run --export-screen, then the notebook)"
        )
        return 2
    profiles = load_profiles()
    cache = args.llm_cache_dir
    run = Run(
        gold_dir=args.gold_dir,
        work_dir=args.work_dir,
        schema=schema,
        version=current_version(profiles.chat[args.extract_profile].model),
        extract=get_chat(args.extract_profile, cache_dir=cache),
        verify=None
        if args.verify_profile == "none"
        else get_chat(args.verify_profile, cache_dir=cache),
        risk_codes=load_risk_codes(),
        screen_scores=read_scores(args.screen_scores),
    )
    counts = extract_claims(units, signatures, mentions, run)
    print(json.dumps(counts.__dict__))
    status = write_audit(args, rebuild_graph(args.gold_dir, schema))
    if status == 0 and (counts.stopped or counts.units_failed):
        print("partial: rerun to continue (claims so far are kept)")
        return 3
    return status


if __name__ == "__main__":
    raise SystemExit(main())
