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
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

from src.data_pipeline.contracts.graph_rag.layer2 import Mention, Pair
from src.data_pipeline.pipelines.graph_rag.layer2 import (
    MentionCache,
    Run,
    corpus_common_words,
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
from src.data_pipeline.storage.graph_rag.tables import CLAIMS
from src.data_pipeline.storage.iceberg import open_gold_catalog_read_only, scan_batches
from src.data_pipeline.transforms.graph_rag.chat_pool import pooled_chat
from src.data_pipeline.transforms.graph_rag.gazetteer import (
    Gazetteer,
    latest_company_tickers,
    read_source_entries,
)
from src.data_pipeline.transforms.graph_rag.inputs import (
    SLICES,
    TextUnit,
    company_names,
    read_filings,
    read_text_units,
    slice_filings,
    unit_keys,
)
from src.data_pipeline.transforms.graph_rag.mentions import GlinerNer, NerModel
from src.data_pipeline.transforms.graph_rag.ner_spans import (
    PrecomputedNer,
    export_segments,
)
from src.data_pipeline.transforms.graph_rag.pairs import candidate_pairs
from src.data_pipeline.transforms.graph_rag.schema import Layer2Schema, load_schema
from src.data_pipeline.transforms.graph_rag.screen import (
    export_pairs,
    read_scores,
    unscored,
)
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
    parser.add_argument(
        "--slice",
        choices=SLICES,
        default="all",
        help="latest: newest 10-K per filer + 8-Ks of the last year; older10k: "
        "other 10-Ks; rest: the other filings",
    )
    ner = parser.add_mutually_exclusive_group()
    ner.add_argument("--no-ner", action="store_true", help="Gazetteer mentions only")
    ner.add_argument(
        "--export-ner",
        type=Path,
        default=None,
        help="Write the NER segments of units not in the mention cache for "
        "scripts/graph_rag/ner_gliner.py, then stop",
    )
    ner.add_argument(
        "--ner-spans",
        type=Path,
        default=None,
        help="Span dir from ner_gliner.py instead of GLiNER in process",
    )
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
        "--extract-workers",
        type=int,
        default=1,
        help="Units extracted at once; spread over the comma-separated URLs of "
        "the profile's BASE_URL",
    )
    parser.add_argument(
        "--check-only", action="store_true", help="Only audit the stored tables"
    )
    return parser.parse_args()


def claimed_keys(gold_dir: Path) -> set[tuple[str, str]]:
    """(cik, text hash) of the units with claims in Gold."""

    with open_gold_catalog_read_only(gold_dir) as catalog:
        if not catalog.table_exists(CLAIMS.spec.identifier):
            return set()
        table = catalog.load_table(CLAIMS.spec.identifier)
        return {
            (row["cik"], row["text_sha256"])
            for batch in scan_batches(table, ["cik", "text_sha256"])
            for row in batch.to_pylist()
        }


def write_audit(
    args: argparse.Namespace,
    tables: dict[str, list[dict[str, Any]]],
    run_units: Sequence[TextUnit] | None = None,
) -> int:
    """Audit the stored tables. After extraction (`run_units`), quotes are
    checked only for this run's units, whose texts are in memory; `--check-only`
    reads the text of every claimed unit."""

    if run_units is None:
        keys = {(r["cik"], r["text_sha256"]) for r in tables["claims"]}
        ciks = sorted({cik for cik, _ in keys})
        units = read_text_units(args.gold_dir, load_schema(), keys=keys)
        run_units = [*units, *signature_units(args.data_dir, ciks, {})]
        scope = None
    else:
        scope = {u.text_sha256 for u in run_units}
    texts = {u.text_sha256: u.text for u in run_units}
    report = audit_layer2(tables, load_schema(), texts.get, quote_scope=scope)
    coverage = coverage_markdown(tables["claims"])
    (args.gold_dir / "graph_rag_layer2_coverage.md").write_text(
        coverage, encoding="utf-8"
    )
    print(json.dumps({name: len(rows) for name, rows in tables.items()}))
    print(report.text())
    return 1 if report.status == "FAIL" else 0


def select_units(
    args: argparse.Namespace, schema: Layer2Schema
) -> tuple[list[TextUnit], list[TextUnit]]:
    """Text and signature units of `--ciks` and `--slice`."""

    filings = read_filings(args.gold_dir)
    names = company_names(filings)
    signatures = signature_units(args.data_dir, args.ciks or sorted(names), names)
    keys = None
    if args.slice != "all":
        # A unit of the slice keeps the context of its earliest filing anywhere.
        selected = slice_filings(filings, args.slice)
        keys = unit_keys(args.gold_dir, schema, selected, args.ciks)
        signatures = [s for s in signatures if not selected.isdisjoint(s.filing_ids)]
    units = read_text_units(args.gold_dir, schema, args.ciks, keys=keys)
    print(f"units: {len(units)} text, {len(signatures)} signature")
    return units, signatures


def find_unit_mentions(
    args: argparse.Namespace, schema: Layer2Schema, units: list[TextUnit]
) -> dict[str, list[Mention]] | None:
    """Mentions per unit key; None after `--export-ner` wrote the segments."""

    entries = read_source_entries(
        tickers_path=latest_company_tickers(args.bronze_dir),
        gold_dir=args.gold_dir,
        silver_dir=args.data_dir,
        geo_path=GEO_NAMES_PATH,
    )
    common = corpus_common_words(args.work_dir, args.gold_dir, schema)
    gazetteer = Gazetteer(entries, common)
    mention_cache = MentionCache(args.work_dir)
    gliner = GlinerNer([t.name for t in schema.node_types])
    if args.export_ner is not None:
        mention_cache.check_ner(gliner)
        texts = (u.text for u in mention_cache.pending(units))
        count = export_segments(texts, gliner.config, args.export_ner)
        print(f"ner segments: {count} (run scripts/graph_rag/ner_gliner.py)")
        return None
    ner: NerModel | None = None if args.no_ner else gliner
    if args.ner_spans is not None:
        texts = (u.text for u in mention_cache.pending(units))
        ner = PrecomputedNer(args.ner_spans, gliner.config, texts)
    return unit_mentions(units, gazetteer, ner, mention_cache, common)


def extract(
    args: argparse.Namespace,
    schema: Layer2Schema,
    units: tuple[list[TextUnit], list[TextUnit]],
    mentions: dict[str, list[Mention]],
    pairs: list[Pair],
) -> int:
    """Extract claims from screened pairs, rebuild the graph and audit."""

    if args.screen_scores is None:
        print(
            "extraction needs --screen-scores (run --export-screen, then the notebook)"
        )
        return 2
    screen_scores = read_scores(args.screen_scores)
    missing = unscored(pairs, screen_scores)
    if missing:
        print(
            f"{len(missing)} pairs to extract have no screen score (e.g. "
            f"{missing[0]}): rerun --export-screen with the same arguments and "
            "screen it"
        )
        return 2
    profiles = load_profiles()
    cache, workers = args.llm_cache_dir, args.extract_workers
    run = Run(
        gold_dir=args.gold_dir,
        work_dir=args.work_dir,
        schema=schema,
        version=current_version(profiles.chat[args.extract_profile].model),
        extract=pooled_chat(args.extract_profile, workers=workers, cache_dir=cache),
        verify=None
        if args.verify_profile == "none"
        else pooled_chat(args.verify_profile, workers=workers, cache_dir=cache),
        risk_codes=load_risk_codes(),
        screen_scores=screen_scores,
    )
    counts = extract_claims(*units, mentions, run, workers=workers)
    print(json.dumps(counts.__dict__))
    status = write_audit(
        args, rebuild_graph(args.gold_dir, schema), [*units[0], *units[1]]
    )
    if status == 0 and (counts.stopped or counts.units_failed):
        print("partial: rerun to continue (claims so far are kept)")
        return 3
    return status


def main() -> int:
    """Exit 0 when the audit has no FAIL, 1 on FAIL, 2 on missing screen
    scores, 3 when extraction stopped early (quota) or skipped units: rerun to
    continue."""

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    if args.check_only:
        return write_audit(args, stored_tables(args.gold_dir))
    args.work_dir.mkdir(parents=True, exist_ok=True)
    schema = load_schema()
    units, signatures = select_units(args, schema)
    mentions = find_unit_mentions(args, schema, units)
    if mentions is None:
        return 0
    claimed = claimed_keys(args.gold_dir)
    todo = [u for u in units if (u.cik, u.text_sha256) not in claimed]
    pairs = [
        p
        for u in todo
        for p in candidate_pairs(u, mentions[f"{u.cik}:{u.text_sha256}"], schema)
    ]
    if args.export_screen is not None:
        by_key = {(u.cik, u.text_sha256): u for u in todo}
        print(f"screen pairs: {export_pairs(by_key, pairs, args.export_screen)}")
        return 0
    return extract(args, schema, (units, signatures), mentions, pairs)


if __name__ == "__main__":
    raise SystemExit(main())
