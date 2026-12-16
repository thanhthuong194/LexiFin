# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "glirel==1.2.1",
#   "torch==2.7.1",
#   "transformers==4.44.2",
#   "huggingface-hub==0.25.2",
#   "spacy==3.8.18",
#   "pyarrow==26.0.1",
#   "loguru==0.8.0",
#   "sentencepiece==0.2.3",
#   "protobuf==7.36.2",
#   "tqdm==4.70.1",
# ]
# ///
"""Score layer-2 screen pairs with GLiREL (spec §4 step 4).

Input: the Parquet written by `build_layer2.py --export-screen`; output: the
file `build_layer2.py --screen-scores` reads (`screen.read_scores`). Runs in
its own uv environment (header above; glirel 1.2.1 breaks with newer
transformers/huggingface_hub), on GPU when one is visible:

    uv run --script scripts/graph_rag/screen_glirel.py pairs.parquet scores.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import spacy
import torch
from glirel import GLiREL
from tqdm import tqdm

MODEL = "jackboyla/glirel-large-v0"
SCORES_SCHEMA = pa.schema(
    [
        ("pair_id", pa.string()),
        ("relation", pa.string()),
        ("score", pa.float32()),
        ("reversed", pa.bool_()),
    ]
)


def label_text(relation: str) -> str:
    """CUSTOMER_OF -> 'customer of' (GLiREL scores natural-language labels)."""
    return relation.lower().replace("_", " ")


def token_span(doc: Any, start: int, end: int) -> tuple[int, int]:
    """Char span (end exclusive) -> token span (end inclusive, GLiREL `ner`)."""
    span = doc.char_span(start, end, alignment_mode="expand")
    return span.start, span.end - 1


def score_pair(model: Any, nlp: Any, row: dict[str, Any]) -> dict[str, Any]:
    """Best allowed relation over both directions, or `none`."""
    doc = nlp(row["window"])
    subject = token_span(doc, row["subject_start"], row["subject_end"])
    obj = token_span(doc, row["object_start"], row["object_end"])
    names = {label_text(name): name for name in row["allowed"]}
    ner = [
        [subject[0], subject[1], "ENTITY", row["subject_text"]],
        [obj[0], obj[1], "ENTITY", row["object_text"]],
    ]
    relations = model.predict_relations(
        [token.text for token in doc],
        list(names),
        threshold=0.0,
        ner=ner,
        top_k=len(names),
    )
    best = max(
        (r for r in relations if r["label"] in names),
        key=lambda r: r["score"],
        default=None,
    )
    if best is None:
        return {
            "pair_id": row["pair_id"],
            "relation": "none",
            "score": 0.0,
            "reversed": False,
        }
    return {
        "pair_id": row["pair_id"],
        "relation": names[best["label"]],
        "score": float(best["score"]),
        # head_pos is [start, end_exclusive] in tokens per the GLiREL README.
        "reversed": best["head_pos"][0] == obj[0],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pairs", type=Path, help="build_layer2 --export-screen file")
    parser.add_argument("scores", type=Path, help="output for --screen-scores")
    args = parser.parse_args()

    nlp = spacy.blank("en")  # tokenizer only
    model = GLiREL.from_pretrained(MODEL)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    pairs = pq.read_table(args.pairs).to_pylist()
    print(f"{len(pairs)} pairs from {args.pairs} on {device}")
    rows = [score_pair(model, nlp, row) for row in tqdm(pairs)]
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCORES_SCHEMA), args.scores)
    print(f"wrote {len(rows)} scores to {args.scores}")


if __name__ == "__main__":
    main()
