# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = [
#   "gliner==0.2.30",
#   "torch==2.15.0",
#   "transformers==5.22.2",
#   "huggingface-hub==2.4.0",
#   "sentencepiece==0.2.3",
#   "pyarrow==25.0.1",
#   "tqdm==4.70.1",
# ]
# ///
"""Run layer-2 GLiNER NER on exported segments (Colab/Kaggle GPU).

Input: the Parquet written by `build_layer2.py --export-ner`; output: a
directory of `part-*.parquet` span files that `build_layer2.py --ner-spans`
reads (`transforms/graph_rag/ner_spans.py`). Model, revision, labels,
threshold come from the input metadata, so spans match the in-process
`GlinerNer`. Rerunning skips segments already written (resume). Versions
match uv.lock; PyPI torch 2.15 is a CUDA 13 build (driver >= 580):

    uv run --script scripts/graph_rag/ner_gliner.py segments.parquet spans/
"""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from gliner import GLiNER
from tqdm import tqdm

SPAN_TYPE = pa.struct(
    [
        pa.field("start", pa.int32(), nullable=False),
        pa.field("end", pa.int32(), nullable=False),
        pa.field("label", pa.string(), nullable=False),
        pa.field("score", pa.float32(), nullable=False),
    ]
)
SPANS_SCHEMA = pa.schema(
    [
        pa.field("segment_id", pa.string(), nullable=False),
        pa.field("segment_sha256", pa.string(), nullable=False),
        pa.field("spans", pa.list_(SPAN_TYPE), nullable=False),
    ]
)
CONFIG_KEYS = ("model", "revision", "labels", "threshold", "max_words")


def metadata(path: Path) -> dict[str, str]:
    raw = pq.read_schema(path).metadata or {}
    return {k.decode(): v.decode() for k, v in raw.items()}


def done_segments(out_dir: Path, config: dict[str, str]) -> set[str]:
    """Segment IDs in earlier part files; their config must be this one."""
    done: set[str] = set()
    for path in sorted(out_dir.glob("part-*.parquet")):
        found = metadata(path)
        if any(found.get(k) != config[k] for k in CONFIG_KEYS):
            raise SystemExit(f"{path} was written with another config: new out dir")
        done.update(
            pq.read_table(path, columns=["segment_id"])["segment_id"].to_pylist()
        )
    return done


def write_part(out_dir: Path, rows: list[dict[str, Any]], meta: dict[str, str]) -> None:
    number = len(list(out_dir.glob("part-*.parquet")))
    path = out_dir / f"part-{number:05d}.parquet"
    temp = path.with_suffix(".tmp")
    table = pa.Table.from_pylist(rows, schema=SPANS_SCHEMA.with_metadata(meta))
    pq.write_table(table, temp)
    temp.rename(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("segments", type=Path, help="build_layer2 --export-ner file")
    parser.add_argument("out_dir", type=Path, help="span dir for --ner-spans")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--segments-per-part", type=int, default=20_000)
    parser.add_argument("--allow-cpu", action="store_true", help="Run without CUDA")
    args = parser.parse_args()
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("no CUDA device (torch 2.15 needs driver >= 580); --allow-cpu")

    config = metadata(args.segments)
    labels = json.loads(config["labels"])
    threshold = float(config["threshold"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    done = done_segments(args.out_dir, config)
    table = pq.read_table(
        args.segments, columns=["segment_id", "segment_sha256", "text"]
    )
    todo = sorted(
        (row for row in table.to_pylist() if row["segment_id"] not in done),
        key=lambda row: len(row["text"]),
    )
    del table
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = GLiNER.from_pretrained(
        config["model"], revision=config["revision"], map_location=device
    )
    model.eval()
    meta = {
        **{k: config[k] for k in CONFIG_KEYS},
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "versions": json.dumps(
            {
                "python": platform.python_version(),
                **{p: version(p) for p in ("gliner", "torch", "transformers")},
            }
        ),
    }
    print(f"{len(todo)} segments to do ({len(done)} done) on {meta['device']}")
    progress = tqdm(total=len(todo))
    for start in range(0, len(todo), args.segments_per_part):
        part = todo[start : start + args.segments_per_part]
        predictions = model.inference(
            [row["text"] for row in part],
            labels,
            threshold=threshold,
            batch_size=args.batch_size,
        )
        rows = [
            {
                "segment_id": row["segment_id"],
                "segment_sha256": row["segment_sha256"],
                "spans": [
                    {
                        "start": e["start"],
                        "end": e["end"],
                        "label": e["label"],
                        "score": float(e["score"]),
                    }
                    for e in found
                ],
            }
            for row, found in zip(part, predictions, strict=True)
        ]
        write_part(args.out_dir, rows, meta)
        progress.update(len(part))
    progress.close()
    print(f"wrote spans of {len(todo)} segments to {args.out_dir}")


if __name__ == "__main__":
    main()
