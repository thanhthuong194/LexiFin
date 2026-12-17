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

With glirel-large-v0 (no refine layers, dot scorer) a pair's score depends only
on the window, the ordered label list and its two spans, so pairs sharing
(window, allowed) are scored in one entry listing all their spans, and entries
with the same labels are batched (padding is masked). Same scores as one call
per pair (`--per-pair`). Results go to `<scores>.parts/` every
`--chunk-pairs` pairs; a rerun skips pairs already there. `--shard K/N` splits
the pairs by window hash (one process per GPU); join the outputs with
`--merge out.parquet part0.parquet part1.parquet ...`.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from collections.abc import Iterator
from dataclasses import dataclass, field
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

Span = tuple[int, int]  # token start, end inclusive


def label_text(relation: str) -> str:
    """CUSTOMER_OF -> 'customer of' (GLiREL scores natural-language labels)."""
    return relation.lower().replace("_", " ")


def token_span(doc: Any, start: int, end: int) -> Span:
    """Char span (end exclusive) -> token span (end inclusive, GLiREL `ner`)."""
    span = doc.char_span(start, end, alignment_mode="expand")
    return span.start, span.end - 1


def no_score(pair_id: str) -> dict[str, Any]:
    return {"pair_id": pair_id, "relation": "none", "score": 0.0, "reversed": False}


def score_pair(model: Any, nlp: Any, row: dict[str, Any]) -> dict[str, Any]:
    """One call per pair: best allowed relation over both directions, or `none`."""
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
        return no_score(row["pair_id"])
    return {
        "pair_id": row["pair_id"],
        "relation": names[best["label"]],
        "score": float(best["score"]),
        # head_pos is [start, end_exclusive]; match the whole span.
        "reversed": best["head_pos"]
        == [obj[0], obj[1] + 1]
        != [subject[0], subject[1] + 1],
    }


@dataclass
class Group:
    """Pairs sharing (window, allowed): one model entry."""

    tokens: list[str]
    allowed: tuple[str, ...]
    rows: list[dict[str, Any]] = field(default_factory=list)
    pairs: list[tuple[str, Span, Span]] = field(default_factory=list)
    spans: list[Span] = field(default_factory=list)
    length: int = 0  # subtokens of the window

    def add(self, row: dict[str, Any], subject: Span, obj: Span) -> None:
        self.rows.append(row)
        self.pairs.append((row["pair_id"], subject, obj))
        for span in (subject, obj):
            if span not in self.spans:
                self.spans.append(span)
        if subject == obj and self.spans.count(subject) < 2:
            self.spans.append(subject)  # GLiREL pairs entries, not positions


def build_groups(nlp: Any, tokenizer: Any, pairs: list[dict[str, Any]]) -> list[Group]:
    windows = list(dict.fromkeys(row["window"] for row in pairs))
    docs = dict(zip(windows, nlp.pipe(windows), strict=True))
    groups: dict[tuple[str, tuple[str, ...]], Group] = {}
    for row in pairs:
        doc = docs[row["window"]]
        key = (row["window"], tuple(row["allowed"]))
        if key not in groups:
            groups[key] = Group([token.text for token in doc], key[1])
        subject = token_span(doc, row["subject_start"], row["subject_end"])
        obj = token_span(doc, row["object_start"], row["object_end"])
        groups[key].add(row, subject, obj)
    for group in groups.values():
        group.length = len(
            tokenizer(group.tokens, is_split_into_words=True)["input_ids"]
        )
    return list(groups.values())


def batches(groups: list[Group], budget: int) -> list[list[Group]]:
    """Same labels per batch; padded subtokens (longest x count) <= budget."""
    out: list[list[Group]] = []
    groups = sorted(groups, key=lambda g: (g.allowed, g.length))
    batch: list[Group] = []
    for group in groups:
        prompt = 2 * len(group.allowed) + 1
        if batch and (
            batch[0].allowed != group.allowed
            or (len(batch) + 1) * (group.length + prompt) > budget
        ):
            out.append(batch)
            batch = []
        batch.append(group)
    if batch:
        out.append(batch)
    return out


def score_batch(model: Any, batch: list[Group]) -> list[dict[str, Any]]:
    """Best allowed relation per pair, read at its exact spans."""
    names = {label_text(name): name for name in batch[0].allowed}
    x = model.collate_fn(
        [
            {"tokenized_text": g.tokens, "ner": [[s, e, "ENTITY"] for s, e in g.spans]}
            for g in batch
        ],
        relation_types=list(names),
        device=model.device,
    )
    scores, *_ = model.compute_score(x)
    probs = torch.sigmoid(scores).cpu()  # same as GLiREL.predict
    relations_idx = x["relations_idx"].cpu().tolist()
    relations = list(names.values())
    out = []
    for b, group in enumerate(batch):
        n = len(group.spans)
        index: dict[tuple[Span, Span], int] = {}
        for p, (head, tail) in enumerate(relations_idx[b][: n * (n - 1)]):
            index.setdefault((tuple(head), tuple(tail)), p)  # type: ignore[arg-type]
        for pair_id, subject, obj in group.pairs:
            best: tuple[float, int, bool] | None = None
            for rev, (head, tail) in enumerate(((subject, obj), (obj, subject))):
                row = probs[b, index[(head, tail)], : len(names)].tolist()
                for c, p in enumerate(row):
                    if p > 0.0 and (best is None or p > best[0]):
                        best = (p, c, bool(rev))
            if best is None:
                out.append(no_score(pair_id))
            else:
                out.append(
                    {
                        "pair_id": pair_id,
                        "relation": relations[best[1]],
                        "score": best[0],
                        "reversed": best[2],
                    }
                )
    return out


def score_batch_safe(model: Any, batch: list[Group]) -> list[dict[str, Any]]:
    """Halve the batch on CUDA OOM (retry after the except block frees its frames)."""
    try:
        return score_batch(model, batch)
    except torch.OutOfMemoryError:
        if len(batch) == 1:
            raise
    torch.cuda.empty_cache()
    half = len(batch) // 2
    return score_batch_safe(model, batch[:half]) + score_batch_safe(model, batch[half:])


def score_all(
    model: Any, nlp: Any, todo: list[dict[str, Any]], *, per_pair: bool, budget: int
) -> Iterator[list[dict[str, Any]]]:
    if per_pair:
        for row in todo:
            yield [score_pair(model, nlp, row)]
        return
    groups = build_groups(nlp, model.token_rep_layer.bert_layer.tokenizer, todo)
    # Spans past max_len are masked by position, so entry order would matter.
    max_len = model.config.max_len
    far = [g for g in groups if max(e for _, e in g.spans) >= max_len]
    near = [g for g in groups if max(e for _, e in g.spans) < max_len]
    work = batches(near, budget)
    print(
        f"{len(groups)} groups ({len(far)} past max_len, per pair), {len(work)} batches"
    )
    for group in far:
        yield [score_pair(model, nlp, row) for row in group.rows]
    for batch in work:
        yield score_batch_safe(model, batch)


def window_shard(window: str, shards: int) -> int:
    return int(hashlib.sha256(window.encode()).hexdigest()[:8], 16) % shards


def write_part(parts: Path, rows: list[dict[str, Any]]) -> None:
    path = parts / f"part-{len(list(parts.glob('part-*.parquet'))):05d}.parquet"
    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=SCORES_SCHEMA), tmp)
    tmp.rename(path)


def merge(out: Path, inputs: list[Path]) -> None:
    table = pa.concat_tables(
        pq.read_table(p).select(SCORES_SCHEMA.names).cast(SCORES_SCHEMA) for p in inputs
    )
    if len(set(table.column("pair_id").to_pylist())) != table.num_rows:
        raise SystemExit("duplicate pair_id across inputs")
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)
    print(f"wrote {table.num_rows} scores to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "paths", type=Path, nargs="+", help="pairs scores | --merge inputs"
    )
    parser.add_argument(
        "--merge", type=Path, metavar="OUT", help="concatenate score files"
    )
    parser.add_argument("--shard", default="0/1", help="K/N: score shard K of N")
    parser.add_argument(
        "--batch-tokens",
        type=int,
        default=2048,
        help="padded subtokens per batch (2048 fits 4 GB)",
    )
    parser.add_argument(
        "--chunk-pairs", type=int, default=2000, help="pairs per resume part"
    )
    parser.add_argument("--limit", type=int, help="first N pairs only (smoke)")
    parser.add_argument(
        "--per-pair", action="store_true", help="one call per pair (old path)"
    )
    args = parser.parse_args()
    if args.merge:
        merge(args.merge, args.paths)
        return
    if len(args.paths) != 2:
        parser.error("expected: pairs scores")
    pairs_path, scores_path = args.paths
    shard, shards = map(int, args.shard.split("/"))

    pairs = pq.read_table(pairs_path).to_pylist()[: args.limit]
    pairs = [row for row in pairs if window_shard(row["window"], shards) == shard]
    parts = scores_path.with_name(scores_path.name + ".parts")
    parts.mkdir(parents=True, exist_ok=True)
    done = {
        pair_id
        for part in parts.glob("part-*.parquet")
        for pair_id in pq.read_table(part, columns=["pair_id"])
        .column("pair_id")
        .to_pylist()
    }
    todo = [row for row in pairs if row["pair_id"] not in done]

    nlp = spacy.blank("en")  # tokenizer only
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GLiREL.from_pretrained(MODEL).to(device)
    model.eval()
    print(f"{len(pairs)} pairs (shard {args.shard}), {len(done)} done, on {device}")

    pending: list[dict[str, Any]] = []
    with torch.inference_mode(), tqdm(total=len(todo)) as progress:
        for rows in score_all(
            model, nlp, todo, per_pair=args.per_pair, budget=args.batch_tokens
        ):
            pending += rows
            progress.update(len(rows))
            if len(pending) >= args.chunk_pairs:
                write_part(parts, pending)
                pending = []
    if pending:
        write_part(parts, pending)

    table = pa.concat_tables(
        pq.read_table(p) for p in sorted(parts.glob("part-*.parquet"))
    )
    by_id = dict(
        zip(table.column("pair_id").to_pylist(), table.to_pylist(), strict=True)
    )
    rows = [by_id[row["pair_id"]] for row in pairs]
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCORES_SCHEMA), scores_path)
    shutil.rmtree(parts)
    print(f"wrote {len(rows)} scores to {scores_path}")


if __name__ == "__main__":
    main()
