"""GraphRAG layer 2 run (docs/plans/graphrag_layer2_spec.md §4).

units -> mentions (cached in the work dir) -> pairs -> screen route ->
extract -> code checks -> verify -> Gold `graph_rag.claims` (appended per
batch, incremental by text unit) -> resolution -> edges -> audit.
"""

from __future__ import annotations

import json
import logging
import tomllib
from collections import deque
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.data_pipeline.contracts.graph_rag.layer2 import (
    MENTIONS_SCHEMA,
    ClaimDraft,
    Mention,
    Pair,
)
from src.data_pipeline.pipelines.graph_rag.layer1 import register_tables
from src.data_pipeline.storage.graph_rag.tables import (
    CLAIMS,
    LAYER2_REBUILT,
    LAYER2_TABLES,
    replace_tables,
)
from src.data_pipeline.storage.iceberg import (
    iter_rows,
    open_gold_catalog,
    open_silver_catalog_read_only,
)
from src.data_pipeline.transforms.graph_rag.chat_pool import timed_out
from src.data_pipeline.transforms.graph_rag.edges import build_edges
from src.data_pipeline.transforms.graph_rag.extraction import (
    PROMPTS,
    MissedPair,
    extract,
    extractor_version,
)
from src.data_pipeline.transforms.graph_rag.gazetteer import (
    Gazetteer,
    common_words,
    name_key,
)
from src.data_pipeline.transforms.graph_rag.inputs import (
    TextUnit,
    text_sha256,
    unit_texts,
)
from src.data_pipeline.transforms.graph_rag.mentions import NerModel, find_mentions
from src.data_pipeline.transforms.graph_rag.pairs import (
    candidate_pairs,
    signature_claims,
)
from src.data_pipeline.transforms.graph_rag.resolution import resolve
from src.data_pipeline.transforms.graph_rag.schema import SCHEMA_PATH, Layer2Schema
from src.data_pipeline.transforms.graph_rag.screen import (
    ScreenScore,
    route,
)
from src.data_pipeline.transforms.graph_rag.validation import oriented, reject_reason
from src.data_pipeline.transforms.graph_rag.verification import needs_verify, verify
from src.llm import ChatModel, LLMProviderError, LLMResponseError

LOGGER = logging.getLogger(__name__)
RISK_TAXONOMY_PATH = SCHEMA_PATH.parent / "graph_rag_risk_taxonomy.toml"
UNITS_PER_COMMIT = 25
MENTION_UNITS_PER_SHARD = 200
VERIFY_SEED = 7
# NER spans that name a body of the filer, not an entity of its own.
NER_STOPLIST = frozenset(
    {
        "board",
        "board of directors",
        "the board",
        "audit committee",
        "compensation committee",
        "codm",
        "chief operating decision maker",
        "management",
    }
)


def load_risk_codes(path: Path = RISK_TAXONOMY_PATH) -> dict[str, str]:
    """Reviewed taxonomy code -> definition; empty when not reviewed yet."""

    if not path.exists():
        return {}
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return {c["code"]: c["definition"] for c in data.get("codes", [])}


# Signature pages are not in Gold chunks (the chunker drops signature tables).
_SIGNATURE_SQL = """
SELECT f.cik, f.form, f.filing_id, f.filing_date,
       string_agg(b.text, '\n' ORDER BY b.block_ordinal) AS text
FROM sections s
JOIN content_blocks b ON b.section_id = s.section_id
JOIN filings f ON f.filing_id = s.filing_id
WHERE s.section_kind = 'signature' AND f.form = '10-K' AND f.cik IN ({ciks})
GROUP BY f.cik, f.form, f.filing_id, f.filing_date, s.section_id
"""


def signature_units(
    silver_dir: Path, ciks: Collection[str], names: Mapping[str, str]
) -> list[TextUnit]:
    """One unit per distinct 10-K signature section text of each filer."""

    if not ciks:
        return []
    con = duckdb.connect()
    with open_silver_catalog_read_only(silver_dir) as catalog:
        register_tables(
            con, catalog, "sec_filings", ("filings", "sections", "content_blocks")
        )
    listing = ", ".join(f"'{c}'" for c in sorted(ciks))
    rows = con.execute(_SIGNATURE_SQL.format(ciks=listing)).fetchall()
    units: dict[tuple[str, str], TextUnit] = {}
    for cik, form, filing_id, filing_date, text in sorted(rows, key=lambda r: r[3]):
        key = (cik, text_sha256(text))
        unit = units.get(key)
        if unit is None:
            unit = units[key] = TextUnit(
                cik=cik,
                text_sha256=key[1],
                text=text,
                company_name=names.get(cik, ""),
                form=form,
                filing_date=filing_date,
                fiscal_year=None,
                fiscal_period=None,
                section_topic="signatures",
                section_title="SIGNATURES",
            )
        unit.filing_ids.append(filing_id)
    return list(units.values())


def corpus_common_words(
    work_dir: Path, gold_dir: Path, schema: Layer2Schema
) -> frozenset[str]:
    """Common words of every unit of every filer (whatever --ciks or slice a
    run selects), computed once into `<work_dir>/mentions/common_words.txt`
    (deleting mentions/ resets both)."""

    path = work_dir / "mentions" / "common_words.txt"
    if not path.exists():
        words = common_words(unit_texts(gold_dir, schema))
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp")
        partial.write_text("".join(f"{w}\n" for w in sorted(words)), encoding="utf-8")
        partial.replace(path)
    lines = path.read_text(encoding="utf-8").split("\n")
    return frozenset(line for line in lines if line)


# Mentions: the slow step with GLiNER, cached in shards so a stop resumes.
class MentionCacheMismatch(RuntimeError):
    """The mention cache was written with another NER mode or config."""


class MentionCache:
    """Mentions per unit under `<work_dir>/mentions/`: shard Parquet files,
    `done.txt` (the unit keys whose mentions are written) and `ner.json`, the
    NER fingerprint they were computed with (one per cache, never mixed)."""

    def __init__(self, work_dir: Path) -> None:
        self.dir = work_dir / "mentions"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.done_path = self.dir / "done.txt"
        self.ner_path = self.dir / "ner.json"

    def done(self) -> set[str]:
        if not self.done_path.exists():
            return set()
        return set(self.done_path.read_text(encoding="utf-8").split())

    def pending(self, units: Sequence[TextUnit]) -> list[TextUnit]:
        done = self.done()
        return [u for u in units if _unit_id(u) not in done]

    def check_ner(self, ner: NerModel | None) -> None:
        """Record the NER fingerprint on first use; reject a different one."""

        wanted = ner_fingerprint(ner)
        if not self.ner_path.exists():
            if self.done_path.exists():
                raise MentionCacheMismatch(
                    f"{self.dir} has no {self.ner_path.name}: delete the dir, or "
                    f"write {json.dumps(wanted)} to it if that made the mentions"
                )
            self.ner_path.write_text(json.dumps(wanted), encoding="utf-8")
            return
        stored = json.loads(self.ner_path.read_text(encoding="utf-8"))
        if stored != wanted:
            raise MentionCacheMismatch(
                f"{self.dir} was computed with NER {stored}, this run uses "
                f"{wanted}: use another --work-dir or delete {self.dir}"
            )

    def write(self, units: Sequence[TextUnit], mentions: Sequence[Mention]) -> None:
        shard = len(list(self.dir.glob("part-*.parquet")))
        rows = [asdict(m) for m in mentions]
        table = pa.Table.from_pylist(rows, schema=MENTIONS_SCHEMA)
        pq.write_table(table, self.dir / f"part-{shard:05d}.parquet")
        with self.done_path.open("a", encoding="utf-8") as handle:
            handle.writelines(f"{_unit_id(u)}\n" for u in units)

    def read(self, wanted: Collection[str]) -> dict[str, list[Mention]]:
        """Mentions of the `wanted` unit keys. A unit's rows come from the
        first shard holding it: a stop between a shard and `done.txt` leaves
        that shard behind, and the rerun writes the same unit again."""

        found: dict[str, list[Mention]] = {key: [] for key in wanted}
        lookup = pa.array(list(found), pa.string())
        seen: set[str] = set()
        for path in sorted(self.dir.glob("part-*.parquet")):
            table = pq.read_table(path)
            keys = pc.binary_join_element_wise(table["cik"], table["text_sha256"], ":")
            rows = table.filter(pc.is_in(keys, value_set=lookup)).to_pylist()
            shard_keys = {f"{row['cik']}:{row['text_sha256']}" for row in rows}
            for row in rows:
                key = f"{row['cik']}:{row['text_sha256']}"
                if key not in seen:
                    found[key].append(Mention(**row))
            seen |= shard_keys
        for mentions in found.values():
            mentions.sort(key=lambda m: m.start)
        return found


def _unit_id(unit: TextUnit) -> str:
    return f"{unit.cik}:{unit.text_sha256}"


def ner_fingerprint(ner: NerModel | None) -> dict[str, Any]:
    if ner is None:
        return {"ner": False}
    return {"ner": True, **ner.config.metadata()}


def is_noise(mention: Mention, common: Collection[str]) -> bool:
    """An NER span naming no entity: a body of the filer (stoplist), a person
    "name" made only of ordinary words (`Chief Executive Officer`,
    `Plaintiffs`), or one ordinary plural word (`Customers`, `Actions`)."""

    if mention.source != "ner":
        return False
    if mention.text.lower() in NER_STOPLIST:
        return True
    words = name_key(mention.text).split()
    if mention.node_type == "Person" and all(w in common for w in words):
        return True
    return len(words) == 1 and words[0] in common and words[0].endswith("s")


def unit_mentions(
    units: Sequence[TextUnit],
    gazetteer: Gazetteer,
    ner: NerModel | None,
    cache: MentionCache,
    common: Collection[str] = (),
) -> dict[str, list[Mention]]:
    """Mentions of every unit, computing only units not in the cache; the
    noise filter runs on read, so changing it needs no new NER pass."""

    cache.check_ner(ner)
    todo = cache.pending(units)
    for start in range(0, len(todo), MENTION_UNITS_PER_SHARD):
        shard = todo[start : start + MENTION_UNITS_PER_SHARD]
        cache.write(shard, [m for u in shard for m in find_mentions(u, gazetteer, ner)])
        LOGGER.info(
            "graph_rag_layer2_mentions",
            extra={"units": start + len(shard), "todo": len(todo)},
        )
    found = cache.read({_unit_id(u) for u in units})
    return {
        key: [m for m in mentions if not is_noise(m, common)]
        for key, mentions in found.items()
    }


# Claims.
def claim_rows(
    unit: TextUnit,
    pair: Pair,
    draft: ClaimDraft,
    version: str,
) -> list[dict[str, Any]]:
    """CLAIMS_SCHEMA rows of one draft: one per risk code for a text item."""

    subject, obj = oriented(draft, pair)
    verdict = "rejected" if draft.reject_reason else draft.verdict
    base = {
        "pair_id": pair.pair_id,
        "cik": unit.cik,
        "text_sha256": unit.text_sha256,
        "item": pair.item,
        "verdict": verdict,
        "relation": draft.relation,
        "other_phrase": draft.other_phrase,
        "subject_text": subject.text or unit.company_name,
        "subject_type": subject.node_type,
        "subject_entity_id": subject.entity_id,
        "object_text": obj.text if obj is not None else None,
        "object_type": obj.node_type if obj is not None else None,
        "object_entity_id": obj.entity_id if obj is not None else None,
        "quote": draft.quote,
        "qualifiers_json": json.dumps(draft.qualifiers, sort_keys=True),
        "screen_relation": draft.screen_relation,
        "screen_score": draft.screen_score,
        "llm_called": draft.llm_called,
        "verified": draft.verified,
        "verify_reason": draft.verify_reason,
        "reject_reason": draft.reject_reason,
        "chunk_ids": unit.chunk_ids,
        "filing_ids": unit.filing_ids,
        "filing_date": unit.filing_date,
        "fiscal_year": unit.fiscal_year,
        "fiscal_period": unit.fiscal_period,
        "section_topic": unit.section_topic,
        "extractor_version": version,
    }
    if pair.item == "pair" or not draft.risk_codes:
        return [{**base, "claim_id": pair.pair_id}]
    return [
        {
            **base,
            "claim_id": f"{pair.pair_id}:{code}",
            "object_text": code,
            "object_type": "RiskCategory",
            "object_entity_id": f"risk:{code}",
        }
        for code in draft.risk_codes
    ]


@dataclass
class Run:
    """Where claims go, and the schema and models that build them."""

    gold_dir: Path
    work_dir: Path
    schema: Layer2Schema
    version: str  # extractor version stored on every claim
    extract: ChatModel | None
    verify: ChatModel | None = None
    risk_codes: Mapping[str, str] = field(default_factory=dict)
    screen_scores: Mapping[str, ScreenScore] = field(default_factory=dict)


@dataclass
class Counts:
    units: int = 0
    units_skipped: int = 0
    pairs: int = 0
    screen_dropped: int = 0
    screen_kept: int = 0
    llm_pairs: int = 0
    missed: int = 0
    rejected: int = 0
    verified: int = 0
    refuted: int = 0
    claims: int = 0
    units_failed: int = 0  # provider refused the unit (too large) or bad output
    stopped: str | None = None  # provider error that ended the run (quota…)

    def add(self, other: Counts) -> None:
        """Sum another unit's counts into these; the first stop wins."""

        for item in fields(self):
            if item.name != "stopped":
                total = getattr(self, item.name) + getattr(other, item.name)
                setattr(self, item.name, total)
        self.stopped = self.stopped or other.stopped


def unit_claims(
    unit: TextUnit,
    pairs: Sequence[Pair],
    rule_drafts: Sequence[tuple[Pair, ClaimDraft]],
    run: Run,
    counts: Counts,
) -> tuple[list[dict[str, Any]], list[MissedPair]]:
    """Every claim row of one unit (steps 3b–6) and the pairs the LLM says
    the mention step missed."""

    schema, risk_codes = run.schema, run.risk_codes

    by_id = {p.pair_id: p for p in pairs}
    drafts: list[tuple[Pair, ClaimDraft]] = list(rule_drafts)
    to_llm: list[Pair] = []
    for pair in pairs:
        decision, draft = route(
            run.screen_scores,
            pair,
            schema.screen,
            schema=schema,
            unit_text=unit.text,
        )
        if draft is not None:
            counts.screen_dropped += decision == "drop"
            counts.screen_kept += decision != "drop"
            drafts.append((pair, draft))
        else:
            to_llm.append(pair)
    missed: list[MissedPair] = []
    if to_llm:
        if run.extract is None:
            raise RuntimeError("pairs need the LLM tier but no extract model is set")
        counts.llm_pairs += len(to_llm)
        llm_drafts, missed = extract(
            run.extract, schema, unit, to_llm, risk_codes=risk_codes
        )
        drafts += [(by_id[d.pair_id], d) for d in llm_drafts]
    rows: list[dict[str, Any]] = []
    for pair, draft in drafts:
        draft.reject_reason = reject_reason(
            draft, pair, unit.text, schema, risk_codes.keys()
        )
        counts.rejected += draft.reject_reason is not None
        if (
            run.verify is not None
            and draft.reject_reason is None
            and needs_verify(draft, seed=VERIFY_SEED)
        ):
            relation = schema.relation(draft.relation or "")
            draft.verified, draft.verify_reason = verify(
                run.verify, draft, pair, unit.text, definition=relation.definition
            )
            counts.verified += 1
            counts.refuted += draft.verified is False
        rows += claim_rows(unit, pair, draft, run.version)
    return rows, missed


# Gold.
def _stored_claims(gold_dir: Path) -> list[dict[str, Any]]:
    return stored_tables(gold_dir)["claims"]


def _append_claims(gold_dir: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    with open_gold_catalog(gold_dir) as catalog:
        table, _ = CLAIMS.spec.open(catalog, gold_dir)
        table.append(pa.Table.from_pylist(list(rows), schema=CLAIMS.spec.arrow_schema))


TOO_LARGE = 413  # HTTP status of a request over the provider's size limit


class ExtractorVersionMismatch(RuntimeError):
    pass


type UnitResult = tuple[list[dict[str, Any]], list[MissedPair]]


def extract_claims(
    units: Sequence[TextUnit],
    signatures: Sequence[TextUnit],
    mentions: Mapping[str, list[Mention]],
    run: Run,
    *,
    workers: int = 1,
) -> Counts:
    """Append the claims of every unit not yet in Gold (steps 2–6). Units run
    on `workers` threads but are consumed and committed in order, so claims
    do not depend on the worker count."""

    stored = _stored_claims(run.gold_dir)
    if {r["extractor_version"] for r in stored} - {run.version}:
        raise ExtractorVersionMismatch(
            "graph_rag.claims was built by another extractor version: "
            "purge graph_rag.claims (open_gold_catalog) and rerun"
        )
    done = {f"{r['cik']}:{r['text_sha256']}" for r in stored}
    counts = Counts()
    # One company at a time, so a run cut short by quota leaves whole companies.
    todo = sorted(
        (u for u in (*signatures, *units) if _unit_id(u) not in done),
        key=lambda u: u.cik,
    )
    counts.units_skipped = len(units) + len(signatures) - len(todo)
    signature_ids = {_unit_id(u) for u in signatures}

    def work(unit: TextUnit) -> tuple[Counts, UnitResult | None]:
        unit_counts = Counts()
        result = _one_unit(
            unit,
            mentions,
            run,
            unit_counts,
            is_signature=_unit_id(unit) in signature_ids,
        )
        return unit_counts, result

    run.work_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    uncommitted = 0
    with (
        (run.work_dir / "missed_pairs.jsonl").open("a", encoding="utf-8") as log,
        closing(_in_order(todo, work, workers)) as results,
    ):
        for unit, (unit_counts, result) in results:
            counts.add(unit_counts)
            uncommitted += 1
            if result is not None:
                unit_rows, missed = result
                rows += unit_rows
                for item in missed:
                    record = {"unit": _unit_id(unit), **asdict(item)}
                    log.write(json.dumps(record) + "\n")
            if counts.stopped:
                break
            if uncommitted == UNITS_PER_COMMIT:
                _commit(run.gold_dir, rows, counts)
                rows, uncommitted = [], 0
    if uncommitted:
        _commit(run.gold_dir, rows, counts)
    if counts.stopped:
        LOGGER.warning("graph_rag_layer2_stopped", extra=asdict(counts))
    return counts


def _commit(gold_dir: Path, rows: Sequence[dict[str, Any]], counts: Counts) -> None:
    _append_claims(gold_dir, rows)
    counts.claims += len(rows)
    LOGGER.info("graph_rag_layer2_claims", extra=asdict(counts))


def _in_order[T, R](
    items: Sequence[T], work: Callable[[T], R], workers: int
) -> Generator[tuple[T, R]]:
    """(item, work(item)) in item order. One worker: computed lazily, one at a
    time. More: at most 2 × workers items in flight; closing the iterator
    cancels those not started and waits for the running ones."""

    if workers <= 1:
        for item in items:
            yield item, work(item)
        return
    with ThreadPoolExecutor(workers, thread_name_prefix="layer2-extract") as pool:
        pending: deque[tuple[T, Future[R]]] = deque()
        try:
            for item in items:
                pending.append((item, pool.submit(work, item)))
                if len(pending) >= 2 * workers:
                    first, future = pending.popleft()
                    yield first, future.result()
            while pending:
                first, future = pending.popleft()
                yield first, future.result()
        finally:
            for _, future in pending:
                future.cancel()


def _one_unit(
    unit: TextUnit,
    mentions: Mapping[str, list[Mention]],
    run: Run,
    counts: Counts,
    *,
    is_signature: bool,
) -> UnitResult | None:
    """Claim rows and missed pairs of one unit; None when the provider refused
    it (`counts.stopped` set when the run must stop)."""

    if is_signature:
        pairs: list[Pair] = []
        rule = signature_claims(unit)
    else:
        pairs = candidate_pairs(unit, mentions[_unit_id(unit)], run.schema)
        if not run.risk_codes:
            pairs = [p for p in pairs if p.item == "pair"]
        rule = []
    try:
        unit_rows, missed = unit_claims(unit, pairs, rule, run, counts)
    except LLMProviderError as error:
        if error.status_code != TOO_LARGE and not timed_out(error):
            counts.stopped = str(error)
            return None
        _unit_failed(unit, error, counts)
        return None
    except LLMResponseError as error:
        _unit_failed(unit, error, counts)
        return None
    counts.units += 1
    counts.pairs += len(pairs) + len(rule)
    counts.missed += len(missed)
    return unit_rows, missed


def _unit_failed(unit: TextUnit, error: Exception, counts: Counts) -> None:
    """Skip a unit the provider cannot take; the next run retries it."""

    counts.units_failed += 1
    LOGGER.warning(
        "graph_rag_layer2_unit_failed",
        extra={"unit": _unit_id(unit), "error": str(error)[:300]},
    )


def rebuild_graph(
    gold_dir: Path, schema: Layer2Schema
) -> dict[str, list[dict[str, Any]]]:
    """Resolve entities and build edges from every stored claim, then replace
    the three rebuilt tables (step 7). Returns all four tables' rows."""

    claims = _stored_claims(gold_dir)
    resolution = resolve(claims)
    tables = {
        "claims": claims,
        "entities": resolution.entities,
        "entity_aliases": resolution.aliases,
        "edges": build_edges(claims, resolution.mapping, schema=schema),
    }
    data = {
        t.name: pa.Table.from_pylist(tables[t.name], schema=t.spec.arrow_schema)
        for t in LAYER2_REBUILT
    }
    replace_tables(gold_dir, LAYER2_REBUILT, data)
    return tables


def stored_tables(gold_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Rows of the four layer-2 tables (empty when a table is missing)."""

    tables: dict[str, list[dict[str, Any]]] = {}
    with open_gold_catalog(gold_dir) as catalog:
        for spec, name in ((t.spec, t.name) for t in LAYER2_TABLES):
            tables[name] = (
                list(iter_rows(catalog.load_table(spec.identifier)))
                if catalog.table_exists(spec.identifier)
                else []
            )
    return tables


def current_version(extract_model: str) -> str:
    """The extractor version of this run's schema, prompts, risk taxonomy and
    extract model; verify is recorded per row (`verified` null when not
    checked)."""

    taxonomy = (
        RISK_TAXONOMY_PATH.read_text(encoding="utf-8")
        if RISK_TAXONOMY_PATH.exists()
        else ""
    )
    return extractor_version(SCHEMA_PATH, [*PROMPTS, taxonomy], [extract_model])
