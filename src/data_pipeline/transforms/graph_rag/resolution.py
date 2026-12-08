"""Entity resolution of relation claims (spec step 6).

Every claim side gets a key: its gazetteer `entity_id` when linked, else a
provisional `ent:<type>:<normalized name>` (persons scoped to the filer,
`ent:person:<cik>:<name>`; risk codes `risk:<code>`). Keys of the same type
whose names match are merged:

- Company/Product keys: Splink (Fellegi-Sunter, DuckDB) over one record per
  (key, normalized name), linked keys included as merge targets. Blocking on
  type + name prefix; comparisons: name (exact, Jaro-Winkler), filers that
  mention it (shared filer). u from random sampling, m from EM. Pairs at
  `MATCH_THRESHOLD` or above merge; pairs in [`BAND_LOW`, `MATCH_THRESHOLD`)
  merge only when `adjudicate` says so. Below `MIN_SPLINK_RECORDS` records
  (too few to train) only exact normalized names merge.
- Every other type: provisional keys are already exact-name groups.

Clusters never hold two different `cik:` IDs, nor the two sides of a
`split` override; a cluster with a `cik:` ID keeps it as its final ID.
`merge` overrides are applied last.
"""

from __future__ import annotations

import csv
import logging
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from splink import Linker, SettingsCreator, block_on
from splink import comparison_library as cl
from splink.backends.duckdb import DuckDBAPI
from splink.internals.exceptions import EMTrainingException

from src.data_pipeline.transforms.graph_rag.schema import REPOSITORY_ROOT
from src.rag_engine.retrieval.companies import normalize_name
from src.utils.logger import get_logger

logger = get_logger(__name__)

OVERRIDES_PATH = REPOSITORY_ROOT / "config" / "graph_rag_layer2_overrides.csv"
MATCH_THRESHOLD = 0.9
BAND_LOW = 0.5
MIN_SPLINK_RECORDS = 100
SPLINK_TYPES = frozenset(("Company", "Product"))
NAME_PREFIX_CHARS = 4
SPLINK_SEED = 7

Side = Literal["subject", "object"]
Claim = Mapping[str, Any]


@dataclass(frozen=True)
class MergeCandidate:
    """A scored pair of keys (names normalized) of one node type."""

    left: str
    right: str
    left_name: str
    right_name: str
    node_type: str
    probability: float


Adjudicator = Callable[[MergeCandidate], bool]


@dataclass
class Resolution:
    mapping: dict[str, str]  # key -> final entity_id
    entities: list[dict[str, Any]]  # ENTITIES_SCHEMA rows
    aliases: list[dict[str, Any]]  # ENTITY_ALIASES_SCHEMA rows
    merges: list[MergeCandidate] = field(default_factory=list)  # applied, for review


def is_edge_claim(claim: Claim) -> bool:
    """A relation claim that passed validation and was not refuted by verify."""

    return (
        claim["verdict"] == "relation"
        and claim.get("reject_reason") is None
        and claim.get("verified") is not False
        and claim.get("object_type") is not None
    )


def _normalized(text: str) -> str:
    return normalize_name(text) or " ".join(text.lower().split())


def mention_key(claim: Claim, side: Side) -> str:
    """The linked or provisional ID of one side of a claim."""

    linked = claim[f"{side}_entity_id"]
    if linked:
        return str(linked)
    text = str(claim[f"{side}_text"]).strip()
    node_type = str(claim[f"{side}_type"])
    if node_type == "RiskCategory":
        return f"risk:{text}"
    name = _normalized(text)
    if node_type == "Person":
        return f"ent:person:{claim['cik']}:{name}"
    return f"ent:{node_type.lower()}:{name}"


@dataclass
class _Seen:
    types: Counter[str] = field(default_factory=Counter)
    surfaces: Counter[str] = field(default_factory=Counter)
    names: set[str] = field(default_factory=set)
    filers: set[str] = field(default_factory=set)

    @property
    def node_type(self) -> str:
        return min(self.types, key=lambda t: (-self.types[t], t))


# Implicit filer (signature pages) and pronoun forms: not names or aliases.
SELF_REFERENCES = frozenset({"", "we", "us", "our", "the company", "company"})


def _collect(claims: Iterable[Claim]) -> dict[str, _Seen]:
    seen: dict[str, _Seen] = defaultdict(_Seen)
    for claim in claims:
        if not is_edge_claim(claim):
            continue
        for side in ("subject", "object"):
            item = seen[mention_key(claim, side)]
            text = str(claim[f"{side}_text"]).strip()
            item.types[str(claim[f"{side}_type"])] += 1
            if text.lower() not in SELF_REFERENCES:  # not names of the filer
                item.surfaces[text] += 1
                item.names.add(_normalized(text))
            item.filers.add(str(claim["cik"]))
    return dict(seen)


def _records(seen: Mapping[str, _Seen]) -> list[dict[str, Any]]:
    rows = [
        {
            "key": key,
            "node_type": item.node_type,
            "name": name,
            "name_prefix": name[:NAME_PREFIX_CHARS],
            "filers": sorted(item.filers),
        }
        for key, item in sorted(seen.items())
        if item.node_type in SPLINK_TYPES
        for name in sorted(item.names)
    ]
    return [{"unique_id": i, **row} for i, row in enumerate(rows)]


def _exact_pairs(records: Sequence[Mapping[str, Any]]) -> list[MergeCandidate]:
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    for record in records:
        groups[record["node_type"], record["name"]].add(record["key"])
    return [
        MergeCandidate(left, right, name, name, node_type, 1.0)
        for (node_type, name), keys in sorted(groups.items())
        for left in sorted(keys)
        for right in sorted(keys)
        if left < right
    ]


def _splink_pairs(records: Sequence[Mapping[str, Any]]) -> list[MergeCandidate]:
    settings = SettingsCreator(
        link_type="dedupe_only",
        comparisons=[
            cl.JaroWinklerAtThresholds("name", [0.95, 0.88]),
            cl.ArrayIntersectAtSizes("filers", [1]),
        ],
        blocking_rules_to_generate_predictions=[block_on("node_type", "name_prefix")],
        additional_columns_to_retain=["key", "node_type"],
    )
    db_api = DuckDBAPI()
    linker = Linker(db_api.register(list(records)), settings, log_level=logging.WARNING)
    linker.training.estimate_u_using_random_sampling(max_pairs=5e6, seed=SPLINK_SEED)
    try:
        linker.training.estimate_parameters_using_expectation_maximisation(
            block_on("node_type", "name_prefix"),
            record_sample_proportion=1.0,
            # The prior then fits the blocked pairs predict scores.
            populate_probability_two_random_records_match_from_trained_values=True,
        )
    except EMTrainingException as error:
        logger.warning(
            "graph_rag_resolution_untrained",
            records=len(records),
            error=str(error).splitlines()[0],
        )
        return []
    scored = linker.inference.predict(threshold_match_probability=BAND_LOW)
    best: dict[tuple[str, str], MergeCandidate] = {}
    for row in scored.as_record_list():
        pair = sorted(((row["key_l"], row["name_l"]), (row["key_r"], row["name_r"])))
        (left, left_name), (right, right_name) = pair
        if left == right:
            continue
        candidate = MergeCandidate(
            left,
            right,
            left_name,
            right_name,
            row["node_type_l"],
            float(row["match_probability"]),
        )
        current = best.get((left, right))
        if current is None or candidate.probability > current.probability:
            best[left, right] = candidate
    return list(best.values())


def score_pairs(records: Sequence[Mapping[str, Any]]) -> list[MergeCandidate]:
    """Key pairs with a match probability of at least `BAND_LOW`; equal
    normalized names always score 1."""

    pairs = _exact_pairs(records)
    if len(records) >= MIN_SPLINK_RECORDS:
        exact = {(c.left, c.right) for c in pairs}
        pairs += [c for c in _splink_pairs(records) if (c.left, c.right) not in exact]
    return pairs


def read_overrides(path: Path = OVERRIDES_PATH) -> list[tuple[str, str, str]]:
    """(left, right, decision) rows; decision is `merge` or `split`."""

    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [
            (row["left"].strip(), row["right"].strip(), row["decision"].strip())
            for row in csv.DictReader(handle)
        ]
    bad = [row for row in rows if row[2] not in ("merge", "split")]
    if bad:
        raise ValueError(f"{path}: decision must be merge or split: {bad[:3]}")
    return rows


class _Clusters:
    """Union-find whose unions refuse two `cik:` IDs or a split pair."""

    def __init__(self, keys: Iterable[str], splits: Iterable[tuple[str, str]]):
        self.members: dict[str, set[str]] = {key: {key} for key in keys}
        self.root = {key: key for key in self.members}
        self.splits = {frozenset(pair) for pair in splits}

    def find(self, key: str) -> str:
        while self.root[key] != key:
            key = self.root[key]
        return key

    def union(self, left: str, right: str) -> bool:
        a, b = self.find(left), self.find(right)
        if a == b:
            return False
        joined = self.members[a] | self.members[b]
        if len({key for key in joined if key.startswith("cik:")}) > 1:
            return False
        if any(
            frozenset((x, y)) in self.splits
            for x in self.members[a]
            for y in self.members[b]
        ):
            return False
        a, b = sorted((a, b))
        self.root[b] = a
        self.members[a] = joined
        del self.members[b]
        return True


def _final_id(keys: set[str], seen: Mapping[str, _Seen]) -> str:
    """A `cik:` ID, else another linked ID, else the most-mentioned key."""

    ciks = sorted(key for key in keys if key.startswith("cik:"))
    if ciks:
        return ciks[0]
    linked = sorted(key for key in keys if not key.startswith(("ent:", "risk:")))
    if linked:
        return linked[0]
    return min(keys, key=lambda k: (-sum(seen[k].surfaces.values()), k))


def resolve(
    claims: Iterable[Claim],
    *,
    adjudicate: Adjudicator | None = None,
    overrides_path: Path = OVERRIDES_PATH,
) -> Resolution:
    """Map every key of the edge claims to its final entity_id."""

    seen = _collect(claims)
    overrides = read_overrides(overrides_path)
    clusters = _Clusters(
        seen,
        ((l, r) for l, r, d in overrides if d == "split" and l in seen and r in seen),
    )
    merges: list[MergeCandidate] = []
    for candidate in sorted(
        score_pairs(_records(seen)), key=lambda c: (-c.probability, c.left, c.right)
    ):
        accepted = candidate.probability >= MATCH_THRESHOLD or (
            adjudicate is not None
            and candidate.probability >= BAND_LOW
            and adjudicate(candidate)
        )
        if accepted and clusters.union(candidate.left, candidate.right):
            merges.append(candidate)
    for left, right, decision in overrides:
        if decision == "merge" and left in seen and right in seen:
            node_type = seen[left].node_type
            if clusters.union(left, right):
                merges.append(MergeCandidate(left, right, left, right, node_type, 1.0))

    mapping: dict[str, str] = {}
    entities: list[dict[str, Any]] = []
    aliases: list[dict[str, Any]] = []
    for keys in clusters.members.values():
        entity_id = _final_id(keys, seen)
        types: Counter[str] = Counter()
        surfaces: Counter[str] = Counter()
        for key in keys:
            mapping[key] = entity_id
            types.update(seen[key].types)
            surfaces.update(seen[key].surfaces)
        entities.append(
            {
                "entity_id": entity_id,
                "node_type": min(types, key=lambda t: (-types[t], t)),
                "name": min(surfaces, key=lambda s: (-surfaces[s], s))
                if surfaces
                else entity_id,
                "cik": entity_id.removeprefix("cik:")
                if entity_id.startswith("cik:")
                else None,
            }
        )
        aliases += [
            {"entity_id": entity_id, "alias": alias} for alias in sorted(surfaces)
        ]
    entities.sort(key=lambda row: row["entity_id"])
    aliases.sort(key=lambda row: (row["entity_id"], row["alias"]))
    return Resolution(dict(sorted(mapping.items())), entities, aliases, merges)
