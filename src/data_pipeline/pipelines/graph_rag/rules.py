"""Layer-1 rules from `config/graph_rag_layer1.toml` and the geography names CSV."""

from __future__ import annotations

import csv
import re
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
RULES_PATH = REPOSITORY_ROOT / "config" / "graph_rag_layer1.toml"
GEO_NAMES_PATH = REPOSITORY_ROOT / "config" / "graph_rag_geo_names.csv"

# Normalized XBRL unit expressions (xbrl_units.normalized_expression).
_ISO = "{http://www.xbrl.org/2003/iso4217}USD"
_SHARES = "{http://www.xbrl.org/2003/instance}shares"
UNIT_EXPRESSIONS = {
    "USD": _ISO,
    "USD/shares": f"({_ISO})/({_SHARES})",
    "shares": _SHARES,
}


def _regex(pattern: str) -> str:
    try:
        re.compile(pattern)
    except re.error as error:
        raise ValueError(f"bad regex {pattern!r}: {error}") from error
    return pattern


class _Rule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Axis(_Rule):
    axis: str
    label: str
    edge: str


class Role(_Rule):
    role: Literal["aggregate", "anonymous", "class"]
    labels: tuple[str, ...]
    pattern: str

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, pattern: str) -> str:
        return _regex(pattern)


class Exchange(_Rule):
    """A DEI exchange code and the regex (case-insensitive) on the cover-page text."""

    code: str
    name: str
    pattern: str

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, pattern: str) -> str:
        return _regex(pattern)


class Metric(_Rule):
    metric: str
    concepts: tuple[str, ...]
    unit: Literal["USD", "USD/shares", "shares"]
    period: Literal["duration", "instant"]


class Layer1Rules(_Rule):
    axes: tuple[Axis, ...]
    roles: tuple[Role, ...]
    metrics: tuple[Metric, ...]
    exchanges: tuple[Exchange, ...]
    # (vocabulary, code) -> display name, for country and US state codes.
    geo_names: dict[tuple[str, str], str]


def load_rules(
    rules_path: Path = RULES_PATH, geo_names_path: Path = GEO_NAMES_PATH
) -> Layer1Rules:
    """Read and validate the rules; unknown keys or bad values raise."""

    document = tomllib.loads(rules_path.read_text(encoding="utf-8"))
    with geo_names_path.open(encoding="utf-8", newline="") as stream:
        names = {
            (r["vocabulary"], r["code"]): r["name"] for r in csv.DictReader(stream)
        }
    rules = Layer1Rules(**document, geo_names=names)
    labels = [axis.label for axis in rules.axes]
    if len(set(labels)) != len(labels):
        raise ValueError("each axis needs its own label")
    metrics = [metric.metric for metric in rules.metrics]
    if len(set(metrics)) != len(metrics):
        raise ValueError("metric names must be unique")
    codes = [exchange.code for exchange in rules.exchanges]
    if len(set(codes)) != len(codes):
        raise ValueError("exchange codes must be unique")
    return rules
