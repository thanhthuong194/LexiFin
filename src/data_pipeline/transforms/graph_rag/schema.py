"""Layer-2 schema and input rules from `config/graph_rag_layer2.toml`."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, model_validator

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
SCHEMA_PATH = REPOSITORY_ROOT / "config" / "graph_rag_layer2.toml"


def _regex(pattern: str) -> str:
    try:
        re.compile(pattern)
    except re.error as error:
        raise ValueError(f"bad regex {pattern!r}: {error}") from error
    return pattern


# A string that must compile as a regex ("bad regex ..." otherwise).
Regex = Annotated[str, AfterValidator(_regex)]


class _Rule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Sections(_Rule):
    core: tuple[str, ...]
    filtered: tuple[str, ...]


class Screen(_Rule):
    """GLiREL screen routing: best score below `drop_below` -> none; at or
    above `keep_above` -> kept without the LLM; between -> LLM tier."""

    drop_below: float
    keep_above: float

    @model_validator(mode="after")
    def _ordered(self) -> Screen:
        if not 0 <= self.drop_below <= self.keep_above <= 1:
            raise ValueError("need 0 <= drop_below <= keep_above <= 1")
        return self


class NodeType(_Rule):
    name: str
    description: str


class Relation(_Rule):
    name: str
    subject: tuple[str, ...]
    object: tuple[str, ...]
    # "pair": one verdict per (subject mention, object mention); "text": one
    # per text (EXPOSED_TO: the filer and the risk codes the text states).
    item: Literal["pair", "text"] = "pair"
    symmetric: bool = False
    qualifiers: tuple[str, ...]
    definition: str
    example: str
    counterexample: str
    keywords: tuple[Regex, ...]
    # Rows of docs/plans/graphrag_layer2_schema_derivation.md generating it.
    sources: tuple[str, ...]

    def admits(self, subject_type: str | None, object_type: str | None) -> bool:
        """Domain/range admit the two types (either way round when symmetric)."""

        forward = subject_type in self.subject and object_type in self.object
        backward = object_type in self.subject and subject_type in self.object
        return forward or (self.symmetric and backward)


class Layer2Schema(_Rule):
    pair_window_sentences: int
    sections: Sections
    screen: Screen
    node_types: tuple[NodeType, ...]
    relations: tuple[Relation, ...]

    @model_validator(mode="after")
    def _consistent(self) -> Layer2Schema:
        nodes = [node.name for node in self.node_types]
        names = [relation.name for relation in self.relations]
        if len(set(nodes)) != len(nodes) or len(set(names)) != len(names):
            raise ValueError("node type and relation names must be unique")
        for relation in self.relations:
            unknown = set(relation.subject + relation.object) - set(nodes)
            if unknown:
                raise ValueError(f"{relation.name}: unknown node types {unknown}")
            if not relation.sources:
                raise ValueError(f"{relation.name}: no derivation source")
        if set(self.sections.core) & set(self.sections.filtered):
            raise ValueError("a section is either core or filtered")
        return self

    def relation(self, name: str) -> Relation:
        return next(r for r in self.relations if r.name == name)

    def allowed(self, subject_type: str, object_type: str) -> tuple[str, ...]:
        """Pair relations whose domain/range admit the two types, either way
        round for symmetric ones."""

        return tuple(
            r.name
            for r in self.relations
            if r.item == "pair" and r.admits(subject_type, object_type)
        )

    def keyword_pattern(self) -> re.Pattern[str]:
        """Any relation keyword, case-insensitive (filtered sections)."""

        keywords = [k for r in self.relations for k in r.keywords]
        return re.compile("|".join(f"(?:{k})" for k in keywords), re.IGNORECASE)


def load_schema(path: Path = SCHEMA_PATH) -> Layer2Schema:
    """Read and validate the schema; unknown keys or bad values raise."""

    return Layer2Schema(**tomllib.loads(path.read_text(encoding="utf-8")))
