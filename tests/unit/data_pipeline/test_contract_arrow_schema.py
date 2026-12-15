from __future__ import annotations

from datetime import date
from typing import Literal

import pyarrow as pa
import pytest
from pydantic import AwareDatetime, Field, NaiveDatetime

from src.data_pipeline.contracts.ingestion import INT32_MAX, ContractModel, arrow_schema


class _Row(ContractModel):
    name: str
    kind: Literal["a", "b"]
    ordinal: int = Field(ge=1, le=INT32_MAX)
    offset: int = Field(ge=0)
    note: str | None
    flag: bool | None
    day: date
    seen_at: AwareDatetime
    accepted_at: NaiveDatetime | None
    tags: tuple[str, ...]
    attributes: dict[str, str]


def test_arrow_schema_follows_the_model_field_by_field() -> None:
    assert arrow_schema(_Row) == pa.schema(
        [
            pa.field("name", pa.string(), nullable=False),
            pa.field("kind", pa.string(), nullable=False),
            pa.field("ordinal", pa.int32(), nullable=False),
            pa.field("offset", pa.int64(), nullable=False),
            pa.field("note", pa.string(), nullable=True),
            pa.field("flag", pa.bool_(), nullable=True),
            pa.field("day", pa.date32(), nullable=False),
            pa.field("seen_at", pa.timestamp("us", tz="UTC"), nullable=False),
            pa.field("accepted_at", pa.timestamp("us"), nullable=True),
            pa.field("tags", pa.list_(pa.string()), nullable=False),
            pa.field("attributes", pa.map_(pa.string(), pa.string()), nullable=False),
        ]
    )


def test_arrow_schema_rejects_types_without_a_rule() -> None:
    class _Vector(ContractModel):
        values: list[float]

    with pytest.raises(TypeError, match="float"):
        arrow_schema(_Vector)
