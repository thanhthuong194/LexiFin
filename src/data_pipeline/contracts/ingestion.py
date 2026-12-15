from __future__ import annotations

import types
from datetime import date, datetime
from typing import Any, Literal, Union, get_args, get_origin

import pyarrow as pa
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, NaiveDatetime

INT32_MAX = 2**31 - 1

FormType = Literal["10-K", "10-Q", "8-K"]

ArtifactRole = Literal[
    "full_submission",
    "primary_document",
]

FilingStatus = Literal["success", "failed"]

MembershipStatus = Literal[
    "new",
    "unchanged",
    "exited",
    "reentered",
]

RunStatus = Literal[
    "running",
    "completed",
    "partial",
    "failed",
]


class ContractModel(BaseModel):
    """Base model that rejects fields outside the declared contract."""

    model_config = ConfigDict(extra="forbid")


def arrow_schema(model: type[BaseModel]) -> pa.Schema:
    """The Arrow schema of a contract model, one field per model field in order.

    `X | None` is nullable. `int` is int32 when it declares `le <= INT32_MAX`,
    else int64; `AwareDatetime` is UTC microseconds, `NaiveDatetime` naive
    microseconds; `Literal` is string; `list`/`tuple` is a list, `dict` a map.
    """

    return pa.schema(
        [
            pa.field(
                name,
                _arrow_type(info.annotation, info.metadata),
                nullable=_is_optional(info.annotation),
            )
            for name, info in model.model_fields.items()
        ]
    )


def _is_optional(annotation: Any) -> bool:
    return get_origin(annotation) in (Union, types.UnionType) and type(None) in (
        get_args(annotation)
    )


_PLAIN_TYPES: dict[Any, pa.DataType] = {
    str: pa.string(),
    bool: pa.bool_(),
    date: pa.date32(),
    AwareDatetime: pa.timestamp("us", tz="UTC"),
    NaiveDatetime: pa.timestamp("us"),
}


def _arrow_type(annotation: Any, metadata: list[Any]) -> pa.DataType:
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in (Union, types.UnionType):
        (inner,) = [arg for arg in args if arg is not type(None)]
        return _arrow_type(inner, metadata)
    if origin is Literal:
        return pa.string()
    if origin in (list, tuple, dict):
        items = [_arrow_type(arg, []) for arg in args if arg is not Ellipsis]
        return pa.map_(*items) if origin is dict else pa.list_(items[0])
    if annotation is int:
        limits = [m.le for m in metadata if getattr(m, "le", None) is not None]
        return pa.int32() if limits and limits[0] <= INT32_MAX else pa.int64()
    if annotation not in _PLAIN_TYPES:
        raise TypeError(f"no Arrow type for {annotation!r}")
    return _PLAIN_TYPES[annotation]


class IngestionRequest(ContractModel):
    """Parameters defining one SEC ingestion run."""

    company_limit: int = Field(ge=1, le=500)
    as_of_date: date
    lookback_years: int = Field(default=5, ge=1)
    forms: tuple[FormType, ...] = ("10-K", "10-Q", "8-K")


class UniverseMember(ContractModel):
    """One ranked company selected from an IVV holdings snapshot."""

    snapshot_id: str
    holdings_as_of_date: date
    rank: int = Field(ge=1)

    cik: str
    company_name: str
    primary_ticker: str
    ticker_aliases: tuple[str, ...]

    weight_pct: float = Field(ge=0)


class RawArtifact(ContractModel):
    """Metadata describing one raw filing file stored in Bronze."""

    role: ArtifactRole
    relative_path: str
    sha256: str
    size_bytes: int = Field(ge=0)


class FilingManifestEntry(ContractModel):
    """Manifest record for one downloaded or failed SEC filing."""

    run_id: str

    filing_id: str
    cik: str
    accession_number: str
    form: FormType
    filing_date: date | None = None

    status: FilingStatus
    artifacts: tuple[RawArtifact, ...] = ()
    error: str | None = None
    recorded_at: datetime


class CompanySyncResult(ContractModel):
    """Incremental ingestion result for one company in a run."""

    cik: str
    membership: MembershipStatus

    sync_from: date | None = None
    sync_to: date

    discovered: int = Field(default=0, ge=0)
    downloaded: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)

    duration_seconds: float = Field(default=0, ge=0)


class IngestionRunRecord(ContractModel):
    """Provenance, status, and metrics for one ingestion run."""

    run_id: str
    request: IngestionRequest

    universe_snapshot_id: str
    input_hashes: dict[str, str]
    code_version: str | None = None

    status: RunStatus
    started_at: datetime
    finished_at: datetime | None = None
    duration_seconds: float | None = None

    companies: tuple[CompanySyncResult, ...] = ()

    downloaded: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    downloaded_bytes: int = Field(default=0, ge=0)
