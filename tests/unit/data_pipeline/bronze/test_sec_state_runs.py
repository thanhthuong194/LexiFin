from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from src.data_pipeline.contracts.ingestion import IngestionRequest, IngestionRunRecord
from src.data_pipeline.pipelines import sec_state
from src.data_pipeline.pipelines.sec_state import load_usable_runs

pytestmark = pytest.mark.unit


class _Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def warning(self, event: str, **kwargs: Any) -> None:
        self.events.append((event, kwargs))


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    recorder = _Recorder()
    monkeypatch.setattr(sec_state, "logger", recorder)
    return recorder


def _run(run_id: str, company_limit: int, hour: int) -> dict[str, Any]:
    record = IngestionRunRecord(
        run_id=run_id,
        request=IngestionRequest(
            company_limit=company_limit, as_of_date=date(2026, 1, 31)
        ),
        universe_snapshot_id="snapshot",
        input_hashes={},
        status="completed",
        started_at=datetime(2026, 1, 31, hour, tzinfo=UTC),
        finished_at=datetime(2026, 1, 31, hour, 30, tzinfo=UTC),
    )
    return record.model_dump(mode="json")


def _write(runs_dir: Path, name: str, payload: object | str) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = runs_dir / f"run_{name}.json"
    text = payload if isinstance(payload, str) else json.dumps(payload)
    path.write_text(text, encoding="utf-8")
    return path


def test_invalid_run_of_other_limit_is_skipped_with_warning(
    tmp_path: Path, log: _Recorder
) -> None:
    _write(tmp_path, "a", _run("a", 5, 1))
    broken = _run("b", 10, 2)
    broken["status"] = "exploded"
    bad = _write(tmp_path, "b", broken)
    _write(tmp_path, "c", _run("c", 10, 3))

    runs = load_usable_runs(tmp_path, 5)

    assert [run.run_id for run in runs] == ["a"]
    assert log.events == [
        (
            "sec_run_metadata_invalid_skipped",
            {
                "path": str(bad),
                "run_company_limit": 10,
                "company_limit": 5,
                "errors": 1,
            },
        )
    ]


def test_valid_runs_of_other_limit_are_skipped_silently(
    tmp_path: Path, log: _Recorder
) -> None:
    _write(tmp_path, "a", _run("a", 5, 1))
    _write(tmp_path, "b", _run("b", 10, 2))

    assert [run.run_id for run in load_usable_runs(tmp_path, 10)] == ["b"]
    assert log.events == []


def test_invalid_run_of_same_limit_raises(tmp_path: Path, log: _Recorder) -> None:
    _write(tmp_path, "a", _run("a", 5, 1))
    broken = _run("b", 5, 2)
    del broken["universe_snapshot_id"]
    bad = _write(tmp_path, "b", broken)

    with pytest.raises(ValueError, match="Invalid SEC run metadata") as error:
        load_usable_runs(tmp_path, 5)
    assert str(error.value) == f"Invalid SEC run metadata: {bad}"
    # Another limit does not read that file's contents beyond its limit.
    assert load_usable_runs(tmp_path, 10) == ()


def test_limit_coerced_like_the_contract_counts_as_same_limit(
    tmp_path: Path, log: _Recorder
) -> None:
    broken = _run("b", 5, 2)
    broken["request"]["company_limit"] = "5"
    broken["status"] = "exploded"
    _write(tmp_path, "b", broken)

    with pytest.raises(ValueError, match="Invalid SEC run metadata"):
        load_usable_runs(tmp_path, 5)


@pytest.mark.parametrize(
    "contents",
    [
        '{"run_id": "torn", "request": {"company_li',
        "[]",
        '{"run_id": "x"}',
        '{"request": {"company_limit": "many"}}',
        '{"request": {"company_limit": null}}',
    ],
    ids=["torn_json", "not_object", "no_request", "bad_limit", "null_limit"],
)
def test_run_whose_limit_cannot_be_read_raises_for_every_limit(
    tmp_path: Path, log: _Recorder, contents: str
) -> None:
    _write(tmp_path, "a", _run("a", 5, 1))
    _write(tmp_path, "b", contents)

    for limit in (5, 10):
        with pytest.raises(ValueError, match="Invalid SEC run metadata"):
            load_usable_runs(tmp_path, limit)


def test_undecodable_run_file_raises(tmp_path: Path, log: _Recorder) -> None:
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "run_b.json").write_bytes(b"\xff\xfe{")

    with pytest.raises(ValueError, match="Invalid SEC run metadata"):
        load_usable_runs(tmp_path, 10)
