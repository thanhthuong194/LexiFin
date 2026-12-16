from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from src.rag_engine.retrieval import factory
from src.rag_engine.retrieval.graph_facts import Layer1Graph
from src.rag_engine.retrieval.metrics import MetricTable
from src.rag_engine.retrieval.retriever import Models
from src.rag_engine.universe import CompanyProfile

pytestmark = pytest.mark.unit

GRAPH: Any = object()
TABLE: Any = object()


def _parse(monkeypatch: pytest.MonkeyPatch, *argv: str) -> argparse.Namespace:
    monkeypatch.setattr(factory, "qdrant_url_default", lambda: "http://qdrant")
    parser = argparse.ArgumentParser()
    factory.add_retriever_arguments(parser)
    return parser.parse_args(["--no-llm", "--no-rerank", *argv])


@dataclass
class _FakeRetriever:
    client: Any
    servers: Models
    settings: Any = None
    today: Any = None
    notes: list[str] = field(default_factory=list)
    text_search: bool = True


def _build(
    monkeypatch: pytest.MonkeyPatch, *argv: str
) -> tuple[_FakeRetriever, list[tuple[str, Any]]]:
    args = _parse(monkeypatch, *argv)
    loaded: list[tuple[str, Any]] = []
    profiles = {"1": CompanyProfile("1", "ALPHA CORP", ("ALP",), "Energy", 1.0, 1)}

    def universe(path: Path) -> dict[str, CompanyProfile]:
        loaded.append(("universe", path))
        return profiles

    def layer1(path: Path, *, profiles: Any = None) -> Any:
        loaded.append(("layer1", (path, profiles)))
        return GRAPH

    def metrics(path: Path) -> Any:
        loaded.append(("metrics", path))
        return TABLE

    monkeypatch.setattr(factory, "QdrantClient", lambda **kwargs: kwargs)
    monkeypatch.setattr(factory, "get_embedder", lambda profile: f"embedder:{profile}")
    monkeypatch.setattr(factory, "Retriever", _FakeRetriever)
    monkeypatch.setattr(factory, "load_universe", universe)
    monkeypatch.setattr(Layer1Graph, "from_gold", layer1)
    monkeypatch.setattr(MetricTable, "from_gold", metrics)
    built = factory.retriever_from_args(args)
    assert isinstance(built, _FakeRetriever)
    return built, loaded


def test_layer1_flag_implies_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    gold, other = Path("/gold"), Path("/metrics")
    assert factory.metrics_dir(_parse(monkeypatch)) is None
    assert (
        factory.metrics_dir(_parse(monkeypatch, "--layer1-gold-dir", "/gold")) == gold
    )
    both = _parse(
        monkeypatch, "--layer1-gold-dir", "/gold", "--metrics-gold-dir", "/metrics"
    )
    assert factory.metrics_dir(both) == other


def test_retriever_from_args_wires_layer1_and_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built, loaded = _build(
        monkeypatch,
        "--layer1-gold-dir",
        "/gold",
        "--universe-bronze-dir",
        "/bronze",
        "--no-text",
    )
    assert built.servers.layer1 is GRAPH and built.servers.metrics is TABLE
    assert ("metrics", Path("/gold")) in loaded
    assert ("universe", Path("/bronze")) in loaded
    layer1_path, profiles = dict(loaded)["layer1"]
    assert layer1_path == Path("/gold") and set(profiles) == {"1"}
    assert built.text_search is False and built.notes == []

    plain, plain_loaded = _build(monkeypatch)
    assert plain.servers.layer1 is None and plain.servers.metrics is None
    assert plain.text_search is True and plain_loaded == []

    _, loaded = _build(monkeypatch, "--layer1-gold-dir", "/gold")
    assert dict(loaded)["layer1"] == (Path("/gold"), None)

    ignored, loaded = _build(monkeypatch, "--universe-bronze-dir", "/bronze")
    assert ignored.servers.layer1 is None and loaded == []
    assert ignored.notes == ["--universe-bronze-dir ignored without --layer1-gold-dir"]
