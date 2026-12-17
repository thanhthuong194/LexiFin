from __future__ import annotations

import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx2
import openai
import pytest

from src.data_pipeline.transforms.graph_rag.chat_pool import (
    PooledChat,
    pooled_chat,
    split_urls,
    timed_out,
)
from src.llm import ChatOptions, ChatResult, LLMProviderError, Message, get_chat
from src.llm.cache import CachedChatModel
from src.llm.config import load_profiles
from src.llm.providers.openai_compat import OpenAIChat
from tests.llm_support import reply

PROFILES = """
[chat.extract]
provider = "openai_compat"
model = "openai/gpt-oss-20b"
"""


class _Server:
    """Answers with its name, or fails every call with `status`."""

    provider, model = "openai_compat", "openai/gpt-oss-20b"

    def __init__(self, name: str, status: int | None = 0) -> None:
        self.name, self.status, self.calls = name, status, 0
        self.lock = threading.Lock()

    def generate(
        self, messages: Sequence[Message], options: ChatOptions | None = None
    ) -> ChatResult:
        with self.lock:
            self.calls += 1
        if self.status != 0:
            raise LLMProviderError(f"{self.name} down", self.status)
        return reply(self.name)


def test_split_urls_strips_and_dedupes() -> None:
    value = " http://a:8080/v1/ ,http://b:8080/v1,,http://a:8080/v1 "
    assert split_urls(value) == ["http://a:8080/v1", "http://b:8080/v1"]
    assert split_urls("http://a/v1") == ["http://a/v1"]


@pytest.mark.parametrize("status", [None, 502, 503, 530])
def test_dead_server_is_dropped_and_the_call_retried(status: int | None) -> None:
    dead, live = _Server("dead", status), _Server("live")
    pool = PooledChat({"a": dead, "b": live}, workers=4)
    with ThreadPoolExecutor(4) as executor:
        texts = list(executor.map(lambda _: pool.generate([]).text, range(20)))
    assert texts == ["live"] * 20
    assert dead.calls >= 1 and pool._alive == {"b"}


def test_all_servers_dead_raises() -> None:
    pool = PooledChat({"a": _Server("a", None), "b": _Server("b", 503)}, workers=2)
    with pytest.raises(LLMProviderError, match="no chat server left"):
        pool.generate([])
    assert pool._alive == set()


def test_request_errors_pass_through_and_keep_the_server() -> None:
    server = _Server("a", 413)
    pool = PooledChat({"a": server, "b": _Server("b")}, workers=1)
    with pytest.raises(LLMProviderError) as raised:
        pool.generate([])
    assert raised.value.status_code == 413 and pool._alive == {"a", "b"}


class _SlowServer(_Server):
    """Times out every call, as a busy llama.cpp server."""

    def generate(
        self, messages: Sequence[Message], options: ChatOptions | None = None
    ) -> ChatResult:
        with self.lock:
            self.calls += 1
        request = httpx2.Request("POST", "http://slow/v1/chat/completions")
        try:
            raise openai.APITimeoutError(request)
        except openai.APITimeoutError as error:
            raise LLMProviderError(f"{self.name} timed out", None) from error


def test_timeout_retries_elsewhere_and_keeps_the_server() -> None:
    slow, live = _SlowServer("slow"), _Server("live")
    pool = PooledChat({"a": slow, "b": live}, workers=2)
    assert [pool.generate([]).text for _ in range(4)] == ["live"] * 4
    assert slow.calls >= 1 and pool._alive == {"a", "b"}


def test_timeout_everywhere_raises_the_timeout() -> None:
    pool = PooledChat({"a": _SlowServer("a"), "b": _SlowServer("b")}, workers=2)
    with pytest.raises(LLMProviderError) as raised:
        pool.generate([])
    assert timed_out(raised.value) and pool._alive == {"a", "b"}


def test_slots_spread_calls_over_servers() -> None:
    gate = threading.Barrier(4)

    class _Waiting(_Server):
        def generate(
            self, messages: Sequence[Message], options: ChatOptions | None = None
        ) -> ChatResult:
            gate.wait(timeout=5)
            return super().generate(messages, options)

    servers = {"a": _Waiting("a"), "b": _Waiting("b")}
    pool = PooledChat(servers, workers=4)
    with ThreadPoolExecutor(4) as executor:
        list(executor.map(lambda _: pool.generate([]), range(4)))
    assert servers["a"].calls == servers["b"].calls == 2


def test_pooled_chat_builds_one_client_per_url_with_get_chat_cache_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "profiles.toml"
    path.write_text(PROFILES, encoding="utf-8")
    profiles = load_profiles(path)
    monkeypatch.setenv("CHAT_EXTRACT_BASE_URL", "http://a:8080/v1")
    single = get_chat("extract", profiles=profiles, cache_dir=tmp_path / "c")
    assert isinstance(single, CachedChatModel)
    key = single._key([Message.user("q")], ChatOptions())

    monkeypatch.setenv("CHAT_EXTRACT_BASE_URL", "http://a:8080/v1,http://b:8080/v1/")
    cached = pooled_chat(
        "extract", workers=3, profiles=profiles, cache_dir=tmp_path / "c"
    )
    assert isinstance(cached, CachedChatModel)
    assert cached._key([Message.user("q")], ChatOptions()) == key
    pool = cached._inner
    assert isinstance(pool, PooledChat) and pool._alive == {
        "http://a:8080/v1",
        "http://b:8080/v1",
    }
    assert all(isinstance(c, OpenAIChat) for c in pool._clients.values())

    monkeypatch.setenv("CHAT_EXTRACT_BASE_URL", "http://a:8080/v1")
    assert isinstance(pooled_chat("extract", profiles=profiles), OpenAIChat)
