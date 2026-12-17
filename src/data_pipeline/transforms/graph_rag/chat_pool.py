"""One chat profile served by several self-hosted servers (llama.cpp on each
Kaggle T4): `<KIND>_<NAME>_BASE_URL` holds comma-separated URLs. Each call
takes the server with the most free slots; a server that stops answering is
dropped and the call retried on another."""

from __future__ import annotations

import logging
import math
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path

import openai

from src.llm import ChatModel, LLMConfigError, LLMProviderError, get_chat
from src.llm.cache import CachedChatModel, cache_settings
from src.llm.config import (
    ChatProfile,
    Profiles,
    load_environment,
    load_profiles,
    resolve_endpoint,
)
from src.llm.providers.openai_compat import OpenAIChat
from src.llm.throttle import ThrottledChatModel
from src.llm.types import ChatOptions, ChatResult, Message

LOGGER = logging.getLogger(__name__)
# No HTTP status (connection refused), bad gateway, unavailable,
# Cloudflare tunnel gone: the server is down, not the request bad.
DEAD_STATUSES = frozenset({None, 502, 503, 530})


def timed_out(error: LLMProviderError) -> bool:
    """The server answered too slowly (alive but busy)."""

    return isinstance(error.__cause__, openai.APITimeoutError)


def split_urls(value: str) -> list[str]:
    """Comma-separated URLs, trailing slashes dropped, duplicates removed."""

    urls = [u.strip().rstrip("/") for u in value.split(",")]
    return list(dict.fromkeys(u for u in urls if u))


class PooledChat:
    """ChatModel over one client per server. Free slots sit in a FIFO queue,
    each server repeated ceil(workers / servers) times, so a call goes to the
    least busy server."""

    def __init__(self, clients: Mapping[str, ChatModel], workers: int) -> None:
        if not clients:
            raise LLMConfigError("a chat pool needs at least one server")
        self._clients = dict(clients)
        self._alive = set(clients)
        per_server = math.ceil(max(workers, 1) / len(clients))
        self._free = deque(url for _ in range(per_server) for url in clients)
        self._ready = threading.Condition()
        self._last_error: LLMProviderError | None = None
        first = next(iter(self._clients.values()))
        self._provider, self._model = first.provider, first.model

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model(self) -> str:
        return self._model

    def generate(
        self, messages: Sequence[Message], options: ChatOptions | None = None
    ) -> ChatResult:
        timeouts = 0
        while True:
            url = self._take()
            try:
                return self._clients[url].generate(messages, options)
            except LLMProviderError as error:
                if timed_out(error):
                    # Busy, not dead: try another server, give up after one
                    # timeout per live server.
                    timeouts += 1
                    if timeouts >= len(self._alive):
                        raise
                    continue
                if error.status_code not in DEAD_STATUSES:
                    raise
                self._drop(url, error)
            finally:
                self._give(url)

    def _take(self) -> str:
        with self._ready:
            while True:
                if not self._alive:
                    error = self._last_error
                    raise LLMProviderError(
                        f"no chat server left: {error}",
                        error.status_code if error else None,
                    )
                while self._free and self._free[0] not in self._alive:
                    self._free.popleft()
                if self._free:
                    return self._free.popleft()
                self._ready.wait()

    def _give(self, url: str) -> None:
        with self._ready:
            if url in self._alive:
                self._free.append(url)
            self._ready.notify()

    def _drop(self, url: str, error: LLMProviderError) -> None:
        with self._ready:
            self._last_error = error
            if url in self._alive:
                self._alive.discard(url)
                LOGGER.warning(
                    "graph_rag_layer2_server_dead",
                    extra={
                        "url": url,
                        "error": str(error)[:300],
                        "left": len(self._alive),
                    },
                )
            self._ready.notify_all()


def pooled_chat(
    name: str,
    *,
    workers: int = 1,
    profiles: Profiles | None = None,
    cache_dir: Path | None = None,
) -> ChatModel:
    """`get_chat(name)` when the profile has one URL (or is a cloud provider);
    otherwise a PooledChat, throttled and cached as get_chat does, so cache
    keys are the same."""

    load_environment()
    loaded = profiles or load_profiles()
    profile = loaded.chat.get(name)
    if profile is None or profile.provider != "openai_compat":
        return get_chat(name, profiles=loaded, cache_dir=cache_dir)
    endpoint = resolve_endpoint(profile)
    urls = split_urls(endpoint.base_url or "")
    if len(urls) <= 1:
        return get_chat(name, profiles=loaded, cache_dir=cache_dir)
    clients = {url: _client(profile, url, endpoint.api_key) for url in urls}
    chat: ChatModel = PooledChat(clients, workers)
    if profile.requests_per_minute is not None:
        chat = ThrottledChatModel(chat, profile.requests_per_minute)
    if cache_dir is None:
        return chat
    return CachedChatModel(chat, cache_dir, cache_settings(profile))


def _client(profile: ChatProfile, url: str, api_key: str | None) -> OpenAIChat:
    client = openai.OpenAI(
        api_key=api_key,
        base_url=url,
        timeout=profile.timeout_s,
        max_retries=profile.max_retries,
    )
    return OpenAIChat(profile, client)
