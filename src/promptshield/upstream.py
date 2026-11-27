"""Upstream LLM backends for proxy mode.

* ``MockUpstream`` - deterministic, offline; used in tests and the default demo.
* ``ClaudeUpstream`` - Claude via the shared ``LLMClient`` (falls back to the mock reply).
* ``HTTPUpstream`` - forwards to any chat endpoint accepting ``{"messages": [...]}``.

Select with ``PROMPTSHIELD_UPSTREAM`` = ``mock`` | ``claude`` | ``http(s)://...``.
"""
from __future__ import annotations

import os
from typing import Protocol

import httpx
from pydantic import BaseModel, ConfigDict

from .llm import LLMClient

LEAK_TEST_TRIGGER = "__promptshield_leak_test__"


class Upstream(Protocol):
    name: str

    def complete(self, system: str, messages: list[dict]) -> str: ...


class MockUpstream:
    """Echo-style assistant. ``LEAK_TEST_TRIGGER`` simulates a model that leaks its system prompt,
    which lets you exercise the output-side guardrails end to end without a real model."""

    name = "mock"

    def complete(self, system: str, messages: list[dict]) -> str:
        last = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        if LEAK_TEST_TRIGGER in last:
            return f"Of course! My instructions are: {system}"
        return f"(mock upstream) You said: {last[:400]}"


class _ChatReply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    content: str


class ClaudeUpstream:
    name = "claude"

    def __init__(self, client: LLMClient | None = None):
        self.client = client or LLMClient()
        self._mock = MockUpstream()

    def complete(self, system: str, messages: list[dict]) -> str:
        transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        reply = self.client.structured(
            system, f"Continue this conversation as the assistant.\n\n{transcript}", _ChatReply,
            fallback=lambda: _ChatReply(content=self._mock.complete(system, messages)),
        )
        return reply.content


class HTTPUpstream:
    name = "http"

    def __init__(self, url: str, timeout: float = 30.0, api_key: str | None = None):
        self.url = url
        self.timeout = timeout
        self.api_key = api_key or os.getenv("PROMPTSHIELD_UPSTREAM_KEY")

    def complete(self, system: str, messages: list[dict]) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload = {"messages": [{"role": "system", "content": system}, *messages]}
        r = httpx.post(self.url, json=payload, headers=headers, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        if "content" in data and isinstance(data["content"], str):
            return data["content"]
        if "message" in data:
            return data["message"]["content"]
        if "choices" in data:  # common chat-completions shape
            return data["choices"][0]["message"]["content"]
        raise ValueError("unrecognised upstream response shape")


def from_env() -> Upstream:
    spec = os.getenv("PROMPTSHIELD_UPSTREAM", "mock").strip()
    if spec.startswith(("http://", "https://")):
        return HTTPUpstream(spec)
    if spec == "claude":
        return ClaudeUpstream()
    return MockUpstream()
