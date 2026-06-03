"""Tiny OpenAI-compatible client fallback for local vLLM.

Some project virtualenvs intentionally contain model/runtime dependencies but
not the `openai` Python package. This fallback implements only the chat
completion surface used by AI Composer and talks to the local vLLM HTTP server.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any


@dataclass(frozen=True)
class _Message:
    content: str


@dataclass(frozen=True)
class _Choice:
    message: _Message


class _Usage:
    def __init__(self, payload: dict[str, Any] | None) -> None:
        self._payload = payload or {}

    def model_dump(self) -> dict[str, Any]:
        return dict(self._payload)


class _Response:
    def __init__(self, payload: dict[str, Any]) -> None:
        choices = payload.get("choices", [])
        content = ""
        if choices:
            message = choices[0].get("message", {})
            content = str(message.get("content", ""))
        self.choices = [_Choice(_Message(content))]
        self.usage = _Usage(payload.get("usage"))


class OpenAI:
    """Minimal local-vLLM replacement for `openai.OpenAI`."""

    def __init__(self, base_url: str, api_key: str | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or "EMPTY"
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat_create))

    def _chat_create(self, **kwargs: Any) -> _Response:
        payload = {
            "model": kwargs["model"],
            "messages": kwargs["messages"],
            "temperature": kwargs.get("temperature", 0),
            "max_tokens": kwargs.get("max_tokens", 256),
        }
        for key in ("top_p", "stop", "seed"):
            if key in kwargs and kwargs[key] is not None:
                payload[key] = kwargs[key]
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        timeout = float(os.environ.get("AICOMPOSER_LLM_TIMEOUT_SEC", "240"))
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
        return _Response(json.loads(raw))
