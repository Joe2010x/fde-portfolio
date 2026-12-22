"""Tiny OpenAI-compatible client (DeepSeek) using only urllib."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-flash"


def api_key() -> str:
    k = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if k:
        return k
    env = Path.home() / ".hermes" / ".env"
    try:
        for line in env.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip().startswith("DEEPSEEK_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


class LLMError(RuntimeError):
    pass


class DeepSeekClient:
    def __init__(self, model: str = DEFAULT_MODEL, base_url: str | None = None,
                 key: str | None = None, timeout: float = 90.0):
        self.model = model
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.key = key if key is not None else api_key()
        self.timeout = timeout

    def available(self) -> bool:
        return bool(self.key)

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.2, max_tokens: int = 700) -> dict:
        """POST /chat/completions and return the first choice's message dict."""
        if not self.key:
            raise LLMError("DEEPSEEK_API_KEY not set (env or ~/.hermes/.env)")
        body: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            "thinking": {"type": "disabled"},
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                payload = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            raise LLMError(f"HTTP {e.code}: {detail}") from e
        except Exception as e:
            raise LLMError(str(e)) from e
        choices = payload.get("choices") or []
        if not choices:
            raise LLMError("empty choices in LLM response")
        return choices[0].get("message") or {}

    def complete(self, system: str, user: str, **kw) -> str:
        return (self.chat([{"role": "system", "content": system},
                           {"role": "user", "content": user}], **kw).get("content") or "").strip()


def make_chat_fn(client: DeepSeekClient) -> Callable:
    """Adapter so tests/agents can inject any callable with the same signature."""
    return client.chat
