"""Optional chat backend for an open model served by Ollama on this computer."""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlsplit
from uuid import UUID

from inference.generation_config import GenerationConfig

from api.memory_store import Message, UserMemory


DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "gemma4:e2b-it-qat"
DEFAULT_CONTEXT_TOKENS = 8192
DEFAULT_MAX_NEW_TOKENS = 1024
REQUEST_TIMEOUT_SECONDS = 300
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class OllamaError(RuntimeError):
    """Ollama could not be reached or did not return a usable reply."""


@dataclass(frozen=True)
class OllamaResult:
    completion: str
    generated_tokens: int
    elapsed_seconds: float
    stop_reason: str


class OllamaEngine:
    """Send chat messages to a model running in a local Ollama server."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_URL,
        context_tokens: int = DEFAULT_CONTEXT_TOKENS,
    ) -> None:
        # Chat text and saved memories must not leave this computer.
        parts = urlsplit(base_url)
        if parts.scheme != "http" or parts.hostname not in _LOCAL_HOSTS:
            raise ValueError("The Ollama URL must be an http address on localhost.")
        if parts.username or parts.password:
            raise ValueError("The Ollama URL must not contain credentials.")
        if not model_name or model_name.endswith("cloud"):
            raise ValueError("Choose a downloaded model, not an Ollama cloud model.")
        if context_tokens < 512:
            raise ValueError("The context size must be at least 512 tokens.")
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.context_tokens = context_tokens
        # Ignore system proxy settings for this localhost connection.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @property
    def character_budget(self) -> int:
        """Rough prompt limit, conservative for scripts that use many tokens."""
        return self.context_tokens

    def generate(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig,
    ) -> OllamaResult:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {
                "num_ctx": self.context_tokens,
                "num_predict": config.max_new_tokens,
            },
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        try:
            with self._opener.open(request, timeout=REQUEST_TIMEOUT_SECONDS) as reply:
                body = json.load(reply)
            completion = body["message"]["content"]
            if not isinstance(completion, str):
                raise TypeError("Reply content is not text.")
        except (
            OSError,
            http.client.HTTPException,
            ValueError,
            KeyError,
            TypeError,
        ) as exc:
            raise OllamaError(f"Ollama request failed ({type(exc).__name__}).") from exc
        return OllamaResult(
            completion=completion,
            generated_tokens=int(body.get("eval_count") or 0),
            elapsed_seconds=time.perf_counter() - started,
            stop_reason=str(body.get("done_reason") or "stop"),
        )


def build_ollama_messages(
    history: list[Message],
    memories: list[UserMemory],
    current_message: str,
    current_message_id: UUID,
    character_budget: int,
) -> list[dict[str, str]]:
    """Combine memories and the newest history that fit around this message."""
    remaining = character_budget - len(current_message)

    system: list[dict[str, str]] = []
    memory_lines: list[str] = []
    memory_remaining = min(remaining, character_budget // 3)
    for memory in memories:
        line = f"- {memory.memory_text}"
        if len(line) > memory_remaining:
            continue
        memory_lines.append(line)
        memory_remaining -= len(line)
        remaining -= len(line)
    if memory_lines:
        system.append(
            {
                "role": "system",
                "content": "Saved notes about the user:\n" + "\n".join(memory_lines),
            }
        )

    recent: list[dict[str, str]] = []
    for message in reversed(history):
        if message.id == current_message_id:
            continue
        if len(message.content) > remaining:
            break
        recent.append({"role": message.role, "content": message.content})
        remaining -= len(message.content)

    return [
        *system,
        *reversed(recent),
        {"role": "user", "content": current_message},
    ]
