from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator
from uuid import uuid4

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from api.auth import AuthenticatedPrincipal, require_authenticated_principal
from api.dependencies import ChatRuntime, get_chat_runtime, get_memory_store
from api.main import app
from api.memory_store import Message, UserMemory
from api.ollama_engine import OllamaEngine, OllamaError, build_ollama_messages
from inference.generation_config import GenerationConfig
from tests.test_chat_routes import ChatStoreStub


class FakeOllama(BaseHTTPRequestHandler):
    status = 200
    reply: dict = {}
    requests: list[tuple[str, dict]] = []

    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        type(self).requests.append((self.path, json.loads(self.rfile.read(length))))
        body = json.dumps(type(self).reply).encode("utf-8")
        self.send_response(type(self).status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def ollama() -> Iterator[OllamaEngine]:
    FakeOllama.status = 200
    FakeOllama.requests = []
    FakeOllama.reply = {
        "message": {"role": "assistant", "content": "Hello from Gemma."},
        "done_reason": "stop",
        "eval_count": 5,
    }
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield OllamaEngine(base_url=f"http://127.0.0.1:{server.server_port}")
    finally:
        server.shutdown()
        server.server_close()


def _message(role: str, content: str) -> Message:
    return Message(
        id=uuid4(),
        user_id=uuid4(),
        conversation_id=uuid4(),
        role=role,
        content=content,
        created_at=datetime.now(timezone.utc),
    )


def test_engine_sends_chat_request_and_reads_reply(ollama: OllamaEngine) -> None:
    result = ollama.generate(
        [{"role": "user", "content": "Hi"}],
        GenerationConfig(max_new_tokens=64),
    )

    assert result.completion == "Hello from Gemma."
    assert result.generated_tokens == 5
    assert result.stop_reason == "stop"
    path, payload = FakeOllama.requests[0]
    assert path == "/api/chat"
    assert payload["stream"] is False
    assert payload["think"] is False
    assert payload["options"] == {"num_ctx": 8192, "num_predict": 64}


@pytest.mark.parametrize(
    ("status", "reply"),
    [(404, {"error": "model not found"}), (200, {"unexpected": True})],
)
def test_engine_reports_bad_replies(
    ollama: OllamaEngine,
    status: int,
    reply: dict,
) -> None:
    FakeOllama.status = status
    FakeOllama.reply = reply

    with pytest.raises(OllamaError):
        ollama.generate([{"role": "user", "content": "Hi"}], GenerationConfig())


@pytest.mark.parametrize(
    "settings",
    [
        {"base_url": "http://example.com:11434"},
        {"base_url": "http://name:word@localhost:11434"},
        {"model_name": "gemma4:cloud"},
        {"model_name": "gemma4:31b-cloud"},
    ],
)
def test_engine_rejects_settings_that_leave_this_computer(settings: dict) -> None:
    with pytest.raises(ValueError):
        OllamaEngine(**settings)


def test_messages_keep_newest_history_within_budget() -> None:
    old = _message("user", "o" * 80)
    recent = _message("assistant", "recent reply")
    current = _message("user", "next question")
    now = datetime.now(timezone.utc)
    memory = UserMemory(
        id=uuid4(),
        user_id=uuid4(),
        memory_text="Likes short answers.",
        source_conversation_id=None,
        created_at=now,
        updated_at=now,
    )

    messages = build_ollama_messages(
        [old, recent, current],
        [memory],
        current.content,
        current.id,
        character_budget=90,
    )

    assert [item["role"] for item in messages] == ["system", "assistant", "user"]
    assert "Likes short answers." in messages[0]["content"]
    assert messages[-1]["content"] == "next question"


def test_chat_route_uses_ollama_and_saves_the_turn(
    ollama: OllamaEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_id = uuid4()
    principal = AuthenticatedPrincipal(
        user_id=user_id,
        subject="ollama-test-user",
        issuer="http://localhost:8081/realms/helios",
        audiences=("helios-api",),
    )
    store = ChatStoreStub(user_id)
    runtime = ChatRuntime(ollama, GenerationConfig(max_new_tokens=256))
    monkeypatch.setitem(
        app.dependency_overrides,
        require_authenticated_principal,
        lambda: principal,
    )
    monkeypatch.setitem(app.dependency_overrides, get_memory_store, lambda: store)
    monkeypatch.setitem(app.dependency_overrides, get_chat_runtime, lambda: runtime)
    question = "Explain why the sky is blue. " * 10

    with TestClient(app) as client:
        success = client.post("/chat", json={"message": question})
        too_long = client.post("/chat", json={"message": "x" * 9000})
        FakeOllama.status = 500
        failure = client.post("/chat", json={"message": "Try again."})

    assert success.status_code == 200
    assert success.json()["assistant_message"]["content"] == "Hello from Gemma."
    assert success.json()["generated_tokens"] == 5
    assert too_long.status_code == 422
    assert failure.status_code == 503
    assert "Ollama" in failure.json()["detail"]
    assert [item.role for item in store.messages] == ["user", "assistant", "user"]


def test_runtime_selects_backend_from_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HELIOS_CHAT_BACKEND", "ollama")
    monkeypatch.setenv("HELIOS_OLLAMA_MODEL", "gemma4:e4b-it-qat")
    get_chat_runtime.cache_clear()
    try:
        runtime = get_chat_runtime()
        assert isinstance(runtime.engine, OllamaEngine)
        assert runtime.engine.model_name == "gemma4:e4b-it-qat"
        assert runtime.generation_config.max_new_tokens == 1024

        monkeypatch.setenv("HELIOS_CHAT_BACKEND", "something-else")
        get_chat_runtime.cache_clear()
        with pytest.raises(HTTPException) as error:
            get_chat_runtime()
        assert error.value.status_code == 503
    finally:
        get_chat_runtime.cache_clear()
