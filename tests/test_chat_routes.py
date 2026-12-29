from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterator
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from api.auth import AuthenticatedPrincipal, require_authenticated_principal
from api.dependencies import (
    ChatRuntime,
    get_chat_runtime,
    get_memory_store,
)
from api.main import app
from api.memory_store import (
    Conversation,
    MemoryNotFoundError,
    Message,
    PostgresMemoryStore,
    UserMemory,
)
from inference.generation_config import GenerationConfig
from inference.inference_engine import GenerationResult
from tokenizer.char_tokenizer import CharTokenizer


@dataclass(frozen=True)
class FakeModelConfig:
    block_size: int = 256
    vocab_size: int = 100


class FakeEngine:
    def __init__(self, *, block_size: int = 256) -> None:
        self.model = type("FakeModel", (), {"config": FakeModelConfig(block_size)})()
        self.tokenizer = CharTokenizer.from_text(
            "".join(chr(character) for character in range(32, 127)) + "\n"
        )
        self.last_prompt: str | None = None
        self.last_config: GenerationConfig | None = None
        self.error: Exception | None = None
        self.completion = "A synthetic HELIOS response."

    def generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        self.last_prompt = prompt
        self.last_config = config
        if self.error is not None:
            raise self.error
        return GenerationResult(
            prompt=prompt,
            text=prompt + self.completion,
            completion=self.completion,
            generated_token_ids=(1, 2, 3),
            elapsed_seconds=0.25,
            stop_reason="max_new_tokens",
        )


class ChatStoreStub:
    def __init__(self, user_id: UUID) -> None:
        self.user_id = user_id
        self.conversations: dict[UUID, Conversation] = {}
        self.messages: list[Message] = []
        self.memories: list[UserMemory] = []
        self.last_user_id: UUID | None = None

    def create_conversation(self, user_id: UUID, title: str) -> Conversation:
        self.last_user_id = user_id
        now = datetime.now(timezone.utc)
        conversation = Conversation(
            id=uuid4(),
            user_id=user_id,
            title=title,
            summary=None,
            created_at=now,
            updated_at=now,
        )
        self.conversations[conversation.id] = conversation
        return conversation

    def get_conversation(self, user_id: UUID, conversation_id: UUID) -> Conversation:
        self.last_user_id = user_id
        conversation = self.conversations.get(conversation_id)
        if conversation is None or conversation.user_id != user_id:
            raise MemoryNotFoundError("Conversation not found.")
        return conversation

    def add_message(
        self,
        user_id: UUID,
        conversation_id: UUID,
        role: str,
        content: str,
    ) -> Message:
        self.last_user_id = user_id
        conversation = self.get_conversation(user_id, conversation_id)
        message = Message(
            id=uuid4(),
            user_id=user_id,
            conversation_id=conversation.id,
            role=role,
            content=content.strip(),
            created_at=datetime.now(timezone.utc),
        )
        self.messages.append(message)
        return message

    def list_messages(
        self,
        user_id: UUID,
        conversation_id: UUID,
        limit: int = 100,
    ) -> list[Message]:
        self.get_conversation(user_id, conversation_id)
        return [
            message
            for message in self.messages
            if message.conversation_id == conversation_id
        ][-limit:]

    def search_memories(
        self,
        user_id: UUID,
        query: str,
        limit: int = 5,
    ) -> list[UserMemory]:
        self.last_user_id = user_id
        return [
            memory
            for memory in self.memories
            if memory.user_id == user_id
            and any(
                term.casefold() in memory.memory_text.casefold()
                for term in query.split()
            )
        ][:limit]


@pytest.fixture
def chat_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, ChatStoreStub, AuthenticatedPrincipal, FakeEngine]]:
    user_id = uuid4()
    principal = AuthenticatedPrincipal(
        user_id=user_id,
        subject="chat-test-user",
        issuer="http://localhost:8081/realms/helios",
        audiences=("helios-api",),
    )
    store = ChatStoreStub(user_id)
    engine = FakeEngine()
    runtime = ChatRuntime(
        engine=engine,
        generation_config=GenerationConfig(max_new_tokens=32),
    )
    monkeypatch.setitem(
        app.dependency_overrides,
        require_authenticated_principal,
        lambda: principal,
    )
    monkeypatch.setitem(app.dependency_overrides, get_memory_store, lambda: store)
    monkeypatch.setitem(app.dependency_overrides, get_chat_runtime, lambda: runtime)

    with TestClient(app) as client:
        yield client, store, principal, engine


def test_chat_creates_persisted_turn_and_uses_saved_memory(
    chat_client: tuple[TestClient, ChatStoreStub, AuthenticatedPrincipal, FakeEngine],
) -> None:
    client, store, principal, engine = chat_client
    now = datetime.now(timezone.utc)
    store.memories.append(
        UserMemory(
            id=uuid4(),
            user_id=principal.user_id,
            memory_text="The user prefers concise explanations.",
            source_conversation_id=None,
            created_at=now,
            updated_at=now,
        )
    )

    response = client.post(
        "/chat",
        json={"message": "Explain my concise preference.", "max_new_tokens": 12},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["conversation"]["title"] == "Explain my concise preference."
    assert payload["user_message"]["role"] == "user"
    assert payload["assistant_message"]["role"] == "assistant"
    assert payload["assistant_message"]["content"] == engine.completion
    assert payload["generated_tokens"] == 3
    assert store.last_user_id == principal.user_id
    assert [message.role for message in store.messages] == ["user", "assistant"]
    assert engine.last_prompt is not None
    assert "Memory: The user prefers concise explanations." in engine.last_prompt
    assert engine.last_prompt.endswith(
        "User: Explain my concise preference.\nAssistant: "
    )
    assert engine.last_config is not None
    assert engine.last_config.max_new_tokens == 12


def test_chat_retrieves_and_persists_a_cited_country_capital(
    chat_client: tuple[TestClient, ChatStoreStub, AuthenticatedPrincipal, FakeEngine],
) -> None:
    client, store, _, engine = chat_client

    response = client.post("/chat", json={"message": "What is the capital of India?"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["assistant_message"]["content"] == (
        "The capital of India is New Delhi.\n"
        "Source: Wikidata (Q668, property P36; CC0 1.0): "
        "https://www.wikidata.org/wiki/Q668"
    )
    assert payload["response_source"] == "knowledge_base"
    assert payload["generated_tokens"] == 0
    assert engine.last_prompt is None
    assert [message.role for message in store.messages] == ["user", "assistant"]


def test_chat_uses_model_when_country_capital_is_not_in_local_knowledge(
    chat_client: tuple[TestClient, ChatStoreStub, AuthenticatedPrincipal, FakeEngine],
) -> None:
    client, _, _, engine = chat_client

    response = client.post(
        "/chat",
        json={"message": "What is the capital of Atlantis?"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["assistant_message"]["content"] == engine.completion
    assert payload["response_source"] == "model"
    assert engine.last_prompt is not None
    assert "What is the capital of Atlantis?" in engine.last_prompt


def test_chat_includes_prior_turns_in_existing_conversation(
    chat_client: tuple[TestClient, ChatStoreStub, AuthenticatedPrincipal, FakeEngine],
) -> None:
    client, store, principal, engine = chat_client
    conversation = store.create_conversation(principal.user_id, "Follow-up")
    store.add_message(principal.user_id, conversation.id, "user", "Earlier question.")
    store.add_message(principal.user_id, conversation.id, "assistant", "Earlier answer.")

    response = client.post(
        "/chat",
        json={
            "conversation_id": str(conversation.id),
            "message": "Continue the discussion.",
        },
    )

    assert response.status_code == 200
    assert engine.last_prompt is not None
    assert "User: Earlier question.\nAssistant: Earlier answer.\n" in engine.last_prompt
    assert engine.last_prompt.endswith(
        "User: Continue the discussion.\nAssistant: "
    )


def test_chat_bounds_old_history_but_keeps_its_recent_end(
    chat_client: tuple[TestClient, ChatStoreStub, AuthenticatedPrincipal, FakeEngine],
) -> None:
    client, store, principal, engine = chat_client
    conversation = store.create_conversation(principal.user_id, "Long history")
    store.add_message(
        principal.user_id,
        conversation.id,
        "assistant",
        "BEGIN-OLD " + ("x" * 300) + " TAIL-MARKER",
    )

    response = client.post(
        "/chat",
        json={
            "conversation_id": str(conversation.id),
            "message": "Keep the current question.",
        },
    )

    assert response.status_code == 200
    assert engine.last_prompt is not None
    assert len(engine.tokenizer.encode(engine.last_prompt)) <= 256
    assert "TAIL-MARKER" in engine.last_prompt
    assert "BEGIN-OLD" not in engine.last_prompt
    assert engine.last_prompt.endswith(
        "User: Keep the current question.\nAssistant: "
    )


def test_chat_rejects_message_that_cannot_fit_without_persisting_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_id = uuid4()
    principal = AuthenticatedPrincipal(
        user_id=user_id,
        subject="long-message-test-user",
        issuer="http://localhost:8081/realms/helios",
        audiences=("helios-api",),
    )
    store = ChatStoreStub(user_id)
    engine = FakeEngine(block_size=48)
    runtime = ChatRuntime(engine, GenerationConfig(max_new_tokens=8))
    monkeypatch.setitem(
        app.dependency_overrides,
        require_authenticated_principal,
        lambda: principal,
    )
    monkeypatch.setitem(app.dependency_overrides, get_memory_store, lambda: store)
    monkeypatch.setitem(app.dependency_overrides, get_chat_runtime, lambda: runtime)

    with TestClient(app) as client:
        response = client.post("/chat", json={"message": "x" * 64})

    assert response.status_code == 422
    assert store.conversations == {}
    assert store.messages == []
    assert engine.last_prompt is None


def test_chat_generation_failure_keeps_user_message_but_not_assistant_message(
    chat_client: tuple[TestClient, ChatStoreStub, AuthenticatedPrincipal, FakeEngine],
) -> None:
    client, store, _, engine = chat_client
    engine.error = RuntimeError("internal model error")

    response = client.post("/chat", json={"message": "Try to answer."})

    assert response.status_code == 503
    assert [message.role for message in store.messages] == ["user"]


def test_chat_does_not_save_empty_model_completion(
    chat_client: tuple[TestClient, ChatStoreStub, AuthenticatedPrincipal, FakeEngine],
) -> None:
    client, store, _, engine = chat_client
    engine.completion = "   "

    response = client.post("/chat", json={"message": "Try to answer."})

    assert response.status_code == 502
    assert [message.role for message in store.messages] == ["user"]


def test_chat_rejects_owner_override_and_invalid_generation_limit(
    chat_client: tuple[TestClient, ChatStoreStub, AuthenticatedPrincipal, FakeEngine],
) -> None:
    client, store, _, _ = chat_client

    owner_override = client.post(
        "/chat",
        json={"message": "Hello", "user_id": str(uuid4())},
    )
    boolean_limit = client.post(
        "/chat",
        json={"message": "Hello", "max_new_tokens": True},
    )
    excessive_limit = client.post(
        "/chat",
        json={"message": "Hello", "max_new_tokens": 129},
    )

    assert owner_override.status_code == 422
    assert boolean_limit.status_code == 422
    assert excessive_limit.status_code == 422
    assert store.conversations == {}
    assert store.messages == []


def test_chat_requires_authentication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HELIOS_DATABASE_URL", raising=False)

    with TestClient(app) as client:
        response = client.post("/chat", json={"message": "Hello"})

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.skipif(
    not os.environ.get("HELIOS_TEST_DATABASE_URL"),
    reason="Set HELIOS_TEST_DATABASE_URL to run PostgreSQL chat integration tests.",
)
def test_chat_persists_turn_and_retrieves_memory_in_postgres(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = PostgresMemoryStore(os.environ["HELIOS_TEST_DATABASE_URL"])
    store.apply_schema()
    user_id = uuid4()
    principal = AuthenticatedPrincipal(
        user_id=user_id,
        subject="api-chat-postgres-test-user",
        issuer="http://localhost:8081/realms/helios",
        audiences=("helios-api",),
    )
    conversation = store.create_conversation(user_id, "Chat integration")
    memory = store.save_memory(
        user_id,
        "The user prefers concise explanations.",
        source_conversation_id=conversation.id,
    )
    engine = FakeEngine()
    runtime = ChatRuntime(engine, GenerationConfig(max_new_tokens=8))
    monkeypatch.setitem(
        app.dependency_overrides,
        require_authenticated_principal,
        lambda: principal,
    )
    monkeypatch.setitem(app.dependency_overrides, get_memory_store, lambda: store)
    monkeypatch.setitem(app.dependency_overrides, get_chat_runtime, lambda: runtime)
    try:
        with TestClient(app) as client:
            response = client.post(
                "/chat",
                json={
                    "conversation_id": str(conversation.id),
                    "message": "concise explanations",
                },
            )
            assert response.status_code == 200
            assert engine.last_prompt is not None
            assert "Memory: The user prefers concise explanations." in engine.last_prompt
            persisted = store.list_messages(user_id, conversation.id)
            assert [message.role for message in persisted] == ["user", "assistant"]
            assert response.json()["conversation"]["id"] == str(conversation.id)
    finally:
        store.delete_memory(user_id, memory.id)
        store.delete_conversation(user_id, conversation.id)
