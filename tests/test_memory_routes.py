from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Iterator
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from api.auth import AuthenticatedPrincipal, require_authenticated_principal
from api.dependencies import get_memory_store
from api.main import app
from api.memory_store import (
    MemoryNotFoundError,
    PostgresMemoryStore,
    UserMemory,
)


class MemoryStoreStub:
    def __init__(self, user_id: UUID) -> None:
        self.user_id = user_id
        self.source_conversation_id = uuid4()
        self.memories: dict[UUID, UserMemory] = {}
        self.last_user_id: UUID | None = None

    def save_memory(
        self,
        user_id: UUID,
        memory_text: str,
        source_conversation_id: UUID | None = None,
        memory_id: UUID | None = None,
    ) -> UserMemory:
        self.last_user_id = user_id
        if (
            source_conversation_id is not None
            and source_conversation_id != self.source_conversation_id
        ):
            raise MemoryNotFoundError("Conversation not found.")
        if memory_id is not None:
            existing = self.memories.get(memory_id)
            if existing is None or existing.user_id != user_id:
                raise MemoryNotFoundError("Memory not found.")
            created_at = existing.created_at
        else:
            memory_id = uuid4()
            created_at = datetime.now(timezone.utc)
        memory = UserMemory(
            id=memory_id,
            user_id=user_id,
            memory_text=memory_text,
            source_conversation_id=source_conversation_id,
            created_at=created_at,
            updated_at=datetime.now(timezone.utc),
        )
        self.memories[memory.id] = memory
        return memory

    def list_memories(self, user_id: UUID, limit: int) -> list[UserMemory]:
        self.last_user_id = user_id
        return [
            memory
            for memory in self.memories.values()
            if memory.user_id == user_id
        ][:limit]

    def search_memories(
        self,
        user_id: UUID,
        query: str,
        limit: int,
    ) -> list[UserMemory]:
        self.last_user_id = user_id
        query_terms = query.casefold().split()
        matches = [
            memory
            for memory in self.memories.values()
            if memory.user_id == user_id
            and all(term in memory.memory_text.casefold() for term in query_terms)
        ]
        return matches[:limit]

    def delete_memory(self, user_id: UUID, memory_id: UUID) -> bool:
        self.last_user_id = user_id
        memory = self.memories.get(memory_id)
        if memory is None or memory.user_id != user_id:
            return False
        del self.memories[memory_id]
        return True


@pytest.fixture
def memory_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, MemoryStoreStub, AuthenticatedPrincipal]]:
    user_id = uuid4()
    principal = AuthenticatedPrincipal(
        user_id=user_id,
        subject="memory-test-user",
        issuer="http://localhost:8081/realms/helios",
        audiences=("helios-api",),
    )
    store = MemoryStoreStub(user_id)
    monkeypatch.setitem(
        app.dependency_overrides,
        require_authenticated_principal,
        lambda: principal,
    )
    monkeypatch.setitem(app.dependency_overrides, get_memory_store, lambda: store)

    with TestClient(app) as client:
        yield client, store, principal


def test_memory_create_list_update_and_delete(
    memory_client: tuple[TestClient, MemoryStoreStub, AuthenticatedPrincipal],
) -> None:
    client, store, principal = memory_client
    source_id = store.source_conversation_id

    created = client.post(
        "/memories",
        json={
            "memory_text": "  The user prefers concise answers.  ",
            "source_conversation_id": str(source_id),
        },
    )

    assert created.status_code == 201
    assert created.json()["memory_text"] == "The user prefers concise answers."
    assert created.json()["source_conversation_id"] == str(source_id)
    assert "user_id" not in created.json()
    assert store.last_user_id == principal.user_id
    memory_id = created.json()["id"]

    listed = client.get("/memories?limit=10")
    updated = client.put(
        f"/memories/{memory_id}",
        json={
            "memory_text": "The user prefers short, concise answers.",
            "source_conversation_id": str(source_id),
        },
    )
    deleted = client.delete(f"/memories/{memory_id}")

    assert listed.status_code == 200
    assert listed.json()[0]["id"] == memory_id
    assert updated.status_code == 200
    assert updated.json()["memory_text"] == "The user prefers short, concise answers."
    assert deleted.status_code == 204
    assert store.last_user_id == principal.user_id


def test_memory_search_is_user_scoped(
    memory_client: tuple[TestClient, MemoryStoreStub, AuthenticatedPrincipal],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, store, principal = memory_client
    store.save_memory(principal.user_id, "The user prefers concise answers.")

    found = client.get("/memories/search?query=concise%20answers")

    assert found.status_code == 200
    assert len(found.json()) == 1
    assert found.json()[0]["memory_text"] == "The user prefers concise answers."
    assert store.last_user_id == principal.user_id

    other_principal = AuthenticatedPrincipal(
        user_id=uuid4(),
        subject="another-user",
        issuer=principal.issuer,
        audiences=principal.audiences,
    )
    monkeypatch.setitem(
        app.dependency_overrides,
        require_authenticated_principal,
        lambda: other_principal,
    )

    hidden = client.get("/memories/search?query=concise%20answers")

    assert hidden.status_code == 200
    assert hidden.json() == []
    assert store.last_user_id == other_principal.user_id


def test_memory_requests_reject_owner_fields_and_invalid_inputs(
    memory_client: tuple[TestClient, MemoryStoreStub, AuthenticatedPrincipal],
) -> None:
    client, store, principal = memory_client

    owner_override = client.post(
        "/memories",
        json={"memory_text": "private", "user_id": str(uuid4())},
    )
    blank_text = client.post("/memories", json={"memory_text": "   "})
    blank_query = client.get("/memories/search?query=%20%20%20")
    invalid_limit = client.get("/memories?limit=0")

    assert owner_override.status_code == 422
    assert blank_text.status_code == 422
    assert blank_query.status_code == 422
    assert invalid_limit.status_code == 422
    assert store.memories == {}
    assert store.user_id == principal.user_id


def test_foreign_source_and_unknown_memory_are_hidden_as_not_found(
    memory_client: tuple[TestClient, MemoryStoreStub, AuthenticatedPrincipal],
) -> None:
    client, store, principal = memory_client
    invalid_source = client.post(
        "/memories",
        json={
            "memory_text": "A private preference.",
            "source_conversation_id": str(uuid4()),
        },
    )
    missing_update = client.put(
        f"/memories/{uuid4()}",
        json={"memory_text": "A private preference."},
    )
    missing_delete = client.delete(f"/memories/{uuid4()}")

    assert invalid_source.status_code == 404
    assert missing_update.status_code == 404
    assert missing_delete.status_code == 404
    assert store.memories == {}
    assert store.user_id == principal.user_id


@pytest.mark.skipif(
    not os.environ.get("HELIOS_TEST_DATABASE_URL"),
    reason="Set HELIOS_TEST_DATABASE_URL to run PostgreSQL memory API tests.",
)
def test_memory_routes_persist_search_update_and_delete_in_postgres(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = PostgresMemoryStore(os.environ["HELIOS_TEST_DATABASE_URL"])
    store.apply_schema()
    user_id = uuid4()
    principal = AuthenticatedPrincipal(
        user_id=user_id,
        subject="api-memory-postgres-test-user",
        issuer="http://localhost:8081/realms/helios",
        audiences=("helios-api",),
    )
    conversation = store.create_conversation(user_id, "Memory route source")
    monkeypatch.setitem(
        app.dependency_overrides,
        require_authenticated_principal,
        lambda: principal,
    )
    monkeypatch.setitem(app.dependency_overrides, get_memory_store, lambda: store)
    memory_id: UUID | None = None
    try:
        with TestClient(app) as client:
            created = client.post(
                "/memories",
                json={
                    "memory_text": "The user prefers concise explanations.",
                    "source_conversation_id": str(conversation.id),
                },
            )
            assert created.status_code == 201
            memory_id = UUID(created.json()["id"])

            results = client.get("/memories/search?query=prefers%20concise")
            assert results.status_code == 200
            assert results.json()[0]["id"] == str(memory_id)

            updated = client.put(
                f"/memories/{memory_id}",
                json={
                    "memory_text": "The user prefers brief explanations.",
                    "source_conversation_id": str(conversation.id),
                },
            )
            assert updated.status_code == 200
            assert updated.json()["memory_text"] == (
                "The user prefers brief explanations."
            )

            other_principal = AuthenticatedPrincipal(
                user_id=uuid4(),
                subject="other-api-memory-user",
                issuer=principal.issuer,
                audiences=principal.audiences,
            )
            monkeypatch.setitem(
                app.dependency_overrides,
                require_authenticated_principal,
                lambda: other_principal,
            )
            assert client.get("/memories").json() == []
            assert client.delete(f"/memories/{memory_id}").status_code == 404

            monkeypatch.setitem(
                app.dependency_overrides,
                require_authenticated_principal,
                lambda: principal,
            )
            assert client.delete(f"/memories/{memory_id}").status_code == 204
    finally:
        if memory_id is not None:
            store.delete_memory(user_id, memory_id)
        store.delete_conversation(user_id, conversation.id)
