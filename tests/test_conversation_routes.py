from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Iterator
from uuid import UUID, uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient

from api.auth import AuthenticatedPrincipal, require_authenticated_principal
from api.dependencies import get_memory_store
from api.main import app
from api.memory_store import (
    Conversation,
    MemoryNotFoundError,
    Message,
    PostgresMemoryStore,
)


class StoreStub:
    def __init__(self, user_id: UUID) -> None:
        self.user_id = user_id
        self.conversation: Conversation | None = None
        self.messages: list[Message] = []
        self.last_user_id: UUID | None = None
        self.list_error: psycopg.OperationalError | None = None

    def create_conversation(self, user_id: UUID, title: str) -> Conversation:
        self.last_user_id = user_id
        now = datetime.now(timezone.utc)
        self.conversation = Conversation(
            id=uuid4(),
            user_id=user_id,
            title=title,
            summary=None,
            created_at=now,
            updated_at=now,
        )
        return self.conversation

    def list_conversations(self, user_id: UUID, limit: int) -> list[Conversation]:
        self.last_user_id = user_id
        if self.list_error is not None:
            raise self.list_error
        if self.conversation is None or self.conversation.user_id != user_id:
            return []
        return [self.conversation][:limit]

    def get_conversation(
        self,
        user_id: UUID,
        conversation_id: UUID,
    ) -> Conversation:
        self.last_user_id = user_id
        if (
            self.conversation is None
            or self.conversation.user_id != user_id
            or self.conversation.id != conversation_id
        ):
            raise MemoryNotFoundError("Conversation not found.")
        return self.conversation

    def delete_conversation(self, user_id: UUID, conversation_id: UUID) -> bool:
        self.last_user_id = user_id
        if (
            self.conversation is None
            or self.conversation.user_id != user_id
            or self.conversation.id != conversation_id
        ):
            return False
        self.conversation = None
        self.messages.clear()
        return True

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
            content=content,
            created_at=datetime.now(timezone.utc),
        )
        self.messages.append(message)
        return message

    def list_messages(
        self,
        user_id: UUID,
        conversation_id: UUID,
        limit: int,
    ) -> list[Message]:
        self.get_conversation(user_id, conversation_id)
        return self.messages[-limit:]


@pytest.fixture
def authenticated_client(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, StoreStub, AuthenticatedPrincipal]]:
    user_id = uuid4()
    principal = AuthenticatedPrincipal(
        user_id=user_id,
        subject="conversation-test-user",
        issuer="http://localhost:8081/realms/helios",
        audiences=("helios-api",),
    )
    store = StoreStub(user_id)
    monkeypatch.setitem(
        app.dependency_overrides,
        require_authenticated_principal,
        lambda: principal,
    )
    monkeypatch.setitem(app.dependency_overrides, get_memory_store, lambda: store)

    with TestClient(app) as client:
        yield client, store, principal


def test_conversation_create_list_and_get_use_authenticated_owner(
    authenticated_client: tuple[TestClient, StoreStub, AuthenticatedPrincipal],
) -> None:
    client, store, principal = authenticated_client

    created = client.post("/conversations", json={"title": "  HELIOS tests  "})

    assert created.status_code == 201
    assert created.json()["title"] == "HELIOS tests"
    assert "user_id" not in created.json()
    assert store.last_user_id == principal.user_id
    conversation_id = created.json()["id"]

    listed = client.get("/conversations?limit=10")
    fetched = client.get(f"/conversations/{conversation_id}")

    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert fetched.status_code == 200
    assert fetched.json()["id"] == conversation_id
    assert store.last_user_id == principal.user_id


def test_message_create_and_history_routes(
    authenticated_client: tuple[TestClient, StoreStub, AuthenticatedPrincipal],
) -> None:
    client, store, principal = authenticated_client
    conversation = store.create_conversation(principal.user_id, "Test")

    created = client.post(
        f"/conversations/{conversation.id}/messages",
        json={"role": "user", "content": "  Remember this.  "},
    )
    history = client.get(f"/conversations/{conversation.id}/messages")

    assert created.status_code == 201
    assert created.json()["content"] == "Remember this."
    assert "user_id" not in created.json()
    assert history.status_code == 200
    assert [item["id"] for item in history.json()] == [created.json()["id"]]
    assert store.last_user_id == principal.user_id


def test_conversation_delete_returns_no_content(
    authenticated_client: tuple[TestClient, StoreStub, AuthenticatedPrincipal],
) -> None:
    client, store, principal = authenticated_client
    conversation = store.create_conversation(principal.user_id, "Delete me")

    response = client.delete(f"/conversations/{conversation.id}")

    assert response.status_code == 204
    assert response.content == b""
    assert store.last_user_id == principal.user_id


def test_request_cannot_supply_owner_id(
    authenticated_client: tuple[TestClient, StoreStub, AuthenticatedPrincipal],
) -> None:
    client, store, principal = authenticated_client

    response = client.post(
        "/conversations",
        json={"title": "Not allowed", "user_id": str(uuid4())},
    )

    assert response.status_code == 422
    assert store.conversation is None
    assert store.last_user_id is None
    assert principal.user_id == store.user_id


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/conversations", {"title": "   "}),
        ("/conversations/not-a-uuid/messages", {"role": "user", "content": "hello"}),
        (
            f"/conversations/{uuid4()}/messages",
            {"role": "system", "content": "hello"},
        ),
        (
            f"/conversations/{uuid4()}/messages",
            {"role": "user", "content": "   "},
        ),
    ],
)
def test_invalid_conversation_requests_return_422(
    authenticated_client: tuple[TestClient, StoreStub, AuthenticatedPrincipal],
    path: str,
    body: dict[str, str],
) -> None:
    client = authenticated_client[0]

    response = client.post(path, json=body)

    assert response.status_code == 422


def test_invalid_pagination_limit_returns_422(
    authenticated_client: tuple[TestClient, StoreStub, AuthenticatedPrincipal],
) -> None:
    client = authenticated_client[0]

    response = client.get("/conversations?limit=0")

    assert response.status_code == 422


def test_unknown_or_foreign_conversation_returns_generic_404(
    authenticated_client: tuple[TestClient, StoreStub, AuthenticatedPrincipal],
) -> None:
    client = authenticated_client[0]

    response = client.get(f"/conversations/{uuid4()}")

    assert response.status_code == 404
    assert response.json() == {"detail": "Resource not found."}


def test_database_unavailable_returns_generic_503(
    authenticated_client: tuple[TestClient, StoreStub, AuthenticatedPrincipal],
) -> None:
    client, store, principal = authenticated_client
    store.list_error = psycopg.OperationalError("private connection detail")

    response = client.get("/conversations")

    assert response.status_code == 503
    assert "private connection detail" not in response.text
    assert principal.user_id == store.user_id


def test_conversations_require_bearer_authentication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HELIOS_DATABASE_URL", raising=False)

    with TestClient(app) as client:
        response = client.get("/conversations")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.skipif(
    not os.environ.get("HELIOS_TEST_DATABASE_URL"),
    reason="Set HELIOS_TEST_DATABASE_URL to run PostgreSQL API integration tests.",
)
def test_conversation_routes_persist_and_enforce_postgres_owner_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = PostgresMemoryStore(os.environ["HELIOS_TEST_DATABASE_URL"])
    store.apply_schema()
    user_id = uuid4()
    principal = AuthenticatedPrincipal(
        user_id=user_id,
        subject="api-postgres-test-user",
        issuer="http://localhost:8081/realms/helios",
        audiences=("helios-api",),
    )
    monkeypatch.setitem(
        app.dependency_overrides,
        require_authenticated_principal,
        lambda: principal,
    )
    monkeypatch.setitem(app.dependency_overrides, get_memory_store, lambda: store)
    conversation_id: UUID | None = None
    try:
        with TestClient(app) as client:
            created = client.post(
                "/conversations",
                json={"title": "PostgreSQL API integration"},
            )
            assert created.status_code == 201
            conversation_id = UUID(created.json()["id"])

            added = client.post(
                f"/conversations/{conversation_id}/messages",
                json={"role": "user", "content": "Persist this message."},
            )
            history = client.get(
                f"/conversations/{conversation_id}/messages",
            )
            assert added.status_code == 201
            assert history.status_code == 200
            assert [message["id"] for message in history.json()] == [
                added.json()["id"]
            ]

            other_principal = AuthenticatedPrincipal(
                user_id=uuid4(),
                subject="different-api-test-user",
                issuer=principal.issuer,
                audiences=principal.audiences,
            )
            monkeypatch.setitem(
                app.dependency_overrides,
                require_authenticated_principal,
                lambda: other_principal,
            )
            foreign_read = client.get(f"/conversations/{conversation_id}")
            assert foreign_read.status_code == 404

            monkeypatch.setitem(
                app.dependency_overrides,
                require_authenticated_principal,
                lambda: principal,
            )
            deleted = client.delete(f"/conversations/{conversation_id}")
            assert deleted.status_code == 204
    finally:
        if conversation_id is not None:
            store.delete_conversation(user_id, conversation_id)
