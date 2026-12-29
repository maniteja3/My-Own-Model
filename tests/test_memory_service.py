from __future__ import annotations

import os
from datetime import datetime, timezone
from uuid import UUID, uuid4

import pytest

from api.memory_store import (
    Conversation,
    Message,
    MemoryService,
    PostgresMemoryStore,
    UserMemory,
)


def test_store_requires_explicit_database_configuration(monkeypatch) -> None:
    monkeypatch.delenv("HELIOS_DATABASE_URL", raising=False)

    with pytest.raises(RuntimeError, match="HELIOS_DATABASE_URL"):
        PostgresMemoryStore()


def test_memory_service_injects_summarizer_and_stores_its_result() -> None:
    user_id = uuid4()
    conversation_id = uuid4()
    now = datetime.now(timezone.utc)
    conversation = Conversation(
        id=conversation_id,
        user_id=user_id,
        title="Test",
        summary="A concise summary.",
        created_at=now,
        updated_at=now,
    )
    message = Message(
        id=uuid4(),
        user_id=user_id,
        conversation_id=conversation_id,
        role="user",
        content="Please keep it brief.",
        created_at=now,
    )

    class StoreStub:
        def __init__(self) -> None:
            self.saved_summary: str | None = None
            self.messages: list[Message] = []

        def list_messages(
            self,
            received_user_id: UUID,
            received_conversation_id: UUID,
            limit: int,
        ) -> list[Message]:
            assert received_user_id == user_id
            assert received_conversation_id == conversation_id
            assert limit == 1000
            self.messages = [message]
            return self.messages

        def update_conversation_summary(
            self,
            received_user_id: UUID,
            received_conversation_id: UUID,
            summary: str,
        ) -> Conversation:
            assert received_user_id == user_id
            assert received_conversation_id == conversation_id
            self.saved_summary = summary
            return conversation

    store = StoreStub()
    service = MemoryService(store)

    updated = service.summarize_conversation(
        user_id,
        conversation_id,
        lambda messages: f"Saved: {messages[0].content}",
    )

    assert updated.summary == "A concise summary."
    assert store.saved_summary == "Saved: Please keep it brief."
    assert store.messages == [message]


def test_memory_service_rejects_empty_conversation_summary() -> None:
    user_id = uuid4()
    conversation_id = uuid4()

    class EmptyStore:
        def list_messages(
            self,
            received_user_id: UUID,
            received_conversation_id: UUID,
            limit: int,
        ) -> list[Message]:
            assert received_user_id == user_id
            assert received_conversation_id == conversation_id
            assert limit == 1000
            return []

        def update_conversation_summary(
            self,
            received_user_id: UUID,
            received_conversation_id: UUID,
            summary: str,
        ) -> Conversation:
            assert received_user_id == user_id
            assert received_conversation_id == conversation_id
            assert summary
            raise AssertionError("An empty conversation must not be summarized.")

        def search_memories(
            self,
            received_user_id: UUID,
            query: str,
            limit: int = 5,
        ) -> list[UserMemory]:
            assert isinstance(received_user_id, UUID)
            assert isinstance(query, str)
            assert limit > 0
            return []

    service = MemoryService(EmptyStore())

    def summarizer(messages: list[Message]) -> str:
        assert not messages
        return "summary"

    with pytest.raises(ValueError, match="no messages"):
        service.summarize_conversation(
            user_id,
            conversation_id,
            summarizer,
        )


def test_memory_service_builds_context_with_user_scoped_history_and_search() -> None:
    user_id = uuid4()
    conversation_id = uuid4()
    now = datetime.now(timezone.utc)
    message = Message(
        id=uuid4(),
        user_id=user_id,
        conversation_id=conversation_id,
        role="assistant",
        content="You prefer concise answers.",
        created_at=now,
    )
    memory = UserMemory(
        id=uuid4(),
        user_id=user_id,
        memory_text="The user prefers concise answers.",
        source_conversation_id=None,
        created_at=now,
        updated_at=now,
        relevance=0.7,
    )

    class ContextStore:
        def list_messages(
            self,
            received_user_id: UUID,
            received_conversation_id: UUID,
            limit: int,
        ) -> list[Message]:
            assert received_user_id == user_id
            assert received_conversation_id == conversation_id
            assert limit == 6
            return [message]

        def update_conversation_summary(
            self,
            received_user_id: UUID,
            received_conversation_id: UUID,
            summary: str,
        ) -> Conversation:
            assert received_user_id == user_id
            assert received_conversation_id == conversation_id
            assert summary
            raise AssertionError("Context retrieval must not update summaries.")

        def search_memories(
            self,
            received_user_id: UUID,
            query: str,
            limit: int,
        ) -> list[UserMemory]:
            assert received_user_id == user_id
            assert query == "response style"
            assert limit == 2
            return [memory]

    service = MemoryService(ContextStore())

    history, memories = service.get_context(
        user_id,
        conversation_id,
        "response style",
        history_limit=6,
        memory_limit=2,
    )

    assert history == [message]
    assert memories == [memory]


@pytest.mark.skipif(
    not os.environ.get("HELIOS_TEST_DATABASE_URL"),
    reason="Set HELIOS_TEST_DATABASE_URL to run PostgreSQL integration tests.",
)
def test_postgres_memory_isolation_and_lifecycle() -> None:
    database_url = os.environ["HELIOS_TEST_DATABASE_URL"]
    store = PostgresMemoryStore(database_url)
    store.apply_schema()
    owner_id = uuid4()
    other_user_id = uuid4()
    conversation = store.create_conversation(owner_id, "Memory integration test")
    memory = None
    try:
        message = store.add_message(
            owner_id,
            conversation.id,
            "user",
            "I prefer short explanations.",
        )
        assert message.content == "I prefer short explanations."
        assert store.list_messages(owner_id, conversation.id) == [message]
        with pytest.raises(LookupError):
            store.get_conversation(other_user_id, conversation.id)

        memory = store.save_memory(
            owner_id,
            "The user prefers short explanations.",
            source_conversation_id=conversation.id,
        )
        assert store.search_memories(owner_id, "prefers short", limit=5)
        assert store.search_memories(other_user_id, "prefers short", limit=5) == []
        assert store.save_memory(
            owner_id,
            "The user prefers concise explanations.",
            memory_id=memory.id,
        ).id == memory.id
        assert store.delete_memory(other_user_id, memory.id) is False
        assert store.delete_memory(owner_id, memory.id) is True
    finally:
        if memory is not None:
            store.delete_memory(owner_id, memory.id)
        store.delete_conversation(owner_id, conversation.id)
