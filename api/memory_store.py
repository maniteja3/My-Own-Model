"""PostgreSQL persistence for HELIOS AI conversations and user memories."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol
from uuid import UUID, uuid4

import psycopg
from psycopg.rows import dict_row


class MemoryNotFoundError(LookupError):
    """Raised when a record is missing or does not belong to the requesting user."""


@dataclass(frozen=True)
class Conversation:
    id: UUID
    user_id: UUID
    title: str
    summary: str | None
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class Message:
    id: UUID
    user_id: UUID
    conversation_id: UUID
    role: str
    content: str
    created_at: datetime


@dataclass(frozen=True)
class UserMemory:
    id: UUID
    user_id: UUID
    memory_text: str
    source_conversation_id: UUID | None
    created_at: datetime
    updated_at: datetime
    relevance: float | None = None


class ConversationSummarizer(Protocol):
    def __call__(self, messages: list[Message]) -> str: ...


class MemoryRepository(Protocol):
    def list_messages(
        self,
        user_id: UUID,
        conversation_id: UUID,
        limit: int = 100,
    ) -> list[Message]: ...

    def update_conversation_summary(
        self,
        user_id: UUID,
        conversation_id: UUID,
        summary: str,
    ) -> Conversation: ...

    def search_memories(
        self,
        user_id: UUID,
        query: str,
        limit: int = 5,
    ) -> list[UserMemory]: ...


class PostgresMemoryStore:
    def __init__(self, database_url: str | None = None) -> None:
        resolved_url = database_url or os.environ.get("HELIOS_DATABASE_URL")
        if not resolved_url:
            raise RuntimeError(
                "Set HELIOS_DATABASE_URL to a PostgreSQL connection URL before "
                "using the memory store."
            )
        self._database_url = resolved_url

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self._database_url, row_factory=dict_row)

    def apply_schema(self) -> None:
        migration_path = (
            Path(__file__).resolve().parent
            / "migrations"
            / "001_memory.sql"
        )
        migration_sql = migration_path.read_text(encoding="utf-8")
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(migration_sql)

    @staticmethod
    def _conversation_from_row(row: dict[str, object]) -> Conversation:
        return Conversation(
            id=row["id"],
            user_id=row["user_id"],
            title=row["title"],
            summary=row["summary"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _message_from_row(row: dict[str, object]) -> Message:
        return Message(
            id=row["id"],
            user_id=row["user_id"],
            conversation_id=row["conversation_id"],
            role=row["role"],
            content=row["content"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _memory_from_row(row: dict[str, object]) -> UserMemory:
        return UserMemory(
            id=row["id"],
            user_id=row["user_id"],
            memory_text=row["memory_text"],
            source_conversation_id=row["source_conversation_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            relevance=row.get("relevance"),
        )

    def create_conversation(
        self,
        user_id: UUID,
        title: str = "New conversation",
    ) -> Conversation:
        normalized_title = title.strip()
        if not normalized_title or len(normalized_title) > 160:
            raise ValueError("Conversation title must contain 1 to 160 characters.")
        conversation_id = uuid4()
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO conversations (id, user_id, title)
                    VALUES (%s, %s, %s)
                    RETURNING id, user_id, title, summary, created_at, updated_at
                    """,
                    (conversation_id, user_id, normalized_title),
                )
                row = cursor.fetchone()
        if row is None:
            raise RuntimeError("PostgreSQL did not return the created conversation.")
        return self._conversation_from_row(row)

    def list_conversations(
        self,
        user_id: UUID,
        limit: int = 50,
    ) -> list[Conversation]:
        if not 1 <= limit <= 200:
            raise ValueError("limit must be between 1 and 200.")
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT id, user_id, title, summary, created_at, updated_at
                    FROM conversations
                    WHERE user_id = %s
                    ORDER BY updated_at DESC, id
                    LIMIT %s
                    """,
                    (user_id, limit),
                )
                rows = cursor.fetchall()
        return [self._conversation_from_row(row) for row in rows]

    def get_conversation(
        self,
        user_id: UUID,
        conversation_id: UUID,
    ) -> Conversation:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT id, user_id, title, summary, created_at, updated_at
                    FROM conversations
                    WHERE id = %s AND user_id = %s
                    """,
                    (conversation_id, user_id),
                )
                row = cursor.fetchone()
        if row is None:
            raise MemoryNotFoundError("Conversation not found.")
        return self._conversation_from_row(row)

    def add_message(
        self,
        user_id: UUID,
        conversation_id: UUID,
        role: str,
        content: str,
    ) -> Message:
        if role not in {"user", "assistant"}:
            raise ValueError("Message role must be 'user' or 'assistant'.")
        normalized_content = content.strip()
        if not normalized_content or len(normalized_content) > 100000:
            raise ValueError("Message content must contain 1 to 100000 characters.")
        message_id = uuid4()
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT 1
                    FROM conversations
                    WHERE id = %s AND user_id = %s
                    FOR UPDATE
                    """,
                    (conversation_id, user_id),
                )
                if cursor.fetchone() is None:
                    raise MemoryNotFoundError("Conversation not found.")
                cursor.execute(
                    """
                    INSERT INTO messages
                        (id, conversation_id, user_id, role, content)
                    VALUES (%s, %s, %s, %s, %s)
                    RETURNING id, user_id, conversation_id, role, content, created_at
                    """,
                    (
                        message_id,
                        conversation_id,
                        user_id,
                        role,
                        normalized_content,
                    ),
                )
                row = cursor.fetchone()
                cursor.execute(
                    """
                    UPDATE conversations
                    SET updated_at = now()
                    WHERE id = %s AND user_id = %s
                    """,
                    (conversation_id, user_id),
                )
        if row is None:
            raise RuntimeError("PostgreSQL did not return the created message.")
        return self._message_from_row(row)

    def list_messages(
        self,
        user_id: UUID,
        conversation_id: UUID,
        limit: int = 100,
    ) -> list[Message]:
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000.")
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT id, user_id, conversation_id, role, content, created_at
                    FROM messages
                    WHERE user_id = %s AND conversation_id = %s
                    ORDER BY created_at DESC, id DESC
                    LIMIT %s
                    """,
                    (user_id, conversation_id, limit),
                )
                rows = cursor.fetchall()
                cursor.execute(
                    """
                    SELECT 1
                    FROM conversations
                    WHERE id = %s AND user_id = %s
                    """,
                    (conversation_id, user_id),
                )
                owned_conversation = cursor.fetchone()
        if owned_conversation is None:
            raise MemoryNotFoundError("Conversation not found.")
        return [self._message_from_row(row) for row in reversed(rows)]

    def update_conversation_summary(
        self,
        user_id: UUID,
        conversation_id: UUID,
        summary: str,
    ) -> Conversation:
        normalized_summary = summary.strip()
        if not normalized_summary or len(normalized_summary) > 4000:
            raise ValueError("Summary must contain 1 to 4000 characters.")
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE conversations
                    SET summary = %s, updated_at = now()
                    WHERE id = %s AND user_id = %s
                    RETURNING id, user_id, title, summary, created_at, updated_at
                    """,
                    (normalized_summary, conversation_id, user_id),
                )
                row = cursor.fetchone()
        if row is None:
            raise MemoryNotFoundError("Conversation not found.")
        return self._conversation_from_row(row)

    def delete_conversation(
        self,
        user_id: UUID,
        conversation_id: UUID,
    ) -> bool:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE user_memories
                    SET source_conversation_id = NULL, updated_at = now()
                    WHERE user_id = %s AND source_conversation_id = %s
                    """,
                    (user_id, conversation_id),
                )
                cursor.execute(
                    """
                    DELETE FROM conversations
                    WHERE id = %s AND user_id = %s
                    """,
                    (conversation_id, user_id),
                )
                return cursor.rowcount == 1

    def save_memory(
        self,
        user_id: UUID,
        memory_text: str,
        source_conversation_id: UUID | None = None,
        memory_id: UUID | None = None,
    ) -> UserMemory:
        normalized_text = memory_text.strip()
        if not normalized_text or len(normalized_text) > 4000:
            raise ValueError("Memory must contain 1 to 4000 characters.")
        with self._connect() as connection:
            with connection.cursor() as cursor:
                if source_conversation_id is not None:
                    cursor.execute(
                        """
                        SELECT 1
                        FROM conversations
                        WHERE id = %s AND user_id = %s
                        """,
                        (source_conversation_id, user_id),
                    )
                    if cursor.fetchone() is None:
                        raise MemoryNotFoundError("Conversation not found.")

                if memory_id is None:
                    memory_id = uuid4()
                    cursor.execute(
                        """
                        INSERT INTO user_memories
                            (id, user_id, memory_text, source_conversation_id)
                        VALUES (%s, %s, %s, %s)
                        RETURNING id, user_id, memory_text,
                                  source_conversation_id, created_at, updated_at
                        """,
                        (
                            memory_id,
                            user_id,
                            normalized_text,
                            source_conversation_id,
                        ),
                    )
                else:
                    cursor.execute(
                        """
                        UPDATE user_memories
                        SET memory_text = %s,
                            source_conversation_id = %s,
                            updated_at = now()
                        WHERE id = %s AND user_id = %s
                        RETURNING id, user_id, memory_text,
                                  source_conversation_id, created_at, updated_at
                        """,
                        (
                            normalized_text,
                            source_conversation_id,
                            memory_id,
                            user_id,
                        ),
                    )
                row = cursor.fetchone()
        if row is None:
            raise MemoryNotFoundError("Memory not found.")
        return self._memory_from_row(row)

    def list_memories(
        self,
        user_id: UUID,
        limit: int = 100,
    ) -> list[UserMemory]:
        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500.")
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT id, user_id, memory_text, source_conversation_id,
                           created_at, updated_at
                    FROM user_memories
                    WHERE user_id = %s
                    ORDER BY updated_at DESC, id
                    LIMIT %s
                    """,
                    (user_id, limit),
                )
                rows = cursor.fetchall()
        return [self._memory_from_row(row) for row in rows]

    def search_memories(
        self,
        user_id: UUID,
        query: str,
        limit: int = 5,
    ) -> list[UserMemory]:
        normalized_query = query.strip()
        if not normalized_query:
            return []
        if not 1 <= limit <= 50:
            raise ValueError("limit must be between 1 and 50.")
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT id, user_id, memory_text, source_conversation_id,
                           created_at, updated_at,
                           ts_rank(
                               to_tsvector('simple', memory_text),
                               plainto_tsquery('simple', %s)
                           ) AS relevance
                    FROM user_memories
                    WHERE user_id = %s
                      AND to_tsvector('simple', memory_text)
                          @@ plainto_tsquery('simple', %s)
                    ORDER BY relevance DESC, updated_at DESC, id
                    LIMIT %s
                    """,
                    (normalized_query, user_id, normalized_query, limit),
                )
                rows = cursor.fetchall()
        return [self._memory_from_row(row) for row in rows]

    def delete_memory(self, user_id: UUID, memory_id: UUID) -> bool:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "DELETE FROM user_memories WHERE id = %s AND user_id = %s",
                    (memory_id, user_id),
                )
                return cursor.rowcount == 1


class MemoryService:
    """User-scoped memory workflows; summary generation is injected explicitly."""

    def __init__(self, store: MemoryRepository) -> None:
        self.store = store

    def summarize_conversation(
        self,
        user_id: UUID,
        conversation_id: UUID,
        summarizer: ConversationSummarizer,
    ) -> Conversation:
        messages = self.store.list_messages(
            user_id,
            conversation_id,
            limit=1000,
        )
        if not messages:
            raise ValueError("Cannot summarize a conversation with no messages.")
        summary = summarizer(messages)
        if not isinstance(summary, str):
            raise TypeError("Summarizer must return text.")
        return self.store.update_conversation_summary(
            user_id,
            conversation_id,
            summary,
        )

    def get_context(
        self,
        user_id: UUID,
        conversation_id: UUID,
        query: str,
        history_limit: int = 12,
        memory_limit: int = 5,
    ) -> tuple[list[Message], list[UserMemory]]:
        messages = self.store.list_messages(
            user_id,
            conversation_id,
            limit=history_limit,
        )
        memories = self.store.search_memories(
            user_id,
            query,
            limit=memory_limit,
        )
        return messages, memories


def create_store_from_environment() -> PostgresMemoryStore:
    return PostgresMemoryStore()
