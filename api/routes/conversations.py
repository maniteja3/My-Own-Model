"""User-scoped conversation and message endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query, Response, status

from api.auth import AuthenticatedPrincipal, require_authenticated_principal
from api.dependencies import get_memory_store
from api.memory_store import (
    Conversation,
    MemoryNotFoundError,
    Message,
    PostgresMemoryStore,
)
from api.schemas import (
    ConversationCreateRequest,
    ConversationResponse,
    MessageCreateRequest,
    MessageResponse,
)


router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.post(
    "",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_conversation(
    request: ConversationCreateRequest,
    principal: AuthenticatedPrincipal = Depends(require_authenticated_principal),
    store: PostgresMemoryStore = Depends(get_memory_store),
) -> Conversation:
    return store.create_conversation(principal.user_id, request.title)


@router.get("", response_model=list[ConversationResponse])
def list_conversations(
    limit: int = Query(default=50, ge=1, le=200),
    principal: AuthenticatedPrincipal = Depends(require_authenticated_principal),
    store: PostgresMemoryStore = Depends(get_memory_store),
) -> list[Conversation]:
    return store.list_conversations(principal.user_id, limit)


@router.get("/{conversation_id}", response_model=ConversationResponse)
def get_conversation(
    conversation_id: UUID,
    principal: AuthenticatedPrincipal = Depends(require_authenticated_principal),
    store: PostgresMemoryStore = Depends(get_memory_store),
) -> Conversation:
    return store.get_conversation(principal.user_id, conversation_id)


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
def delete_conversation(
    conversation_id: UUID,
    principal: AuthenticatedPrincipal = Depends(require_authenticated_principal),
    store: PostgresMemoryStore = Depends(get_memory_store),
) -> Response:
    deleted = store.delete_conversation(principal.user_id, conversation_id)
    if not deleted:
        raise MemoryNotFoundError("Conversation not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{conversation_id}/messages",
    response_model=MessageResponse,
    status_code=status.HTTP_201_CREATED,
)
def add_message(
    conversation_id: UUID,
    request: MessageCreateRequest,
    principal: AuthenticatedPrincipal = Depends(require_authenticated_principal),
    store: PostgresMemoryStore = Depends(get_memory_store),
) -> Message:
    return store.add_message(
        principal.user_id,
        conversation_id,
        request.role,
        request.content,
    )


@router.get("/{conversation_id}/messages", response_model=list[MessageResponse])
def list_messages(
    conversation_id: UUID,
    limit: int = Query(default=100, ge=1, le=1000),
    principal: AuthenticatedPrincipal = Depends(require_authenticated_principal),
    store: PostgresMemoryStore = Depends(get_memory_store),
) -> list[Message]:
    return store.list_messages(principal.user_id, conversation_id, limit)
