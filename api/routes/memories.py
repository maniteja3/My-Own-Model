"""User-scoped saved-memory endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from api.auth import AuthenticatedPrincipal, require_authenticated_principal
from api.dependencies import get_memory_store
from api.memory_store import MemoryNotFoundError, PostgresMemoryStore, UserMemory
from api.schemas import MemoryCreateRequest, MemoryUpdateRequest, UserMemoryResponse


router = APIRouter(prefix="/memories", tags=["memories"])


@router.get("/search", response_model=list[UserMemoryResponse])
def search_memories(
    query: str = Query(min_length=1, max_length=200),
    limit: int = Query(default=5, ge=1, le=50),
    principal: AuthenticatedPrincipal = Depends(require_authenticated_principal),
    store: PostgresMemoryStore = Depends(get_memory_store),
) -> list[UserMemory]:
    normalized_query = query.strip()
    if not normalized_query:
        raise HTTPException(
            status_code=422,
            detail="Search query must not be blank.",
        )
    return store.search_memories(principal.user_id, normalized_query, limit)


@router.post(
    "",
    response_model=UserMemoryResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_memory(
    request: MemoryCreateRequest,
    principal: AuthenticatedPrincipal = Depends(require_authenticated_principal),
    store: PostgresMemoryStore = Depends(get_memory_store),
) -> UserMemory:
    return store.save_memory(
        principal.user_id,
        request.memory_text,
        request.source_conversation_id,
    )


@router.get("", response_model=list[UserMemoryResponse])
def list_memories(
    limit: int = Query(default=100, ge=1, le=500),
    principal: AuthenticatedPrincipal = Depends(require_authenticated_principal),
    store: PostgresMemoryStore = Depends(get_memory_store),
) -> list[UserMemory]:
    return store.list_memories(principal.user_id, limit)


@router.put("/{memory_id}", response_model=UserMemoryResponse)
def update_memory(
    memory_id: UUID,
    request: MemoryUpdateRequest,
    principal: AuthenticatedPrincipal = Depends(require_authenticated_principal),
    store: PostgresMemoryStore = Depends(get_memory_store),
) -> UserMemory:
    return store.save_memory(
        principal.user_id,
        request.memory_text,
        request.source_conversation_id,
        memory_id,
    )


@router.delete(
    "/{memory_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
def delete_memory(
    memory_id: UUID,
    principal: AuthenticatedPrincipal = Depends(require_authenticated_principal),
    store: PostgresMemoryStore = Depends(get_memory_store),
) -> Response:
    deleted = store.delete_memory(principal.user_id, memory_id)
    if not deleted:
        raise MemoryNotFoundError("Memory not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
