"""Pydantic request and response models for HELIOS API routes."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ConversationCreateRequest(RequestModel):
    title: str = Field(default="New conversation", min_length=1, max_length=160)


class MessageCreateRequest(RequestModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=100000)


class ChatRequest(RequestModel):
    message: str = Field(min_length=1, max_length=100000)
    conversation_id: UUID | None = None
    max_new_tokens: int | None = Field(default=None, ge=1, le=128, strict=True)


class MemoryCreateRequest(RequestModel):
    memory_text: str = Field(min_length=1, max_length=4000)
    source_conversation_id: UUID | None = None


class MemoryUpdateRequest(RequestModel):
    memory_text: str = Field(min_length=1, max_length=4000)
    source_conversation_id: UUID | None = None


class ConversationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    title: str
    summary: str | None
    created_at: datetime
    updated_at: datetime


class MessageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    conversation_id: UUID
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime


class ChatResponse(BaseModel):
    conversation: ConversationResponse
    user_message: MessageResponse
    assistant_message: MessageResponse
    generated_tokens: int
    inference_seconds: float
    stop_reason: str
    response_source: Literal["model", "knowledge_base"]


class UserMemoryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    memory_text: str
    source_conversation_id: UUID | None
    created_at: datetime
    updated_at: datetime
    relevance: float | None = None
