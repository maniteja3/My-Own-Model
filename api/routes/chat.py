"""Authenticated chat endpoint backed by HELIOS or a local Ollama model."""

from __future__ import annotations

import logging
from dataclasses import replace

from fastapi import APIRouter, Depends, HTTPException, status

from api.auth import AuthenticatedPrincipal, require_authenticated_principal
from api.chat_service import (
    ChatInputTooLongError,
    build_chat_prompt,
    validate_current_message_fits,
)
from api.dependencies import ChatRuntime, get_chat_runtime, get_memory_store
from api.fact_retrieval import retrieve_country_capital_answer
from api.memory_store import (
    MemoryService,
    PostgresMemoryStore,
)
from api.ollama_engine import OllamaEngine, OllamaError, build_ollama_messages
from api.schemas import ChatRequest, ChatResponse


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", response_model=ChatResponse)
def create_chat_response(
    request: ChatRequest,
    principal: AuthenticatedPrincipal = Depends(require_authenticated_principal),
    store: PostgresMemoryStore = Depends(get_memory_store),
    runtime: ChatRuntime = Depends(get_chat_runtime),
) -> ChatResponse:
    engine = runtime.engine
    try:
        if isinstance(engine, OllamaEngine):
            if len(request.message) > engine.character_budget:
                raise ChatInputTooLongError(
                    "Message is too long for the configured model context window."
                )
        else:
            validate_current_message_fits(
                request.message,
                engine.tokenizer,
                engine.model.config.block_size,
            )
    except ChatInputTooLongError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    if request.conversation_id is None:
        conversation = store.create_conversation(
            principal.user_id,
            request.message[:160],
        )
    else:
        conversation = store.get_conversation(
            principal.user_id,
            request.conversation_id,
        )

    user_message = store.add_message(
        principal.user_id,
        conversation.id,
        "user",
        request.message,
    )
    try:
        retrieved_answer = retrieve_country_capital_answer(request.message)
    except (OSError, ValueError) as exc:
        logger.error(
            "HELIOS local knowledge lookup failed (%s).",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="HELIOS local knowledge is unavailable.",
        ) from exc

    if retrieved_answer is not None:
        assistant_message = store.add_message(
            principal.user_id,
            conversation.id,
            "assistant",
            retrieved_answer,
        )
        return ChatResponse(
            conversation=conversation,
            user_message=user_message,
            assistant_message=assistant_message,
            generated_tokens=0,
            inference_seconds=0.0,
            stop_reason="retrieved",
            response_source="knowledge_base",
        )

    history, memories = MemoryService(store).get_context(
        principal.user_id,
        conversation.id,
        request.message,
        history_limit=12,
        memory_limit=3,
    )
    if isinstance(engine, OllamaEngine):
        prompt = build_ollama_messages(
            history,
            memories,
            request.message,
            user_message.id,
            engine.character_budget,
        )
    else:
        prompt = build_chat_prompt(
            history,
            memories,
            request.message,
            user_message.id,
            engine.tokenizer,
            engine.model.config.block_size,
        )
    generation_config = runtime.generation_config
    if request.max_new_tokens is not None:
        generation_config = replace(
            generation_config,
            max_new_tokens=request.max_new_tokens,
        )

    try:
        result = engine.generate(prompt, generation_config)
    except OllamaError as exc:
        logger.error("Conversation %s: %s", conversation.id, exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "The local model is unavailable. Check that Ollama is running "
                "and the model is downloaded."
            ),
        ) from exc
    except (RuntimeError, ValueError) as exc:
        logger.error(
            "HELIOS generation failed for conversation %s (%s).",
            conversation.id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="HELIOS could not generate a response.",
        ) from exc

    completion = result.completion.strip()
    if not completion:
        logger.warning(
            "HELIOS generated an empty response for conversation %s.",
            conversation.id,
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="HELIOS generated an empty response.",
        )

    assistant_message = store.add_message(
        principal.user_id,
        conversation.id,
        "assistant",
        completion,
    )
    return ChatResponse(
        conversation=conversation,
        user_message=user_message,
        assistant_message=assistant_message,
        generated_tokens=result.generated_tokens,
        inference_seconds=result.elapsed_seconds,
        stop_reason=result.stop_reason,
        response_source="model",
    )
