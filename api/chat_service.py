"""Prompt assembly for the HELIOS chat endpoint."""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from inference.generation_config import GenerationConfig
from inference.inference_engine import GenerationResult
from tokenizer.char_tokenizer import CharTokenizer

from api.memory_store import Message, UserMemory


class ChatInputTooLongError(ValueError):
    """The current user message does not fit in the model's context window."""


class ModelConfig(Protocol):
    block_size: int


class ChatModel(Protocol):
    config: ModelConfig


class ChatEngine(Protocol):
    model: ChatModel
    tokenizer: CharTokenizer

    def generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
    ) -> GenerationResult: ...


def _truncate_to_token_budget(
    text: str,
    token_budget: int,
    tokenizer: CharTokenizer,
    keep_suffix: bool = False,
) -> str:
    if token_budget <= 0:
        return ""
    token_ids = tokenizer.encode(text)
    if len(token_ids) <= token_budget:
        return text

    token_ids = token_ids[-token_budget:] if keep_suffix else token_ids[:token_budget]
    while token_ids:
        truncated = tokenizer.decode(token_ids, skip_special_tokens=False)
        if len(tokenizer.encode(truncated)) <= token_budget:
            return truncated
        if keep_suffix:
            token_ids.pop(0)
        else:
            token_ids.pop()
    return ""


def validate_current_message_fits(
    message: str,
    tokenizer: CharTokenizer,
    context_length: int,
) -> None:
    current_prompt = f"User: {message}\nAssistant: "
    if len(tokenizer.encode(current_prompt)) > context_length:
        raise ChatInputTooLongError(
            "Message is too long for the configured model context window."
        )


def build_chat_prompt(
    history: list[Message],
    memories: list[UserMemory],
    current_message: str,
    current_message_id: UUID,
    tokenizer: CharTokenizer,
    context_length: int,
) -> str:
    current_prompt = f"User: {current_message}\nAssistant: "
    current_prompt_tokens = len(tokenizer.encode(current_prompt))
    if current_prompt_tokens > context_length:
        raise ChatInputTooLongError(
            "Message is too long for the configured model context window."
        )

    remaining = context_length - current_prompt_tokens
    memory_budget = min(remaining, context_length // 3)
    memory_parts: list[str] = []
    for memory in memories:
        prefix = "Memory: "
        suffix = "\n"
        overhead = len(tokenizer.encode(prefix + suffix))
        content_budget = min(
            memory_budget - overhead,
            remaining - overhead,
        )
        if content_budget <= 0:
            break
        content = _truncate_to_token_budget(
            memory.memory_text,
            content_budget,
            tokenizer,
        )
        if not content:
            continue
        part = f"{prefix}{content}{suffix}"
        used = len(tokenizer.encode(part))
        memory_parts.append(part)
        remaining -= used
        memory_budget -= used

    previous_messages = [
        message for message in history if message.id != current_message_id
    ]
    selected_history: list[str] = []
    for message in reversed(previous_messages):
        label = "User: " if message.role == "user" else "Assistant: "
        overhead = len(tokenizer.encode(label + "\n"))
        content_budget = remaining - overhead
        if content_budget <= 0:
            break
        content = _truncate_to_token_budget(
            message.content,
            content_budget,
            tokenizer,
            keep_suffix=True,
        )
        if not content:
            continue
        part = f"{label}{content}\n"
        selected_history.append(part)
        remaining -= len(tokenizer.encode(part))

    prompt = "".join((*memory_parts, *reversed(selected_history), current_prompt))
    if len(tokenizer.encode(prompt)) > context_length:
        raise RuntimeError("Chat prompt exceeded the model context budget.")
    return prompt
