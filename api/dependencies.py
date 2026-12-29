"""Shared FastAPI dependencies."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException, status

from api.chat_service import ChatEngine
from api.memory_store import PostgresMemoryStore, create_store_from_environment
from api.ollama_engine import (
    DEFAULT_CONTEXT_TOKENS,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_URL,
    OllamaEngine,
)
from inference.generation_config import GenerationConfig
from inference.inference_engine import InferenceEngine


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChatRuntime:
    engine: ChatEngine | OllamaEngine
    generation_config: GenerationConfig


def get_memory_store() -> PostgresMemoryStore:
    try:
        return create_store_from_environment()
    except RuntimeError as exc:
        logger.error("PostgreSQL is not configured; set HELIOS_DATABASE_URL.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is not configured.",
        ) from exc


def _create_ollama_runtime() -> ChatRuntime:
    try:
        engine = OllamaEngine(
            model_name=os.environ.get("HELIOS_OLLAMA_MODEL", DEFAULT_MODEL),
            base_url=os.environ.get("HELIOS_OLLAMA_URL", DEFAULT_URL),
            context_tokens=int(
                os.environ.get("HELIOS_OLLAMA_CONTEXT", DEFAULT_CONTEXT_TOKENS)
            ),
        )
    except ValueError as exc:
        logger.error("Invalid Ollama settings: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Local model settings are invalid.",
        ) from exc

    return ChatRuntime(
        engine=engine,
        generation_config=GenerationConfig(max_new_tokens=DEFAULT_MAX_NEW_TOKENS),
    )


@lru_cache(maxsize=1)
def get_chat_runtime() -> ChatRuntime:
    backend = os.environ.get("HELIOS_CHAT_BACKEND", "helios").strip().lower()
    if backend == "ollama":
        return _create_ollama_runtime()
    if backend != "helios":
        logger.error("HELIOS_CHAT_BACKEND must be 'helios' or 'ollama'.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chat backend setting is invalid.",
        )

    project_root = Path(__file__).resolve().parent.parent

    def configured_path(environment_name: str, default: str) -> Path:
        configured_value = os.environ.get(environment_name, default)
        path = Path(configured_value).expanduser()
        return path if path.is_absolute() else project_root / path

    checkpoint_path = configured_path(
        "HELIOS_MODEL_CHECKPOINT",
        "checkpoints/helios_sft_latest_best.pt",
    )
    vocabulary_path = configured_path(
        "HELIOS_TOKENIZER_VOCABULARY",
        "tokenizer/vocab.json",
    )
    generation_config_path = configured_path(
        "HELIOS_GENERATION_CONFIG",
        "configs/generation_config.json",
    )
    try:
        generation_config = GenerationConfig.from_json(generation_config_path)
        if not 1 <= generation_config.max_new_tokens <= 128:
            raise ValueError(
                "Chat generation max_new_tokens must be between 1 and 128."
            )
        requested_device = os.environ.get(
            "HELIOS_MODEL_DEVICE",
            generation_config.device,
        )
        engine = InferenceEngine.from_checkpoint(
            checkpoint_path,
            vocabulary_path,
            requested_device,
        )
        if (
            generation_config.top_k is not None
            and generation_config.top_k > engine.model.config.vocab_size
        ):
            raise ValueError(
                "Generation config top_k exceeds the model vocabulary size."
            )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.error(
            "Unable to load HELIOS chat runtime (%s).",
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="HELIOS model runtime is unavailable.",
        ) from exc

    return ChatRuntime(engine=engine, generation_config=generation_config)
