"""Sampling settings for HELIOS AI text generation."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 120
    temperature: float = 0.8
    top_k: int | None = 20
    top_p: float = 1.0
    stop_on_eos: bool = True
    device: str = "auto"

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_new_tokens, bool)
            or not isinstance(self.max_new_tokens, int)
            or self.max_new_tokens < 0
        ):
            raise ValueError("max_new_tokens must be a non-negative integer.")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("temperature must be a finite positive number.")
        if self.top_k is not None and (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or self.top_k < 1
        ):
            raise ValueError("top_k must be None or a positive integer.")
        if (
            isinstance(self.top_p, bool)
            or not isinstance(self.top_p, (int, float))
            or not math.isfinite(self.top_p)
            or not 0 < self.top_p <= 1
        ):
            raise ValueError("top_p must be greater than 0 and at most 1.")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be one of: auto, cpu, cuda.")

    @classmethod
    def from_json(cls, path: Path) -> GenerationConfig:
        config_data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(config_data, dict):
            raise ValueError("Generation configuration must be a JSON object.")
        return cls(**config_data)
