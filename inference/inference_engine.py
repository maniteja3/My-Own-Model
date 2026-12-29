"""Checkpoint loading and autoregressive text generation for HELIOS AI."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from inference.generation_config import GenerationConfig
from model.transformer import TransformerConfig, TransformerLanguageModel
from tokenizer.char_tokenizer import CharTokenizer


@dataclass(frozen=True)
class GenerationResult:
    prompt: str
    text: str
    completion: str
    generated_token_ids: tuple[int, ...]
    elapsed_seconds: float
    stop_reason: str

    @property
    def generated_tokens(self) -> int:
        return len(self.generated_token_ids)

    @property
    def tokens_per_second(self) -> float:
        if self.elapsed_seconds <= 0:
            return 0.0
        return self.generated_tokens / self.elapsed_seconds


class InferenceEngine:
    def __init__(
        self,
        model: TransformerLanguageModel,
        tokenizer: CharTokenizer,
        device: torch.device,
    ) -> None:
        if tokenizer.vocab_size != model.config.vocab_size:
            raise ValueError(
                f"Tokenizer vocabulary size ({tokenizer.vocab_size}) does not "
                f"match model vocabulary size ({model.config.vocab_size})."
            )
        self.model = model.to(device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = device

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        vocabulary_path: Path,
        device: str = "auto",
    ) -> InferenceEngine:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        if not vocabulary_path.is_file():
            raise FileNotFoundError(f"Tokenizer vocabulary not found: {vocabulary_path}")

        resolved_device = cls._resolve_device(device)
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
            raise ValueError("Unsupported or invalid checkpoint format.")

        model_config_data = checkpoint.get("model_config")
        state_dict = checkpoint.get("model_state_dict")
        if not isinstance(model_config_data, dict) or not isinstance(state_dict, dict):
            raise ValueError("Checkpoint is missing model configuration or weights.")

        model_config = TransformerConfig(**model_config_data)
        tokenizer = CharTokenizer.load(vocabulary_path)
        if tokenizer.vocab_size != model_config.vocab_size:
            raise ValueError(
                f"Tokenizer vocabulary size ({tokenizer.vocab_size}) does not "
                f"match checkpoint model vocabulary size ({model_config.vocab_size})."
            )

        model = TransformerLanguageModel(model_config)
        model.load_state_dict(state_dict)
        return cls(model, tokenizer, resolved_device)

    @staticmethod
    def _resolve_device(requested_device: str) -> torch.device:
        if requested_device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be one of: auto, cpu, cuda.")
        if requested_device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is unavailable. Use device='auto' or 'cpu', "
                "or install a compatible CUDA-enabled PyTorch build and driver."
            )
        return torch.device(requested_device)

    @staticmethod
    def _apply_sampling_filters(
        logits: torch.Tensor,
        config: GenerationConfig,
    ) -> torch.Tensor:
        filtered_logits = logits
        if config.top_k is not None:
            if config.top_k > logits.size(-1):
                raise ValueError(
                    f"top_k ({config.top_k}) exceeds vocabulary size "
                    f"({logits.size(-1)})."
                )
            _, top_indices = torch.topk(
                filtered_logits,
                config.top_k,
                dim=-1,
            )
            keep_top_k = torch.zeros_like(filtered_logits, dtype=torch.bool).scatter(
                -1,
                top_indices,
                True,
            )
            filtered_logits = filtered_logits.masked_fill(
                ~keep_top_k,
                -torch.inf,
            )

        if config.top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(
                filtered_logits,
                descending=True,
                dim=-1,
            )
            sorted_probabilities = F.softmax(sorted_logits, dim=-1)
            cumulative_probabilities = torch.cumsum(sorted_probabilities, dim=-1)
            remove_sorted = (
                cumulative_probabilities - sorted_probabilities
            ) >= config.top_p
            remove_indices = torch.zeros_like(remove_sorted).scatter(
                -1,
                sorted_indices,
                remove_sorted,
            )
            filtered_logits = filtered_logits.masked_fill(
                remove_indices,
                -torch.inf,
            )

        return filtered_logits

    def generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        return self.generate_batch([prompt], config)[0]

    def generate_batch(
        self,
        prompts: list[str],
        config: GenerationConfig | None = None,
    ) -> list[GenerationResult]:
        generation_config = config or GenerationConfig()
        if generation_config.device != "auto" and torch.device(
            generation_config.device
        ) != self.device:
            raise ValueError(
                "GenerationConfig.device does not match the loaded engine device; "
                "select the device when loading the checkpoint."
            )
        if generation_config.top_k is not None and (
            generation_config.top_k > self.model.config.vocab_size
        ):
            raise ValueError(
                f"top_k ({generation_config.top_k}) exceeds vocabulary size "
                f"({self.model.config.vocab_size})."
            )
        if not prompts:
            raise ValueError("At least one prompt is required.")
        if any(not isinstance(prompt, str) or not prompt for prompt in prompts):
            raise ValueError("Every prompt must be a non-empty string.")

        encoded_prompts = [self.tokenizer.encode(prompt) for prompt in prompts]
        prompt_lengths = {len(prompt_ids) for prompt_ids in encoded_prompts}
        if len(prompt_lengths) != 1:
            raise ValueError(
                "Batch inference currently requires prompts with equal token lengths."
            )
        if not encoded_prompts[0]:
            raise ValueError("Prompts cannot be empty.")

        generated = torch.tensor(
            encoded_prompts,
            dtype=torch.long,
            device=self.device,
        )
        completion_ids: list[list[int]] = [[] for _ in prompts]
        finished = [False] * len(prompts)
        stop_reasons = ["max_new_tokens"] * len(prompts)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started_at = time.perf_counter()
        with torch.inference_mode():
            for _ in range(generation_config.max_new_tokens):
                context = generated[:, -self.model.config.block_size :]
                logits, _ = self.model(context)
                next_token_logits = logits[:, -1, :] / generation_config.temperature

                next_token_logits[:, self.tokenizer.pad_token_id] = (
                    -torch.inf
                )
                next_token_logits[:, self.tokenizer.bos_token_id] = (
                    -torch.inf
                )
                next_token_logits = self._apply_sampling_filters(
                    next_token_logits,
                    generation_config,
                )
                probabilities = F.softmax(next_token_logits, dim=-1)
                next_tokens = torch.multinomial(probabilities, num_samples=1)
                for index, next_token in enumerate(next_tokens[:, 0]):
                    next_token_id = int(next_token.item())
                    if finished[index]:
                        next_tokens[index, 0] = self.tokenizer.eos_token_id
                        continue
                    if (
                        generation_config.stop_on_eos
                        and next_token_id == self.tokenizer.eos_token_id
                    ):
                        finished[index] = True
                        stop_reasons[index] = "eos"
                        continue
                    completion_ids[index].append(next_token_id)
                generated = torch.cat((generated, next_tokens), dim=1)
                if generation_config.stop_on_eos and all(finished):
                    break

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_seconds = time.perf_counter() - started_at

        return [
            GenerationResult(
                prompt=prompt,
                text=self.tokenizer.decode((*prompt_ids, *completion)),
                completion=self.tokenizer.decode(completion),
                generated_token_ids=tuple(completion),
                elapsed_seconds=elapsed_seconds,
                stop_reason=stop_reason,
            )
            for prompt, prompt_ids, completion, stop_reason in zip(
                prompts,
                encoded_prompts,
                completion_ids,
                stop_reasons,
                strict=True,
            )
        ]


def load_inference_engine(
    checkpoint_path: Path,
    vocabulary_path: Path,
    device: str = "auto",
) -> InferenceEngine:
    """Convenience factory for callers that prefer a module-level function."""
    return InferenceEngine.from_checkpoint(checkpoint_path, vocabulary_path, device)
