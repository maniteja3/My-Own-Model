"""Supervised fine-tuning of HELIOS AI on small instruction/response data."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TypedDict

import torch
from torch.nn.utils import clip_grad_norm_

from inference.inference_engine import InferenceEngine
from model.transformer import TransformerLanguageModel
from training.instruction_data import (
    EncodedInstruction,
    InstructionExample,
    collate_instructions,
    encode_instruction,
    load_instruction_examples,
)


@dataclass(frozen=True)
class SFTConfig:
    batch_size: int = 4
    max_steps: int = 50
    learning_rate: float = 0.0003
    weight_decay: float = 0.01
    eval_interval: int = 10
    gradient_clip: float = 1.0
    seed: int = 1337
    device: str = "auto"

    def __post_init__(self) -> None:
        for name in ("batch_size", "max_steps", "eval_interval"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be a finite positive number.")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be a finite non-negative number.")
        if not math.isfinite(self.gradient_clip) or self.gradient_clip <= 0:
            raise ValueError("gradient_clip must be a finite positive number.")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be one of: auto, cpu, cuda.")

    @classmethod
    def from_json(cls, path: Path) -> SFTConfig:
        config_data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(config_data, dict):
            raise ValueError("SFT configuration must be a JSON object.")
        return cls(**config_data)


class LossSummary(TypedDict):
    loss: float
    response_tokens: int


@dataclass(frozen=True)
class SFTResult:
    model: TransformerLanguageModel
    device: torch.device
    training_seconds: float
    final_train_loss: float
    best_validation_loss: float


@torch.no_grad()
def evaluate_response_loss(
    model: TransformerLanguageModel,
    examples: list[EncodedInstruction],
    pad_token_id: int,
    device: torch.device,
) -> LossSummary:
    if not examples:
        raise ValueError("At least one instruction example is required for evaluation.")

    input_ids, target_ids = collate_instructions(examples, pad_token_id)
    input_ids = input_ids.to(device)
    target_ids = target_ids.to(device)
    was_training = model.training
    model.eval()
    try:
        _, loss = model(input_ids, target_ids)
        if loss is None:
            raise RuntimeError("The model did not return loss for instruction targets.")
        response_tokens = int(target_ids.ne(-100).sum().item())
        return {"loss": float(loss.item()), "response_tokens": response_tokens}
    finally:
        model.train(was_training)


def _save_sft_checkpoint(
    path: Path,
    model: TransformerLanguageModel,
    training_config: SFTConfig,
    step: int,
    training_seconds: float,
    final_train_loss: float,
    best_validation_loss: float,
    optimizer: torch.optim.Optimizer,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    checkpoint = {
        "format_version": 1,
        "step": step,
        "model_config": asdict(model.config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "training_metadata": {
            "kind": "supervised_instruction_finetune",
            "training_config": asdict(training_config),
            "training_seconds": training_seconds,
            "final_train_loss": final_train_loss,
            "best_validation_loss": best_validation_loss,
        },
    }
    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _append_metrics(path: Path, record: dict[str, float | int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as metrics_file:
        metrics_file.write(json.dumps(record) + "\n")
    print(
        f"step {record['step']}: "
        f"train_response_loss={record['train_response_loss']:.4f}, "
        f"validation_response_loss={record['validation_response_loss']:.4f}, "
        f"elapsed={record['elapsed_seconds']:.1f}s"
    )


def run_sft(
    base_checkpoint: Path,
    vocabulary_path: Path,
    train_examples: list[InstructionExample],
    validation_examples: list[InstructionExample],
    config: SFTConfig,
    checkpoint_path: Path,
    metrics_path: Path,
) -> SFTResult:
    if not train_examples:
        raise ValueError("Training examples cannot be empty.")
    if not validation_examples:
        raise ValueError("Validation examples cannot be empty.")

    engine = InferenceEngine.from_checkpoint(
        base_checkpoint,
        vocabulary_path,
        device=config.device,
    )
    model = engine.model
    tokenizer = engine.tokenizer
    device = engine.device

    encoded_train = [
        encode_instruction(example, tokenizer, model.config.block_size)
        for example in train_examples
    ]
    encoded_validation = [
        encode_instruction(example, tokenizer, model.config.block_size)
        for example in validation_examples
    ]

    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    sample_generator = random.Random(config.seed)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    best_validation_loss = math.inf
    final_train_loss = math.inf
    elapsed_seconds = 0.0
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text("", encoding="utf-8")
    best_checkpoint_path = checkpoint_path.with_name(
        f"{checkpoint_path.stem}_best{checkpoint_path.suffix}"
    )
    started_at = time.perf_counter()

    def evaluate(step: int) -> None:
        nonlocal best_validation_loss, final_train_loss, elapsed_seconds
        sampled_train = sample_generator.choices(
            encoded_train,
            k=min(len(encoded_train), max(config.batch_size, 8)),
        )
        train_summary = evaluate_response_loss(
            model,
            sampled_train,
            tokenizer.pad_token_id,
            device,
        )
        validation_summary = evaluate_response_loss(
            model,
            encoded_validation,
            tokenizer.pad_token_id,
            device,
        )
        elapsed_seconds = time.perf_counter() - started_at
        final_train_loss = train_summary["loss"]
        record: dict[str, float | int] = {
            "step": step,
            "train_response_loss": train_summary["loss"],
            "validation_response_loss": validation_summary["loss"],
            "train_response_tokens": train_summary["response_tokens"],
            "validation_response_tokens": validation_summary["response_tokens"],
            "elapsed_seconds": round(elapsed_seconds, 3),
        }
        _append_metrics(metrics_path, record)
        if validation_summary["loss"] < best_validation_loss:
            best_validation_loss = validation_summary["loss"]
            _save_sft_checkpoint(
                best_checkpoint_path,
                model,
                config,
                step,
                elapsed_seconds,
                final_train_loss,
                best_validation_loss,
                optimizer,
            )

    evaluate(step=0)
    for step in range(1, config.max_steps + 1):
        model.train()
        batch_examples = sample_generator.choices(
            encoded_train,
            k=config.batch_size,
        )
        input_ids, target_ids = collate_instructions(
            batch_examples,
            tokenizer.pad_token_id,
        )
        input_ids = input_ids.to(device)
        target_ids = target_ids.to(device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(input_ids, target_ids)
        if loss is None:
            raise RuntimeError("The model did not return loss for SFT targets.")
        loss.backward()
        clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()

        if step % config.eval_interval == 0 or step == config.max_steps:
            evaluate(step)

    elapsed_seconds = time.perf_counter() - started_at
    _save_sft_checkpoint(
        checkpoint_path,
        model,
        config,
        config.max_steps,
        elapsed_seconds,
        final_train_loss,
        best_validation_loss,
        optimizer,
    )
    return SFTResult(
        model=model,
        device=device,
        training_seconds=elapsed_seconds,
        final_train_loss=final_train_loss,
        best_validation_loss=best_validation_loss,
    )


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=project_root / "checkpoints" / "helios_latest.pt",
    )
    parser.add_argument(
        "--vocabulary",
        type=Path,
        default=project_root / "tokenizer" / "vocab.json",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project_root / "data" / "instructions",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=project_root / "configs" / "sft_config.json",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=project_root / "checkpoints" / "helios_sft_latest.pt",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=project_root / "logs" / "sft_metrics.jsonl",
    )
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()

    config = SFTConfig.from_json(args.config)
    if args.max_steps is not None:
        config = replace(config, max_steps=args.max_steps)
    result = run_sft(
        args.base_checkpoint,
        args.vocabulary,
        load_instruction_examples(args.data_dir / "train.jsonl"),
        load_instruction_examples(args.data_dir / "validation.jsonl"),
        config,
        args.checkpoint,
        args.metrics,
    )
    print(f"Device: {result.device}")
    print(f"Training time: {result.training_seconds:.2f} seconds")
    print(f"Final train response loss: {result.final_train_loss:.4f}")
    print(f"Best validation response loss: {result.best_validation_loss:.4f}")
    print(f"Saved checkpoint: {args.checkpoint.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
