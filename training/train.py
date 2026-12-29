"""Train HELIOS AI with character-level next-token prediction."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TypedDict

import torch
from torch.nn.utils import clip_grad_norm_

from model.transformer import TransformerConfig, TransformerLanguageModel
from tokenizer.char_tokenizer import CharTokenizer


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 16
    max_steps: int = 200
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    eval_interval: int = 50
    eval_batches: int = 5
    checkpoint_interval: int = 100
    gradient_clip: float = 1.0
    seed: int = 1337
    device: str = "auto"
    gradient_accumulation_steps: int = 1
    precision: str = "auto"

    def __post_init__(self) -> None:
        for name in (
            "batch_size",
            "max_steps",
            "eval_interval",
            "eval_batches",
            "checkpoint_interval",
            "gradient_accumulation_steps",
        ):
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
        if self.precision not in {"auto", "fp32", "fp16", "bf16"}:
            raise ValueError("precision must be one of: auto, fp32, fp16, bf16.")

    @classmethod
    def from_json(cls, path: Path) -> TrainingConfig:
        config_data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(config_data, dict):
            raise ValueError("Training configuration must be a JSON object.")
        return cls(**config_data)


class LossMetrics(TypedDict):
    train: float
    validation: float


@dataclass(frozen=True)
class TrainingResult:
    model: TransformerLanguageModel
    step: int
    best_validation_loss: float
    device: torch.device


def _configure_console_output() -> None:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="backslashreplace")


def resolve_device(requested_device: str) -> torch.device:
    if requested_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable. Use device='auto' or 'cpu', "
            "or install a compatible CUDA-enabled PyTorch build and driver."
        )
    return torch.device(requested_device)


def resolve_precision(precision: str, device: torch.device) -> torch.dtype | None:
    if precision not in {"auto", "fp32", "fp16", "bf16"}:
        raise ValueError("precision must be one of: auto, fp32, fp16, bf16.")
    if precision == "fp32":
        return None
    if precision == "auto":
        if device.type != "cuda":
            return None
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type != "cuda":
        raise RuntimeError(
            f"{precision} mixed precision is currently supported only on CUDA. "
            "Use precision='auto' or 'fp32' on CPU."
        )
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "BF16 was requested but the current CUDA device does not report "
            "BF16 support. Use precision='auto' or 'fp16'."
        )
    return torch.float16 if precision == "fp16" else torch.bfloat16


def _autocast_context(
    device: torch.device,
    dtype: torch.dtype | None,
):
    if device.type == "cuda" and dtype is not None:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def get_batch(
    token_ids: torch.Tensor,
    batch_size: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample input/target windows; each target is the next character."""
    if token_ids.ndim != 1 or token_ids.dtype != torch.long:
        raise ValueError("token_ids must be a one-dimensional torch.long tensor.")
    if batch_size < 1 or block_size < 1:
        raise ValueError("batch_size and block_size must be at least 1.")
    if token_ids.numel() <= block_size:
        raise ValueError(
            f"Need more than {block_size} tokens to create next-token batches; "
            f"received {token_ids.numel()}."
        )

    starts = torch.randint(
        token_ids.numel() - block_size,
        (batch_size,),
        device=token_ids.device,
    )
    offsets = torch.arange(block_size, device=token_ids.device)
    input_positions = starts[:, None] + offsets[None, :]
    inputs = token_ids[input_positions]
    targets = token_ids[input_positions + 1]
    return inputs, targets


@torch.no_grad()
def estimate_loss(
    model: TransformerLanguageModel,
    train_data: torch.Tensor,
    validation_data: torch.Tensor,
    config: TrainingConfig,
    precision_dtype: torch.dtype | None = None,
) -> LossMetrics:
    was_training = model.training
    model.eval()
    try:
        losses: dict[str, list[torch.Tensor]] = {"train": [], "validation": []}
        for split_name, split_data in (
            ("train", train_data),
            ("validation", validation_data),
        ):
            for _ in range(config.eval_batches):
                inputs, targets = get_batch(
                    split_data,
                    config.batch_size,
                    model.config.block_size,
                )
                with _autocast_context(inputs.device, precision_dtype):
                    _, loss = model(inputs, targets)
                if loss is None:
                    raise RuntimeError("The model did not return loss for targets.")
                losses[split_name].append(loss)

        return {
            split_name: float(torch.stack(split_losses).mean().item())
            for split_name, split_losses in losses.items()
        }
    finally:
        model.train(was_training)


def save_checkpoint(
    path: Path,
    model: TransformerLanguageModel,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_validation_loss: float,
    model_config: TransformerConfig,
    training_config: TrainingConfig,
    scaler: torch.amp.GradScaler | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    checkpoint = {
        "format_version": 1,
        "step": step,
        "best_validation_loss": best_validation_loss,
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "grad_scaler_state_dict": scaler.state_dict() if scaler is not None else {},
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
    }
    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_checkpoint(
    path: Path,
    model: TransformerLanguageModel,
    optimizer: torch.optim.Optimizer,
    model_config: TransformerConfig,
    training_config: TrainingConfig,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[int, float]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported or invalid checkpoint format.")
    saved_model_config = checkpoint.get("model_config")
    if not isinstance(saved_model_config, dict):
        raise ValueError("Checkpoint does not contain a model configuration.")
    saved_model_config = dict(saved_model_config)
    saved_model_config.setdefault("efficient_attention", True)
    saved_model_config.setdefault("tie_embeddings", False)
    if saved_model_config != asdict(model_config):
        raise ValueError("Checkpoint model configuration does not match the current model.")

    saved_training_config = checkpoint.get("training_config")
    current_training_config = asdict(training_config)
    if not isinstance(saved_training_config, dict):
        raise ValueError("Checkpoint does not contain training configuration.")
    saved_training_config = dict(saved_training_config)
    saved_training_config.setdefault("gradient_accumulation_steps", 1)
    saved_training_config.setdefault("precision", "auto")
    saved_training_config.pop("max_steps", None)
    current_training_config.pop("max_steps", None)
    if saved_training_config != current_training_config:
        raise ValueError(
            "Resume requires the same training settings; only max_steps may change."
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scaler_state = checkpoint.get("grad_scaler_state_dict")
    if scaler is not None and isinstance(scaler_state, dict) and scaler_state:
        scaler.load_state_dict(scaler_state)
    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    cuda_rng_state = checkpoint.get("cuda_rng_state")
    if device.type == "cuda" and cuda_rng_state is not None:
        if len(cuda_rng_state) != torch.cuda.device_count():
            raise ValueError(
                "Checkpoint CUDA RNG state does not match the available GPU count."
            )
        torch.cuda.set_rng_state_all(cuda_rng_state)

    return int(checkpoint["step"]), float(checkpoint["best_validation_loss"])


def _write_metrics(path: Path, step: int, losses: LossMetrics, elapsed: float) -> None:
    record = {
        "step": step,
        "train_loss": losses["train"],
        "validation_loss": losses["validation"],
        "elapsed_seconds": round(elapsed, 3),
    }
    with path.open("a", encoding="utf-8") as metrics_file:
        metrics_file.write(json.dumps(record) + "\n")
    print(
        f"step {step}: train_loss={losses['train']:.4f}, "
        f"validation_loss={losses['validation']:.4f}, "
        f"elapsed={elapsed:.1f}s"
    )


def run_training(
    train_data: torch.Tensor,
    validation_data: torch.Tensor,
    model_config: TransformerConfig,
    training_config: TrainingConfig,
    checkpoint_path: Path,
    metrics_path: Path,
    resume: bool = False,
) -> TrainingResult:
    device = resolve_device(training_config.device)
    precision_dtype = resolve_precision(training_config.precision, device)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda" and precision_dtype == torch.float16,
    )
    torch.manual_seed(training_config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(training_config.seed)

    model = TransformerLanguageModel(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    train_data = train_data.to(device)
    validation_data = validation_data.to(device)

    start_step = 0
    best_validation_loss = math.inf
    if resume:
        start_step, best_validation_loss = load_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            model_config,
            training_config,
            device,
            scaler,
        )
        if training_config.max_steps <= start_step:
            raise ValueError(
                f"max_steps ({training_config.max_steps}) must exceed the "
                f"checkpoint step ({start_step})."
            )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if not resume:
        metrics_path.write_text("", encoding="utf-8")

    best_checkpoint_path = checkpoint_path.with_name(
        f"{checkpoint_path.stem}_best{checkpoint_path.suffix}"
    )
    started_at = time.perf_counter()

    def evaluate_and_record(step: int) -> LossMetrics:
        nonlocal best_validation_loss
        losses = estimate_loss(
            model,
            train_data,
            validation_data,
            training_config,
            precision_dtype,
        )
        elapsed = time.perf_counter() - started_at
        _write_metrics(metrics_path, step, losses, elapsed)
        if losses["validation"] < best_validation_loss:
            best_validation_loss = losses["validation"]
            save_checkpoint(
                best_checkpoint_path,
                model,
                optimizer,
                step,
                best_validation_loss,
                model_config,
                training_config,
                scaler,
            )
        return losses

    if resume:
        print(
            f"Resuming from step {start_step}; "
            f"best validation loss={best_validation_loss:.4f}"
        )
    else:
        evaluate_and_record(start_step)

    for step in range(start_step + 1, training_config.max_steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(training_config.gradient_accumulation_steps):
            inputs, targets = get_batch(
                train_data,
                training_config.batch_size,
                model_config.block_size,
            )
            with _autocast_context(device, precision_dtype):
                _, loss = model(inputs, targets)
                if loss is None:
                    raise RuntimeError(
                        "The model did not return loss for training targets."
                    )
                accumulated_loss = (
                    loss / training_config.gradient_accumulation_steps
                )
            scaler.scale(accumulated_loss).backward()
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), training_config.gradient_clip)
        scaler.step(optimizer)
        scaler.update()

        should_evaluate = (
            step % training_config.eval_interval == 0
            or step == training_config.max_steps
        )
        if should_evaluate:
            evaluate_and_record(step)

        if (
            step % training_config.checkpoint_interval == 0
            or step == training_config.max_steps
        ):
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                step,
                best_validation_loss,
                model_config,
                training_config,
                scaler,
            )

    return TrainingResult(
        model=model,
        step=training_config.max_steps,
        best_validation_loss=best_validation_loss,
        device=device,
    )


def main() -> int:
    _configure_console_output()
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-config",
        type=Path,
        default=project_root / "configs" / "training_config.json",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=project_root / "configs" / "model_config.json",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project_root / "data" / "processed",
    )
    parser.add_argument(
        "--vocabulary",
        type=Path,
        default=project_root / "tokenizer" / "vocab.json",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=project_root / "checkpoints" / "helios_latest.pt",
    )
    parser.add_argument(
        "--metrics-log",
        type=Path,
        default=project_root / "logs" / "training_metrics.jsonl",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--sample-prompt", default="Alice")
    parser.add_argument("--sample-max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    training_config = TrainingConfig.from_json(args.training_config)
    if args.max_steps is not None:
        training_config = replace(training_config, max_steps=args.max_steps)
    model_config = TransformerConfig.from_json(args.model_config)
    tokenizer = CharTokenizer.load(args.vocabulary)
    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary size ({tokenizer.vocab_size}) does not match "
            f"model config ({model_config.vocab_size})."
        )
    if args.sample_max_new_tokens < 0:
        raise ValueError("sample-max-new-tokens cannot be negative.")
    if args.temperature <= 0:
        raise ValueError("temperature must be greater than 0.")
    if args.top_k < 0 or args.top_k > model_config.vocab_size:
        raise ValueError("top-k must be 0 or between 1 and vocab_size.")
    prompt_ids = tokenizer.encode(args.sample_prompt)
    if not prompt_ids:
        raise ValueError("Sample prompt cannot be empty.")

    train_text = (args.data_dir / "train.txt").read_text(encoding="utf-8")
    validation_text = (args.data_dir / "validation.txt").read_text(encoding="utf-8")
    train_data = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    validation_data = torch.tensor(tokenizer.encode(validation_text), dtype=torch.long)
    if train_data.numel() <= model_config.block_size:
        raise ValueError("Training split is too short for the configured context.")
    if validation_data.numel() <= model_config.block_size:
        raise ValueError("Validation split is too short for the configured context.")

    result = run_training(
        train_data,
        validation_data,
        model_config,
        training_config,
        args.checkpoint,
        args.metrics_log,
        resume=args.resume,
    )
    prompt = torch.tensor([prompt_ids], dtype=torch.long, device=result.device)
    generated = result.model.generate(
        prompt,
        max_new_tokens=args.sample_max_new_tokens,
        temperature=args.temperature,
        top_k=None if args.top_k == 0 else args.top_k,
    )
    print(f"Device: {result.device}; parameters: {result.model.parameter_count()}")
    print(f"Best validation loss: {result.best_validation_loss:.4f}")
    print("Sample generation:")
    print(tokenizer.decode(generated[0].tolist()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
