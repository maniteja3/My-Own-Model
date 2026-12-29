"""Compare base and instruction-tuned HELIOS checkpoints on held-out examples."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import TypedDict

import torch

from inference.inference_engine import InferenceEngine
from training.instruction_data import (
    InstructionExample,
    encode_instruction,
    format_instruction_prompt,
    load_instruction_examples,
)


class Prediction(TypedDict):
    instruction: str
    expected: str
    predicted: str
    exact_match: bool
    latency_seconds: float
    generated_tokens: int


def _generate_greedy(
    engine: InferenceEngine,
    prompt: str,
    max_new_tokens: int,
) -> tuple[str, int, float]:
    prompt_ids = engine.tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError("Evaluation prompt cannot be empty.")
    if len(prompt_ids) > engine.model.config.block_size:
        raise ValueError(
            f"Evaluation prompt has {len(prompt_ids)} tokens, exceeding model "
            f"block size {engine.model.config.block_size}."
        )

    generated = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=engine.device,
    )
    completion_ids: list[int] = []
    if engine.device.type == "cuda":
        torch.cuda.synchronize(engine.device)
    started_at = time.perf_counter()
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            context = generated[:, -engine.model.config.block_size :]
            logits, _ = engine.model(context)
            next_token_logits = logits[:, -1, :].clone()
            next_token_logits[:, engine.tokenizer.pad_token_id] = -torch.inf
            next_token_logits[:, engine.tokenizer.bos_token_id] = -torch.inf
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            next_token_id = int(next_token.item())
            if next_token_id == engine.tokenizer.eos_token_id:
                break
            completion_ids.append(next_token_id)
            generated = torch.cat((generated, next_token), dim=1)
    if engine.device.type == "cuda":
        torch.cuda.synchronize(engine.device)
    elapsed = time.perf_counter() - started_at
    return engine.tokenizer.decode(completion_ids), len(completion_ids), elapsed


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_path: Path,
    vocabulary_path: Path,
    examples: list[InstructionExample],
    device: str = "auto",
) -> dict[str, object]:
    if not examples:
        raise ValueError("At least one evaluation example is required.")

    engine = InferenceEngine.from_checkpoint(
        checkpoint_path,
        vocabulary_path,
        device=device,
    )
    tokenizer = engine.tokenizer
    model = engine.model
    response_loss_sum = 0.0
    response_token_count = 0
    prediction_results: list[Prediction] = []

    for example in examples:
        encoded = encode_instruction(
            example,
            tokenizer,
            model.config.block_size,
        )
        inputs = torch.tensor(
            [encoded.input_ids],
            dtype=torch.long,
            device=engine.device,
        )
        targets = torch.tensor(
            [encoded.target_ids],
            dtype=torch.long,
            device=engine.device,
        )
        _, loss = model(inputs, targets)
        if loss is None:
            raise RuntimeError("The model did not return evaluation loss.")
        valid_target_count = int(targets.ne(-100).sum().item())
        response_loss_sum += float(loss.item()) * valid_target_count
        response_token_count += valid_target_count

        max_new_tokens = min(
            max(len(tokenizer.encode(example.response)) + 8, 8),
            model.config.block_size,
        )
        predicted, generated_tokens, latency = _generate_greedy(
            engine,
            format_instruction_prompt(example.instruction),
            max_new_tokens,
        )
        prediction_results.append(
            {
                "instruction": example.instruction,
                "expected": example.response,
                "predicted": predicted,
                "exact_match": predicted.strip().casefold()
                == example.response.strip().casefold(),
                "latency_seconds": latency,
                "generated_tokens": generated_tokens,
            }
        )

    mean_response_loss = response_loss_sum / response_token_count
    exact_matches = sum(item["exact_match"] for item in prediction_results)
    total_latency = sum(item["latency_seconds"] for item in prediction_results)
    total_generated_tokens = sum(
        item["generated_tokens"] for item in prediction_results
    )
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    training_metadata = checkpoint.get("training_metadata", {})
    if not isinstance(training_metadata, dict):
        training_metadata = {}

    return {
        "checkpoint": str(checkpoint_path),
        "examples": len(examples),
        "response_loss": mean_response_loss,
        "response_perplexity": math.exp(min(mean_response_loss, 80.0)),
        "exact_match_accuracy": exact_matches / len(examples),
        "exact_matches": exact_matches,
        "inference_latency_seconds_mean": total_latency / len(examples),
        "generated_tokens": total_generated_tokens,
        "inference_tokens_per_second": (
            total_generated_tokens / total_latency if total_latency > 0 else 0.0
        ),
        "training_seconds": training_metadata.get("training_seconds"),
        "training_metadata": training_metadata,
        "predictions": prediction_results,
    }


def compare_checkpoints(
    base_checkpoint: Path,
    tuned_checkpoint: Path,
    vocabulary_path: Path,
    examples: list[InstructionExample],
    device: str = "auto",
) -> dict[str, object]:
    base = evaluate_checkpoint(
        base_checkpoint,
        vocabulary_path,
        examples,
        device,
    )
    tuned = evaluate_checkpoint(
        tuned_checkpoint,
        vocabulary_path,
        examples,
        device,
    )
    metadata = tuned["training_metadata"]
    train_loss = metadata.get("final_train_loss")
    validation_loss = metadata.get("best_validation_loss")
    overfitting_signal = (
        isinstance(train_loss, (int, float))
        and isinstance(validation_loss, (int, float))
        and train_loss < validation_loss
    )

    return {
        "evaluation": "greedy generation and response-only cross-entropy",
        "dataset_size": len(examples),
        "base_model": base,
        "instruction_tuned_model": tuned,
        "changes": {
            "exact_match_accuracy": (
                tuned["exact_match_accuracy"] - base["exact_match_accuracy"]
            ),
            "response_loss": tuned["response_loss"] - base["response_loss"],
        },
        "overfitting_signal": overfitting_signal,
        "limitations": [
            "The authored test set is tiny and covers only simple, constrained tasks.",
            "Exact match is not a measure of broad instruction-following ability.",
            "This evaluation does not verify factual accuracy or detect hallucinations.",
            "A mismatch on a factual prompt may be unsupported output; review predictions.",
            "The base checkpoint does not record its original training duration.",
        ],
    }


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=project_root / "checkpoints" / "helios_latest.pt",
    )
    parser.add_argument(
        "--tuned-checkpoint",
        type=Path,
        default=project_root / "checkpoints" / "helios_sft_latest.pt",
    )
    parser.add_argument(
        "--vocabulary",
        type=Path,
        default=project_root / "tokenizer" / "vocab.json",
    )
    parser.add_argument(
        "--test-data",
        type=Path,
        default=project_root / "data" / "instructions" / "test.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "evaluation" / "instruction_eval_report.json",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    report = compare_checkpoints(
        args.base_checkpoint,
        args.tuned_checkpoint,
        args.vocabulary,
        load_instruction_examples(args.test_data),
        args.device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Base exact match: "
        f"{report['base_model']['exact_match_accuracy']:.1%}"
    )
    print(
        f"Tuned exact match: "
        f"{report['instruction_tuned_model']['exact_match_accuracy']:.1%}"
    )
    print(
        f"Base response loss: {report['base_model']['response_loss']:.4f}; "
        f"tuned: {report['instruction_tuned_model']['response_loss']:.4f}"
    )
    print(f"Possible overfitting signal: {report['overfitting_signal']}")
    print(f"Saved evaluation report: {args.output.resolve()}")
    print("Review individual predictions and report limitations before drawing conclusions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
