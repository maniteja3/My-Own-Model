"""Benchmark attention and CPU int8 variants against one checkpoint."""

from __future__ import annotations

import argparse
import io
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import torch

from inference.generation_config import GenerationConfig
from inference.inference_engine import InferenceEngine
from model.optimization import (
    parameter_memory_bytes,
    quantize_dynamic_int8,
    save_inference_checkpoint,
    tensor_storage_bytes,
)
from model.transformer import TransformerConfig, TransformerLanguageModel
from tokenizer.char_tokenizer import CharTokenizer
from training.instruction_data import (
    InstructionExample,
    encode_instruction,
    format_instruction_prompt,
    load_instruction_examples,
)


def _serialized_state_bytes(model: torch.nn.Module) -> int:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.tell()


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _quality_metrics(
    engine: InferenceEngine,
    examples: list[InstructionExample],
    reference_model: TransformerLanguageModel,
) -> dict[str, float | int]:
    model = engine.model
    tokenizer = engine.tokenizer
    response_loss_sum = 0.0
    response_token_count = 0
    exact_matches = 0
    max_logit_difference = 0.0

    for example in examples:
        encoded = encode_instruction(example, tokenizer, model.config.block_size)
        inputs = torch.tensor([encoded.input_ids], dtype=torch.long)
        targets = torch.tensor([encoded.target_ids], dtype=torch.long)
        device_inputs = inputs.to(engine.device)
        device_targets = targets.to(engine.device)
        with torch.inference_mode():
            logits, loss = model(device_inputs, device_targets)
            reference_logits, _ = reference_model(
                inputs.to(next(reference_model.parameters()).device)
            )
        if loss is None:
            raise RuntimeError("The model did not return response evaluation loss.")
        target_count = int(device_targets.ne(-100).sum().item())
        response_loss_sum += float(loss.item()) * target_count
        response_token_count += target_count
        max_logit_difference = max(
            max_logit_difference,
            float(
                (
                    logits.float().cpu()
                    - reference_logits.float().cpu()
                ).abs().max().item()
            ),
        )

        prompt = format_instruction_prompt(example.instruction)
        prompt_ids = tokenizer.encode(prompt)
        generated = torch.tensor([prompt_ids], dtype=torch.long, device=engine.device)
        completion_ids: list[int] = []
        max_new_tokens = min(
            len(tokenizer.encode(example.response)) + 8,
            model.config.block_size,
        )
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                context = generated[:, -model.config.block_size :]
                next_logits, _ = model(context)
                next_logits = next_logits[:, -1, :].clone()
                next_logits[:, tokenizer.pad_token_id] = -torch.inf
                next_logits[:, tokenizer.bos_token_id] = -torch.inf
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                token_id = int(next_token.item())
                if token_id == tokenizer.eos_token_id:
                    break
                completion_ids.append(token_id)
                generated = torch.cat((generated, next_token), dim=1)
        prediction = tokenizer.decode(completion_ids).strip().casefold()
        exact_matches += prediction == example.response.strip().casefold()

    mean_loss = response_loss_sum / response_token_count
    return {
        "response_loss": mean_loss,
        "response_perplexity": math.exp(min(mean_loss, 80.0)),
        "exact_match_accuracy": exact_matches / len(examples),
        "exact_matches": exact_matches,
        "examples": len(examples),
        "max_logit_difference_vs_manual": max_logit_difference,
    }


def _benchmark_batch(
    engine: InferenceEngine,
    prompts: list[str],
    generation_config: GenerationConfig,
    repeats: int,
) -> dict[str, float | int]:
    warmup_config = replace(generation_config, max_new_tokens=2)
    engine.generate_batch(prompts, warmup_config)
    total_seconds = 0.0
    total_tokens = 0
    for _ in range(repeats):
        results = engine.generate_batch(prompts, generation_config)
        total_seconds += results[0].elapsed_seconds
        total_tokens += sum(result.generated_tokens for result in results)
    return {
        "batch_size": len(prompts),
        "repeats": repeats,
        "mean_batch_latency_seconds": total_seconds / repeats,
        "total_generated_tokens": total_tokens,
        "aggregate_tokens_per_second": (
            total_tokens / total_seconds if total_seconds > 0 else 0.0
        ),
    }


def benchmark_checkpoint(
    checkpoint_path: Path,
    vocabulary_path: Path,
    test_examples: list[InstructionExample],
    prompts: list[str],
    device_name: str,
    max_new_tokens: int,
    repeats: int,
    inference_checkpoint_path: Path,
) -> dict[str, object]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not test_examples:
        raise ValueError("At least one held-out test example is required.")
    if not prompts or len({len(prompt) for prompt in prompts}) != 1:
        raise ValueError("Benchmark prompts must be non-empty and equal in length.")
    if max_new_tokens < 1 or repeats < 1:
        raise ValueError("max_new_tokens and repeats must be positive.")

    device = InferenceEngine._resolve_device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported or invalid checkpoint format.")
    model_config_data = checkpoint.get("model_config")
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(model_config_data, dict) or not isinstance(state_dict, dict):
        raise ValueError("Checkpoint is missing model configuration or weights.")

    tokenizer = CharTokenizer.load(vocabulary_path)
    if tokenizer.vocab_size != model_config_data.get("vocab_size"):
        raise ValueError("Tokenizer vocabulary and model checkpoint sizes do not match.")
    baseline_config = TransformerConfig(
        **{
            **model_config_data,
            "efficient_attention": False,
        }
    )
    optimized_config = replace(baseline_config, efficient_attention=True)
    baseline_model = TransformerLanguageModel(baseline_config)
    baseline_model.load_state_dict(state_dict)
    optimized_model = TransformerLanguageModel(optimized_config)
    optimized_model.load_state_dict(state_dict)
    baseline_engine = InferenceEngine(baseline_model, tokenizer, device)
    optimized_engine = InferenceEngine(optimized_model, tokenizer, device)

    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
        device=device_name,
    )
    _synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    source_file_bytes = checkpoint_path.stat().st_size
    save_inference_checkpoint(optimized_model, inference_checkpoint_path)
    inference_file_bytes = inference_checkpoint_path.stat().st_size
    export_seconds = time.perf_counter() - start

    variants: dict[str, dict[str, object]] = {}
    for variant_name, engine in (
        ("manual_attention_fp32", baseline_engine),
        ("sdpa_attention_fp32", optimized_engine),
    ):
        _synchronize(device)
        variant_started = time.perf_counter()
        quality = _quality_metrics(engine, test_examples, baseline_model)
        batch = _benchmark_batch(
            engine,
            prompts,
            generation_config,
            repeats,
        )
        _synchronize(device)
        variants[variant_name] = {
            "device": str(engine.device),
            "elapsed_seconds": time.perf_counter() - variant_started,
            "quality": quality,
            "batch_inference": batch,
            "parameter_memory_bytes": parameter_memory_bytes(engine.model),
            "tensor_storage_bytes": tensor_storage_bytes(engine.model),
            "serialized_state_dict_bytes": _serialized_state_bytes(engine.model),
        }

    quantized_result: dict[str, object]
    if device.type == "cpu":
        quantized_model = quantize_dynamic_int8(optimized_model)
        quantized_engine = InferenceEngine(
            quantized_model,
            tokenizer,
            torch.device("cpu"),
        )
        quantized_quality = _quality_metrics(
            quantized_engine,
            test_examples,
            baseline_model,
        )
        quantized_batch = _benchmark_batch(
            quantized_engine,
            prompts,
            replace(generation_config, device="cpu"),
            repeats,
        )
        quantized_result = {
            "status": "measured",
            "device": "cpu",
            "quality": quantized_quality,
            "batch_inference": quantized_batch,
            "parameter_memory_bytes": None,
            "tensor_storage_bytes": tensor_storage_bytes(quantized_model),
            "serialized_state_dict_bytes": _serialized_state_bytes(quantized_model),
        }
    else:
        quantized_result = {
            "status": "skipped; dynamic int8 is CPU-only",
            "device": "cpu",
        }

    return {
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_bytes": source_file_bytes,
        "inference_checkpoint": str(inference_checkpoint_path),
        "inference_checkpoint_bytes": inference_file_bytes,
        "inference_checkpoint_size_reduction": (
            1 - inference_file_bytes / source_file_bytes
            if source_file_bytes
            else 0.0
        ),
        "inference_checkpoint_export_seconds": export_seconds,
        "device": str(device),
        "precision": "fp32",
        "comparison_process_peak_cuda_memory_bytes": (
            torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None
        ),
        "timing_note": (
            "Warmup is performed before batch timing. CUDA peak memory is for "
            "the comparison process with both FP32 models resident. Values are "
            "local microbenchmarks and depend on hardware and prompt length."
        ),
        "variants": variants,
        "dynamic_int8_cpu": quantized_result,
        "weight_tying_note": (
            "Weight tying is an optional model-config setting. Existing untied "
            "checkpoints cannot be safely tied without changing learned weights; "
            "train a new model with tie_embeddings=true to evaluate that tradeoff."
        ),
    }


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=project_root / "checkpoints" / "helios_latest.pt",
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
        default=project_root / "evaluation" / "optimization_benchmark.json",
    )
    parser.add_argument(
        "--inference-checkpoint",
        type=Path,
        default=project_root / "checkpoints" / "helios_inference.pt",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=["Alice", "Hello"],
        help="Equal-character-length prompts used to time batch inference.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    report = benchmark_checkpoint(
        args.checkpoint,
        args.vocabulary,
        load_instruction_examples(args.test_data),
        args.prompts,
        args.device,
        args.max_new_tokens,
        args.repeats,
        args.inference_checkpoint,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for name, result in report["variants"].items():
        print(
            f"{name}: "
            f"{result['batch_inference']['aggregate_tokens_per_second']:.2f} "
            f"tokens/s, response loss={result['quality']['response_loss']:.4f}, "
            f"exact match={result['quality']['exact_matches']}/"
            f"{result['quality']['examples']}"
        )
    int8_result = report["dynamic_int8_cpu"]
    if int8_result["status"] == "measured":
        print(
            f"dynamic_int8_cpu: "
            f"{int8_result['batch_inference']['aggregate_tokens_per_second']:.2f} "
            f"tokens/s, response loss={int8_result['quality']['response_loss']:.4f}, "
            f"exact match={int8_result['quality']['exact_matches']}/"
            f"{int8_result['quality']['examples']}"
        )
    print(
        "Inference-only checkpoint size reduction: "
        f"{report['inference_checkpoint_size_reduction']:.1%}"
    )
    print(f"Saved benchmark: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
