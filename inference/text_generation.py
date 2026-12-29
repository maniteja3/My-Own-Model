"""Command-line interface for generating text from a HELIOS AI checkpoint."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from inference.generation_config import GenerationConfig
from inference.inference_engine import InferenceEngine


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
        "--generation-config",
        type=Path,
        default=project_root / "configs" / "generation_config.json",
    )
    parser.add_argument("--prompt", default="Alice")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument(
        "--top-k",
        type=int,
        help="Keep the top K candidate tokens; use 0 to disable top-k.",
    )
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--no-eos-stop", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()

    generation_config = GenerationConfig.from_json(args.generation_config)
    overrides = {}
    if args.max_new_tokens is not None:
        overrides["max_new_tokens"] = args.max_new_tokens
    if args.temperature is not None:
        overrides["temperature"] = args.temperature
    if args.top_k is not None:
        overrides["top_k"] = None if args.top_k == 0 else args.top_k
    if args.top_p is not None:
        overrides["top_p"] = args.top_p
    if args.no_eos_stop:
        overrides["stop_on_eos"] = False
    if args.device is not None:
        overrides["device"] = args.device
    generation_config = replace(
        generation_config,
        **overrides,
    )
    engine = InferenceEngine.from_checkpoint(
        args.checkpoint,
        args.vocabulary,
        device=generation_config.device,
    )
    result = engine.generate(args.prompt, generation_config)

    print(f"Device: {engine.device}")
    print(f"Generated tokens: {result.generated_tokens}")
    print(f"Stop reason: {result.stop_reason}")
    print(f"Inference latency: {result.elapsed_seconds:.3f} seconds")
    print(f"Generation speed: {result.tokens_per_second:.2f} tokens/second")
    print("Generated text:")
    print(result.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
