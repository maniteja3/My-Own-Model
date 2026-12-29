from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from inference.generation_config import GenerationConfig
from inference.inference_engine import InferenceEngine
from model.transformer import TransformerConfig
from tokenizer.char_tokenizer import CharTokenizer
from training.train import TrainingConfig, run_training


def _write_test_engine_files(tmp_path: Path) -> tuple[Path, Path, CharTokenizer]:
    tokenizer = CharTokenizer.from_text("abc")
    vocabulary = tmp_path / "vocab.json"
    tokenizer.save(vocabulary)
    model_config = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=4,
        n_embd=8,
        n_head=2,
        n_layer=1,
        dropout=0,
    )
    training_config = TrainingConfig(
        batch_size=2,
        max_steps=1,
        eval_batches=1,
        eval_interval=1,
        checkpoint_interval=1,
        device="cpu",
    )
    data = torch.arange(48, dtype=torch.long) % model_config.vocab_size
    checkpoint = tmp_path / "checkpoint.pt"
    run_training(
        data,
        data,
        model_config,
        training_config,
        checkpoint,
        tmp_path / "metrics.jsonl",
    )
    return checkpoint, vocabulary, tokenizer


def test_generation_config_rejects_invalid_sampling_values() -> None:
    with pytest.raises(ValueError, match="temperature"):
        GenerationConfig(temperature=0)
    with pytest.raises(ValueError, match="top_p"):
        GenerationConfig(top_p=0)
    with pytest.raises(ValueError, match="max_new_tokens"):
        GenerationConfig(max_new_tokens=-1)


def test_generation_config_loads_from_json(tmp_path: Path) -> None:
    config_path = tmp_path / "generation.json"
    config_path.write_text(
        json.dumps(
            {
                "max_new_tokens": 7,
                "temperature": 0.7,
                "top_k": 3,
                "top_p": 0.9,
                "stop_on_eos": True,
                "device": "cpu",
            }
        ),
        encoding="utf-8",
    )

    config = GenerationConfig.from_json(config_path)

    assert config.max_new_tokens == 7
    assert config.top_p == 0.9
    assert config.device == "cpu"


def test_nucleus_filter_keeps_minimum_probability_prefix() -> None:
    logits = torch.tensor([[4.0, 2.0, 0.0]])
    config = GenerationConfig(top_k=None, top_p=0.8)

    filtered = InferenceEngine._apply_sampling_filters(logits, config)

    assert torch.isfinite(filtered[0, 0])
    assert torch.isneginf(filtered[0, 1])
    assert torch.isneginf(filtered[0, 2])


def test_top_k_filter_keeps_exactly_k_candidates() -> None:
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
    config = GenerationConfig(top_k=2)

    filtered = InferenceEngine._apply_sampling_filters(logits, config)

    assert torch.isfinite(filtered[0, :2]).all()
    assert torch.isneginf(filtered[0, 2:]).all()


def test_engine_loads_checkpoint_and_generates_with_latency(tmp_path: Path) -> None:
    checkpoint, vocabulary, tokenizer = _write_test_engine_files(tmp_path)
    engine = InferenceEngine.from_checkpoint(checkpoint, vocabulary, device="cpu")

    result = engine.generate(
        "a",
        GenerationConfig(
            max_new_tokens=4,
            temperature=0.8,
            top_k=3,
            top_p=0.9,
            device="cpu",
        ),
    )

    assert result.text.startswith("a")
    assert result.generated_tokens <= 4
    assert result.elapsed_seconds >= 0
    assert result.tokens_per_second >= 0
    assert result.stop_reason in {"eos", "max_new_tokens"}
    assert engine.tokenizer.vocab_size == tokenizer.vocab_size
    assert not engine.model.training


def test_engine_stops_before_appending_eos(tmp_path: Path, monkeypatch) -> None:
    checkpoint, vocabulary, tokenizer = _write_test_engine_files(tmp_path)
    engine = InferenceEngine.from_checkpoint(checkpoint, vocabulary, device="cpu")
    eos_logits = torch.full(
        (1, 1, tokenizer.vocab_size),
        -100.0,
    )
    eos_logits[0, 0, tokenizer.eos_token_id] = 100.0

    def return_eos_logits(input_ids: torch.Tensor) -> tuple[torch.Tensor, None]:
        return (
            eos_logits.expand(input_ids.size(0), input_ids.size(1), -1),
            None,
        )

    monkeypatch.setattr(
        engine.model,
        "forward",
        return_eos_logits,
    )

    result = engine.generate("a", GenerationConfig(max_new_tokens=5, top_k=1))

    assert result.stop_reason == "eos"
    assert result.generated_tokens == 0
    assert result.text == "a"


def test_engine_rejects_mismatched_vocabulary(tmp_path: Path) -> None:
    checkpoint, _, _ = _write_test_engine_files(tmp_path)
    wrong_tokenizer = CharTokenizer.from_text("different vocabulary")
    vocabulary = tmp_path / "wrong_vocab.json"
    wrong_tokenizer.save(vocabulary)

    with pytest.raises(ValueError, match="does not match checkpoint"):
        InferenceEngine.from_checkpoint(checkpoint, vocabulary, device="cpu")


def test_batch_generation_accepts_equal_length_prompts(tmp_path: Path) -> None:
    checkpoint, vocabulary, _ = _write_test_engine_files(tmp_path)
    engine = InferenceEngine.from_checkpoint(checkpoint, vocabulary, device="cpu")

    results = engine.generate_batch(
        ["a", "b"],
        GenerationConfig(max_new_tokens=2, top_k=1, device="cpu"),
    )

    assert len(results) == 2
    assert results[0].text.startswith("a")
    assert results[1].text.startswith("b")
    assert all(result.generated_tokens <= 2 for result in results)


def test_batch_generation_rejects_different_prompt_lengths(tmp_path: Path) -> None:
    checkpoint, vocabulary, _ = _write_test_engine_files(tmp_path)
    engine = InferenceEngine.from_checkpoint(checkpoint, vocabulary, device="cpu")

    with pytest.raises(ValueError, match="equal token lengths"):
        engine.generate_batch(["a", "ab"], GenerationConfig(top_k=None))
