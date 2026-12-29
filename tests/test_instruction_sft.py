from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from evaluation.instruction_evaluation import compare_checkpoints
from model.transformer import TransformerConfig
from tokenizer.char_tokenizer import CharTokenizer
from training.instruction_data import (
    IGNORE_INDEX,
    InstructionExample,
    encode_instruction,
    format_instruction_prompt,
    load_instruction_examples,
)
from training.instruction_sft import SFTConfig, run_sft
from training.train import TrainingConfig, run_training


def _create_base_checkpoint(tmp_path: Path) -> tuple[Path, Path, CharTokenizer]:
    examples = [
        InstructionExample("Say hello.", "Hello."),
        InstructionExample("Say goodbye.", "Goodbye."),
    ]
    all_text = "".join(
        f"User: {example.instruction}\nAssistant: {example.response}"
        for example in examples
    )
    tokenizer = CharTokenizer.from_text(all_text)
    vocabulary_path = tmp_path / "vocab.json"
    tokenizer.save(vocabulary_path)
    model_config = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=96,
        n_embd=8,
        n_head=2,
        n_layer=1,
        dropout=0,
    )
    training_config = TrainingConfig(
        batch_size=2,
        max_steps=1,
        eval_interval=1,
        eval_batches=1,
        checkpoint_interval=1,
        device="cpu",
    )
    data = torch.arange(128, dtype=torch.long) % tokenizer.vocab_size
    checkpoint_path = tmp_path / "base.pt"
    run_training(
        data,
        data,
        model_config,
        training_config,
        checkpoint_path,
        tmp_path / "base_metrics.jsonl",
    )
    return checkpoint_path, vocabulary_path, tokenizer


def test_instruction_prompt_format_and_response_only_targets() -> None:
    example = InstructionExample("Say hello.", "Hello.")
    tokenizer = CharTokenizer.from_text("User: Say hello.\nAssistant: Hello.")

    assert format_instruction_prompt(example.instruction) == (
        "User: Say hello.\nAssistant: "
    )
    encoded = encode_instruction(example, tokenizer, block_size=96)
    prefix_length = len(tokenizer.encode(format_instruction_prompt("Say hello.")))
    assert all(
        token_id == IGNORE_INDEX
        for token_id in encoded.target_ids[: prefix_length - 1]
    )
    assert sum(token_id != IGNORE_INDEX for token_id in encoded.target_ids) == (
        len(example.response) + 1
    )
    assert encoded.target_ids[-1] == tokenizer.eos_token_id


def test_instruction_encoding_rejects_unknown_characters() -> None:
    tokenizer = CharTokenizer.from_text("User: say.\nAssistant: yes.")

    with pytest.raises(ValueError, match="outside the tokenizer vocabulary"):
        encode_instruction(
            InstructionExample("Say hello🙂.", "yes."),
            tokenizer,
            block_size=96,
        )


def test_instruction_jsonl_loader_reports_invalid_records(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"instruction": "Only an instruction"}) + "\n")

    with pytest.raises(ValueError, match="response"):
        load_instruction_examples(path)


def test_sft_checkpoint_and_base_comparison_are_reproducible(tmp_path: Path) -> None:
    base_checkpoint, vocabulary_path, _ = _create_base_checkpoint(tmp_path)
    train_examples = [
        InstructionExample("Say hello.", "Hello."),
        InstructionExample("Say goodbye.", "Goodbye."),
    ]
    validation_examples = [InstructionExample("Say hello.", "Hello.")]
    test_examples = [InstructionExample("Say goodbye.", "Goodbye.")]
    config = SFTConfig(
        batch_size=2,
        max_steps=2,
        learning_rate=0.001,
        eval_interval=1,
        seed=11,
        device="cpu",
    )
    checkpoint_path = tmp_path / "sft.pt"
    metrics_path = tmp_path / "sft_metrics.jsonl"

    result = run_sft(
        base_checkpoint,
        vocabulary_path,
        train_examples,
        validation_examples,
        config,
        checkpoint_path,
        metrics_path,
    )
    report = compare_checkpoints(
        base_checkpoint,
        checkpoint_path,
        vocabulary_path,
        test_examples,
        device="cpu",
    )

    assert result.training_seconds >= 0
    assert checkpoint_path.is_file()
    assert checkpoint_path.with_name("sft_best.pt").is_file()
    records = [
        json.loads(line) for line in metrics_path.read_text().splitlines()
    ]
    assert [record["step"] for record in records] == [0, 1, 2]
    assert report["dataset_size"] == 1
    assert 0 <= report["base_model"]["exact_match_accuracy"] <= 1
    assert 0 <= report["instruction_tuned_model"]["exact_match_accuracy"] <= 1
    assert report["instruction_tuned_model"]["training_seconds"] >= 0
    assert len(report["limitations"]) >= 1
