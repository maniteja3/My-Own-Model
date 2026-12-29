from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch

from model.transformer import TransformerConfig, TransformerLanguageModel
from training.train import (
    TrainingConfig,
    estimate_loss,
    get_batch,
    resolve_precision,
    run_training,
)


def test_get_batch_targets_are_one_token_ahead() -> None:
    token_ids = torch.arange(32, dtype=torch.long)

    inputs, targets = get_batch(token_ids, batch_size=4, block_size=6)

    assert inputs.shape == (4, 6)
    assert targets.shape == (4, 6)
    assert torch.all(targets == inputs + 1)


def test_get_batch_rejects_too_short_data() -> None:
    with pytest.raises(ValueError, match="Need more than"):
        get_batch(torch.arange(4, dtype=torch.long), batch_size=2, block_size=4)


def test_estimate_loss_restores_training_mode() -> None:
    model_config = TransformerConfig(
        vocab_size=8,
        block_size=4,
        n_embd=8,
        n_head=2,
        n_layer=1,
        dropout=0,
    )
    model = TransformerLanguageModel(model_config)
    training_config = TrainingConfig(
        batch_size=2,
        max_steps=1,
        eval_batches=1,
        device="cpu",
    )
    data = torch.arange(64, dtype=torch.long) % model_config.vocab_size
    model.train()

    losses = estimate_loss(model, data, data, training_config)

    assert losses["train"] > 0
    assert losses["validation"] > 0
    assert model.training


def test_training_saves_metrics_and_resumes(tmp_path) -> None:
    model_config = TransformerConfig(
        vocab_size=8,
        block_size=4,
        n_embd=8,
        n_head=2,
        n_layer=1,
        dropout=0,
    )
    training_config = TrainingConfig(
        batch_size=2,
        max_steps=2,
        learning_rate=0.01,
        eval_interval=1,
        eval_batches=1,
        checkpoint_interval=1,
        seed=3,
        device="cpu",
    )
    data = torch.arange(64, dtype=torch.long) % model_config.vocab_size
    checkpoint = tmp_path / "checkpoints" / "latest.pt"
    metrics = tmp_path / "logs" / "metrics.jsonl"

    first_run = run_training(
        data,
        data,
        model_config,
        training_config,
        checkpoint,
        metrics,
    )

    assert first_run.step == 2
    assert checkpoint.is_file()
    assert checkpoint.with_name("latest_best.pt").is_file()
    first_metrics = [
        json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines()
    ]
    assert [item["step"] for item in first_metrics] == [0, 1, 2]

    resumed = run_training(
        data,
        data,
        model_config,
        replace(training_config, max_steps=3),
        checkpoint,
        metrics,
        resume=True,
    )
    uninterrupted = run_training(
        data,
        data,
        model_config,
        replace(training_config, max_steps=3),
        tmp_path / "uninterrupted" / "latest.pt",
        tmp_path / "uninterrupted" / "metrics.jsonl",
    )
    resumed_metrics = [
        json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines()
    ]

    assert resumed.step == 3
    assert resumed_metrics[-1]["step"] == 3
    for resumed_parameter, uninterrupted_parameter in zip(
        resumed.model.parameters(),
        uninterrupted.model.parameters(),
    ):
        torch.testing.assert_close(resumed_parameter, uninterrupted_parameter)


def test_gradient_accumulation_and_cpu_precision_fallback(tmp_path) -> None:
    model_config = TransformerConfig(
        vocab_size=8,
        block_size=4,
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
        gradient_accumulation_steps=2,
        precision="auto",
        device="cpu",
    )
    data = torch.arange(64, dtype=torch.long) % model_config.vocab_size

    result = run_training(
        data,
        data,
        model_config,
        training_config,
        tmp_path / "accumulated.pt",
        tmp_path / "metrics.jsonl",
    )

    assert result.step == 1
    assert resolve_precision("auto", torch.device("cpu")) is None
    with pytest.raises(RuntimeError, match="only on CUDA"):
        resolve_precision("fp16", torch.device("cpu"))
    checkpoint = torch.load(
        tmp_path / "accumulated.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert checkpoint["training_config"]["gradient_accumulation_steps"] == 2


def test_resume_accepts_checkpoints_without_optimization_settings(tmp_path) -> None:
    model_config = TransformerConfig(
        vocab_size=8,
        block_size=4,
        n_embd=8,
        n_head=2,
        n_layer=1,
        dropout=0,
    )
    initial_config = TrainingConfig(
        batch_size=2,
        max_steps=1,
        eval_interval=1,
        eval_batches=1,
        checkpoint_interval=1,
        device="cpu",
    )
    data = torch.arange(64, dtype=torch.long) % model_config.vocab_size
    checkpoint_path = tmp_path / "legacy.pt"
    run_training(
        data,
        data,
        model_config,
        initial_config,
        checkpoint_path,
        tmp_path / "legacy_metrics.jsonl",
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint["model_config"].pop("efficient_attention")
    checkpoint["model_config"].pop("tie_embeddings")
    checkpoint["training_config"].pop("gradient_accumulation_steps")
    checkpoint["training_config"].pop("precision")
    torch.save(checkpoint, checkpoint_path)

    resumed = run_training(
        data,
        data,
        model_config,
        TrainingConfig(
            batch_size=2,
            max_steps=2,
            eval_interval=1,
            eval_batches=1,
            checkpoint_interval=1,
            device="cpu",
        ),
        checkpoint_path,
        tmp_path / "legacy_metrics.jsonl",
        resume=True,
    )

    assert resumed.step == 2
