from __future__ import annotations

import torch

from model.optimization import (
    parameter_memory_bytes,
    quantize_dynamic_int8,
    save_inference_checkpoint,
    tensor_storage_bytes,
)
from model.transformer import TransformerConfig, TransformerLanguageModel


def test_inference_checkpoint_omits_optimizer_state_and_is_loadable(tmp_path) -> None:
    config = TransformerConfig(
        vocab_size=11,
        block_size=8,
        n_embd=8,
        n_head=2,
        n_layer=1,
    )
    model = TransformerLanguageModel(config)
    checkpoint_path = tmp_path / "inference.pt"

    save_inference_checkpoint(model, checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["model_config"]["vocab_size"] == config.vocab_size
    assert "model_state_dict" in checkpoint
    assert "optimizer_state_dict" not in checkpoint
    restored_model = TransformerLanguageModel(
        TransformerConfig(**checkpoint["model_config"])
    )
    restored_model.load_state_dict(checkpoint["model_state_dict"])
    assert parameter_memory_bytes(model) > 0


def test_dynamic_int8_quantization_runs_on_cpu() -> None:
    config = TransformerConfig(
        vocab_size=11,
        block_size=8,
        n_embd=8,
        n_head=2,
        n_layer=1,
        dropout=0,
    )
    model = TransformerLanguageModel(config).eval()
    quantized_model = quantize_dynamic_int8(model)

    logits, _ = quantized_model(torch.tensor([[1, 2, 3]], dtype=torch.long))

    assert logits.shape == (1, 3, config.vocab_size)
    assert torch.isfinite(logits).all()
    assert model.language_model_head.weight.dtype == torch.float32
    assert tensor_storage_bytes(quantized_model) < tensor_storage_bytes(model)
