"""Optional model optimizations and compact inference-checkpoint export."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import cast

import torch
from torch import nn

from model.transformer import TransformerLanguageModel


def quantize_dynamic_int8(model: TransformerLanguageModel) -> TransformerLanguageModel:
    """Create a CPU dynamic-int8 copy of the model's linear layers."""
    if any(parameter.device.type != "cpu" for parameter in model.parameters()):
        raise ValueError("Dynamic int8 quantization requires a CPU model.")
    quantized_model = torch.ao.quantization.quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8,
        inplace=False,
    )
    return cast(TransformerLanguageModel, quantized_model)


def save_inference_checkpoint(
    model: TransformerLanguageModel,
    path: Path,
) -> None:
    """Save only model configuration and weights, omitting training state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    checkpoint = {
        "format_version": 1,
        "model_config": asdict(model.config),
        "model_state_dict": model.state_dict(),
    }
    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def parameter_memory_bytes(model: nn.Module) -> int:
    """Return the storage size of unique model parameters in bytes."""
    unique_parameters = {id(parameter): parameter for parameter in model.parameters()}
    return sum(
        parameter.numel() * parameter.element_size()
        for parameter in unique_parameters.values()
    )


def tensor_storage_bytes(model: nn.Module) -> int:
    """Count unique tensor storages, including packed dynamic-quantized weights."""
    seen_storages: set[tuple[str, int, int]] = set()

    def visit(value: object) -> int:
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            storage_key = (
                str(value.device),
                storage.data_ptr(),
                storage.nbytes(),
            )
            if storage_key in seen_storages:
                return 0
            seen_storages.add(storage_key)
            return storage.nbytes()
        if isinstance(value, dict):
            return sum(visit(item) for item in value.values())
        if isinstance(value, (tuple, list)):
            return sum(visit(item) for item in value)
        return 0

    return visit(model.state_dict())
