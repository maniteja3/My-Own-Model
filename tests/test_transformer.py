from __future__ import annotations

from pathlib import Path

import pytest
import torch

from model.transformer import TransformerConfig, TransformerLanguageModel


def test_config_loads_from_project_json() -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "model_config.json"

    config = TransformerConfig.from_json(config_path)

    assert config.vocab_size == 79
    assert config.n_embd % config.n_head == 0


def test_config_rejects_incompatible_attention_dimensions() -> None:
    with pytest.raises(ValueError, match="divisible"):
        TransformerConfig(vocab_size=16, n_embd=10, n_head=3)


def test_model_logits_loss_and_gradients_have_expected_shapes() -> None:
    config = TransformerConfig(
        vocab_size=17,
        block_size=8,
        n_embd=16,
        n_head=4,
        n_layer=2,
        dropout=0,
    )
    model = TransformerLanguageModel(config)
    input_ids = torch.randint(0, config.vocab_size, (2, 6))
    targets = torch.randint(0, config.vocab_size, (2, 6))

    logits, loss = model(input_ids, targets)

    assert logits.shape == (2, 6, config.vocab_size)
    assert loss is not None and loss.ndim == 0
    assert model.parameter_count() > 0
    loss.backward()
    assert model.token_embedding.weight.grad is not None


def test_future_token_cannot_change_earlier_logits() -> None:
    torch.manual_seed(7)
    config = TransformerConfig(
        vocab_size=19,
        block_size=8,
        n_embd=16,
        n_head=4,
        n_layer=2,
        dropout=0,
    )
    model = TransformerLanguageModel(config).eval()
    original = torch.randint(0, config.vocab_size, (1, 5))
    changed_future = original.clone()
    changed_future[0, 4] = (changed_future[0, 4] + 1) % config.vocab_size

    with torch.no_grad():
        original_logits, _ = model(original)
        changed_logits, _ = model(changed_future)

    torch.testing.assert_close(original_logits[:, :4], changed_logits[:, :4])


def test_model_rejects_sequence_longer_than_context() -> None:
    config = TransformerConfig(vocab_size=10, block_size=4, n_embd=8, n_head=2)
    model = TransformerLanguageModel(config)

    with pytest.raises(ValueError, match="exceeds block size"):
        model(torch.zeros((1, 5), dtype=torch.long))


def test_generation_crops_long_prompts_and_restores_training_mode() -> None:
    config = TransformerConfig(
        vocab_size=10,
        block_size=4,
        n_embd=8,
        n_head=2,
        n_layer=1,
        dropout=0,
    )
    model = TransformerLanguageModel(config).train()
    prompt = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)

    generated = model.generate(prompt, max_new_tokens=2, top_k=3)

    assert generated.shape == (1, 7)
    assert model.training


def test_scaled_dot_product_attention_matches_manual_attention() -> None:
    torch.manual_seed(19)
    efficient_config = TransformerConfig(
        vocab_size=13,
        block_size=8,
        n_embd=16,
        n_head=4,
        n_layer=2,
        dropout=0,
        efficient_attention=True,
    )
    manual_config = TransformerConfig(
        vocab_size=13,
        block_size=8,
        n_embd=16,
        n_head=4,
        n_layer=2,
        dropout=0,
        efficient_attention=False,
    )
    efficient_model = TransformerLanguageModel(efficient_config).eval()
    manual_model = TransformerLanguageModel(manual_config).eval()
    manual_model.load_state_dict(efficient_model.state_dict())
    input_ids = torch.randint(0, efficient_config.vocab_size, (2, 6))

    with torch.no_grad():
        efficient_logits, _ = efficient_model(input_ids)
        manual_logits, _ = manual_model(input_ids)

    torch.testing.assert_close(efficient_logits, manual_logits, rtol=1e-5, atol=1e-6)


def test_weight_tying_shares_embedding_and_output_parameters() -> None:
    untied_config = TransformerConfig(
        vocab_size=13,
        n_embd=16,
        n_head=4,
        n_layer=1,
        tie_embeddings=False,
    )
    tied_config = TransformerConfig(
        vocab_size=13,
        n_embd=16,
        n_head=4,
        n_layer=1,
        tie_embeddings=True,
    )
    untied_model = TransformerLanguageModel(untied_config)
    tied_model = TransformerLanguageModel(tied_config)

    assert tied_model.token_embedding.weight is tied_model.language_model_head.weight
    assert (
        untied_model.parameter_count() - tied_model.parameter_count()
        == tied_config.vocab_size * tied_config.n_embd
    )
