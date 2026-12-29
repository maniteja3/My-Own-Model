from __future__ import annotations

import json

import pytest

from tokenizer.char_tokenizer import CharTokenizer


def test_encode_decode_round_trip_including_unicode() -> None:
    text = "Hello,\nHELIOS! Café."
    tokenizer = CharTokenizer.from_text(text)

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_unknown_characters_use_visible_unknown_token() -> None:
    tokenizer = CharTokenizer.from_text("known text")

    encoded = tokenizer.encode("known🙂")

    assert encoded[-1] == tokenizer.unk_token_id
    assert tokenizer.decode(encoded) == "known<unk>"


def test_optional_boundary_tokens_and_padding_decode() -> None:
    tokenizer = CharTokenizer.from_text("Hi")
    encoded = tokenizer.encode("Hi", add_bos=True, add_eos=True)

    assert encoded == [
        tokenizer.bos_token_id,
        *tokenizer.encode("Hi"),
        tokenizer.eos_token_id,
    ]
    assert tokenizer.decode([tokenizer.pad_token_id, *encoded]) == "Hi"
    assert tokenizer.decode(encoded, skip_special_tokens=False) == "<bos>Hi<eos>"


def test_save_and_load_preserve_vocabulary_and_encoding(tmp_path) -> None:
    text = "Alice’s adventures"
    tokenizer = CharTokenizer.from_text(text)
    vocabulary_file = tmp_path / "nested" / "vocab.json"

    tokenizer.save(vocabulary_file)
    loaded = CharTokenizer.load(vocabulary_file)

    assert loaded.id_to_token == tokenizer.id_to_token
    assert loaded.encode(text) == tokenizer.encode(text)
    assert loaded.decode(loaded.encode(text)) == text


def test_load_rejects_unknown_format_version(tmp_path) -> None:
    vocabulary_file = tmp_path / "vocab.json"
    vocabulary_file.write_text(
        json.dumps(
            {
                "format_version": 999,
                "special_tokens": list(CharTokenizer.SPECIAL_TOKENS),
                "characters": ["a"],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unsupported"):
        CharTokenizer.load(vocabulary_file)


def test_decode_rejects_out_of_range_token_id() -> None:
    tokenizer = CharTokenizer.from_text("text")

    with pytest.raises(ValueError, match="outside the vocabulary"):
        tokenizer.decode([tokenizer.vocab_size])
