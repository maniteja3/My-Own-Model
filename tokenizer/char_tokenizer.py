"""A small Unicode-aware character tokenizer for HELIOS AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


class CharTokenizer:
    SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>")
    FORMAT_VERSION = 1

    def __init__(self, characters: Iterable[str]) -> None:
        unique_characters = list(characters)
        if any(not isinstance(character, str) or len(character) != 1 for character in unique_characters):
            raise ValueError("Every vocabulary entry must be one character.")
        if len(unique_characters) != len(set(unique_characters)):
            raise ValueError("Character vocabulary entries must be unique.")

        self.id_to_token = [*self.SPECIAL_TOKENS, *unique_characters]
        self.token_to_id = {
            token: token_id for token_id, token in enumerate(self.id_to_token)
        }
        self._character_to_id = {
            character: token_id
            for token_id, character in enumerate(unique_characters, start=len(self.SPECIAL_TOKENS))
        }

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        """Build a sorted character vocabulary from text."""
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    @property
    def pad_token_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def unk_token_id(self) -> int:
        return self.token_to_id["<unk>"]

    @property
    def bos_token_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_token_id(self) -> int:
        return self.token_to_id["<eos>"]

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        token_ids = [self._character_to_id.get(character, self.unk_token_id) for character in text]
        if add_bos:
            token_ids.insert(0, self.bos_token_id)
        if add_eos:
            token_ids.append(self.eos_token_id)
        return token_ids

    def decode(
        self,
        token_ids: Iterable[int],
        skip_special_tokens: bool = True,
    ) -> str:
        decoded_tokens: list[str] = []
        ignored_tokens = {
            self.pad_token_id,
            self.bos_token_id,
            self.eos_token_id,
        }
        for token_id in token_ids:
            if not isinstance(token_id, int) or not 0 <= token_id < self.vocab_size:
                raise ValueError(f"Token ID is outside the vocabulary: {token_id!r}")
            if skip_special_tokens and token_id in ignored_tokens:
                continue
            decoded_tokens.append(self.id_to_token[token_id])
        return "".join(decoded_tokens)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": self.FORMAT_VERSION,
            "special_tokens": list(self.SPECIAL_TOKENS),
            "characters": self.id_to_token[len(self.SPECIAL_TOKENS) :],
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> CharTokenizer:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Tokenizer vocabulary must be a JSON object.")
        if payload.get("format_version") != cls.FORMAT_VERSION:
            raise ValueError("Unsupported tokenizer vocabulary format version.")
        if payload.get("special_tokens") != list(cls.SPECIAL_TOKENS):
            raise ValueError("Tokenizer special tokens do not match this implementation.")
        characters = payload.get("characters")
        if not isinstance(characters, list):
            raise ValueError("Tokenizer characters must be stored as a JSON list.")
        return cls(characters)
