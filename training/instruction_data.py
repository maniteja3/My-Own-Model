"""Read and encode HELIOS AI instruction/response examples."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from tokenizer.char_tokenizer import CharTokenizer


IGNORE_INDEX = -100


@dataclass(frozen=True)
class InstructionExample:
    instruction: str
    response: str


@dataclass(frozen=True)
class EncodedInstruction:
    input_ids: tuple[int, ...]
    target_ids: tuple[int, ...]


def format_instruction_prompt(instruction: str) -> str:
    normalized_instruction = instruction.strip()
    if not normalized_instruction:
        raise ValueError("Instruction cannot be empty.")
    return f"User: {normalized_instruction}\nAssistant: "


def load_instruction_examples(path: Path) -> list[InstructionExample]:
    if not path.is_file():
        raise FileNotFoundError(f"Instruction dataset not found: {path}")

    examples: list[InstructionExample] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON in {path} at line {line_number}: {error.msg}"
            ) from error
        if not isinstance(record, dict):
            raise ValueError(f"Expected a JSON object in {path} at line {line_number}.")
        instruction = record.get("instruction")
        response = record.get("response")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(
                f"Missing non-empty instruction in {path} at line {line_number}."
            )
        if not isinstance(response, str) or not response.strip():
            raise ValueError(
                f"Missing non-empty response in {path} at line {line_number}."
            )
        examples.append(InstructionExample(instruction.strip(), response.strip()))

    if not examples:
        raise ValueError(f"Instruction dataset is empty: {path}")
    return examples


def encode_instruction(
    example: InstructionExample,
    tokenizer: CharTokenizer,
    block_size: int,
) -> EncodedInstruction:
    if block_size < 2:
        raise ValueError("block_size must be at least 2.")
    prompt_ids = tokenizer.encode(format_instruction_prompt(example.instruction))
    response_ids = tokenizer.encode(example.response)
    if tokenizer.unk_token_id in prompt_ids:
        raise ValueError(
            f"Instruction contains characters outside the tokenizer vocabulary: "
            f"{example.instruction!r}"
        )
    if tokenizer.unk_token_id in response_ids:
        raise ValueError(
            f"Response contains characters outside the tokenizer vocabulary: "
            f"{example.response!r}"
        )

    full_sequence = [*prompt_ids, *response_ids, tokenizer.eos_token_id]
    input_ids = full_sequence[:-1]
    target_ids = full_sequence[1:]
    first_response_target = len(prompt_ids) - 1
    target_ids[:first_response_target] = [IGNORE_INDEX] * first_response_target
    if len(input_ids) > block_size:
        raise ValueError(
            f"Instruction example needs {len(input_ids)} input tokens, "
            f"exceeding model block size {block_size}: {example.instruction!r}"
        )
    return EncodedInstruction(tuple(input_ids), tuple(target_ids))


def collate_instructions(
    examples: list[EncodedInstruction],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not examples:
        raise ValueError("Cannot collate an empty instruction batch.")
    max_length = max(len(example.input_ids) for example in examples)
    input_ids = torch.full(
        (len(examples), max_length),
        pad_token_id,
        dtype=torch.long,
    )
    target_ids = torch.full(
        (len(examples), max_length),
        IGNORE_INDEX,
        dtype=torch.long,
    )
    for row, example in enumerate(examples):
        length = len(example.input_ids)
        input_ids[row, :length] = torch.tensor(example.input_ids, dtype=torch.long)
        target_ids[row, :length] = torch.tensor(example.target_ids, dtype=torch.long)
    return input_ids, target_ids
