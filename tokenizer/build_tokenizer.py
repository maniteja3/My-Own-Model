"""Build and save a character vocabulary from the training text."""

from __future__ import annotations

import argparse
from pathlib import Path

from .char_tokenizer import CharTokenizer


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-text",
        type=Path,
        default=project_root / "data" / "processed" / "train.txt",
        help="Training split used to build the character vocabulary.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "tokenizer" / "vocab.json",
        help="Path for the saved tokenizer vocabulary.",
    )
    args = parser.parse_args()

    if not args.training_text.is_file():
        raise FileNotFoundError(
            f"Training text not found: {args.training_text}. "
            "Run data\\prepare_dataset.py first."
        )

    training_text = args.training_text.read_text(encoding="utf-8")
    if not training_text:
        raise ValueError("Training text is empty; cannot build a vocabulary.")

    tokenizer = CharTokenizer.from_text(training_text)
    tokenizer.save(args.output)
    print(f"Training characters: {len(training_text)}")
    print(f"Vocabulary size (including special tokens): {tokenizer.vocab_size}")
    print(f"Saved vocabulary to: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
