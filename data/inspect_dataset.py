"""Print split sizes, character vocabulary, and a short training sample."""

from __future__ import annotations

import argparse
from pathlib import Path


SPLIT_NAMES = ("train", "validation", "test")


def inspect_dataset(
    dataset_dir: Path,
    sample_characters: int = 500,
) -> dict[str, object]:
    if sample_characters < 1:
        raise ValueError("sample_characters must be a positive integer.")

    split_text: dict[str, str] = {}
    for split_name in SPLIT_NAMES:
        split_file = dataset_dir / f"{split_name}.txt"
        if not split_file.is_file():
            raise FileNotFoundError(
                f"Missing {split_file}. Run data\\prepare_dataset.py first."
            )
        split_text[split_name] = split_file.read_text(encoding="utf-8")

    combined_text = "".join(split_text.values())
    summary: dict[str, object] = {
        "splits": {
            split_name: {
                "characters": len(text),
                "bytes": len(text.encode("utf-8")),
                "paragraphs": sum(bool(part.strip()) for part in text.split("\n\n")),
            }
            for split_name, text in split_text.items()
        },
        "unique_characters": sorted(set(combined_text)),
        "sample": split_text["train"][:sample_characters].strip(),
    }
    return summary


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=project_root / "data" / "processed",
    )
    parser.add_argument("--sample-characters", type=int, default=500)
    args = parser.parse_args()

    summary = inspect_dataset(args.dataset_dir, args.sample_characters)
    print("Dataset split sizes:")
    for split_name in SPLIT_NAMES:
        split = summary["splits"][split_name]
        print(
            f"  {split_name}: {split['paragraphs']} paragraphs, "
            f"{split['characters']} characters, {split['bytes']} bytes"
        )
    print(f"Unique characters: {len(summary['unique_characters'])}")
    print(f"Character vocabulary: {summary['unique_characters']!r}")
    print("Training sample:")
    print(summary["sample"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
