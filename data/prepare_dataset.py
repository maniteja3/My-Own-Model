"""Download, clean, deduplicate, and split the starter text dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import unicodedata
from pathlib import Path
from urllib.request import Request, urlopen


DATASET_NAME = "Alice's Adventures in Wonderland"
SOURCE_URL = "https://www.gutenberg.org/cache/epub/11/pg11.txt"
SOURCE_PAGE = "https://www.gutenberg.org/ebooks/11"
LICENSE_NOTE = (
    "Project Gutenberg identifies this eBook as public domain in the USA. "
    "Users outside the USA must check their local laws before use."
)
START_MARKER = re.compile(
    r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE | re.DOTALL,
)
END_MARKER = re.compile(
    r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
    re.IGNORECASE | re.DOTALL,
)
SPLIT_NAMES = ("train", "validation", "test")


def download_source(destination: Path) -> None:
    """Download the official plain-text eBook to destination."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")
    request = Request(
        SOURCE_URL,
        headers={"User-Agent": "HELIOS-AI educational dataset preparation"},
    )

    try:
        with urlopen(request, timeout=30) as response:
            with temporary_path.open("wb") as temporary_file:
                shutil.copyfileobj(response, temporary_file)
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def extract_gutenberg_body(source_text: str) -> str:
    """Return only the book body, excluding the Project Gutenberg notices."""
    start_match = START_MARKER.search(source_text)
    if start_match is None:
        raise ValueError("Could not find the Project Gutenberg start marker.")

    end_match = END_MARKER.search(source_text, start_match.end())
    if end_match is None:
        raise ValueError("Could not find the Project Gutenberg end marker.")

    return source_text[start_match.end() : end_match.start()]


def clean_paragraphs(book_text: str) -> list[str]:
    """Normalize whitespace and Unicode, remove controls, and deduplicate."""
    normalized = unicodedata.normalize("NFC", book_text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = "".join(
        character
        if character in "\n\t" or character.isprintable()
        else " "
        for character in normalized
    )

    paragraphs: list[str] = []
    seen: set[str] = set()
    for block in re.split(r"\n\s*\n+", normalized):
        paragraph = re.sub(r"\s+", " ", block).strip()
        if paragraph and paragraph not in seen:
            seen.add(paragraph)
            paragraphs.append(paragraph)

    return paragraphs


def split_paragraphs(
    paragraphs: list[str],
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
) -> dict[str, list[str]]:
    """Split in source order so adjacent text is not randomly mixed."""
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be greater than 0 and less than 1.")
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be greater than 0 and less than 1.")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio + validation_ratio must be less than 1.")
    if len(paragraphs) < 3:
        raise ValueError("At least three paragraphs are needed for three splits.")

    count = len(paragraphs)
    train_end = max(1, min(count - 2, int(count * train_ratio)))
    validation_end = max(
        train_end + 1,
        min(count - 1, int(count * (train_ratio + validation_ratio))),
    )

    return {
        "train": paragraphs[:train_end],
        "validation": paragraphs[train_end:validation_end],
        "test": paragraphs[validation_end:],
    }


def prepare_dataset(
    source_file: Path | None = None,
    output_dir: Path | None = None,
    force_download: bool = False,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
) -> dict[str, object]:
    """Prepare all dataset files and return a compact summary."""
    project_root = Path(__file__).resolve().parent.parent
    raw_file = project_root / "data" / "raw" / "alice_in_wonderland.txt"
    processed_dir = output_dir or project_root / "data" / "processed"

    if source_file is not None:
        if force_download:
            raise ValueError("--force-download cannot be used with --source-file.")
        input_file = source_file
        if not input_file.is_file():
            raise FileNotFoundError(f"Source file does not exist: {input_file}")
    else:
        input_file = raw_file
        if force_download or not input_file.is_file():
            download_source(input_file)

    source_bytes = input_file.read_bytes()
    source_text = source_bytes.decode("utf-8-sig")
    book_body = extract_gutenberg_body(source_text)
    paragraphs = clean_paragraphs(book_body)
    splits = split_paragraphs(paragraphs, train_ratio, validation_ratio)

    processed_dir.mkdir(parents=True, exist_ok=True)
    split_summary: dict[str, dict[str, int]] = {}
    for split_name in SPLIT_NAMES:
        split_text = "\n\n".join(splits[split_name]) + "\n"
        (processed_dir / f"{split_name}.txt").write_text(
            split_text,
            encoding="utf-8",
            newline="\n",
        )
        split_summary[split_name] = {
            "paragraphs": len(splits[split_name]),
            "characters": len(split_text),
        }

    all_text = "\n\n".join(paragraphs)
    dataset_info: dict[str, object] = {
        "dataset": DATASET_NAME,
        "source_url": SOURCE_PAGE,
        "license_note": LICENSE_NOTE,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "paragraphs_after_cleaning": len(paragraphs),
        "unique_character_count": len(set(all_text)),
        "split_ratios": {
            "train": train_ratio,
            "validation": validation_ratio,
            "test": 1 - train_ratio - validation_ratio,
        },
        "splits": split_summary,
    }
    (processed_dir / "dataset_info.json").write_text(
        json.dumps(dataset_info, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return dataset_info


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-file",
        type=Path,
        help="Use a local Project Gutenberg text file instead of downloading it.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data" / "processed",
        help="Directory for train.txt, validation.txt, test.txt, and metadata.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Download a fresh copy even if the raw file already exists.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    args = parser.parse_args()

    summary = prepare_dataset(
        source_file=args.source_file,
        output_dir=args.output_dir,
        force_download=args.force_download,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
    )
    print(f"Dataset: {summary['dataset']}")
    print(f"Unique characters: {summary['unique_character_count']}")
    for split_name in SPLIT_NAMES:
        split = summary["splits"][split_name]
        print(
            f"{split_name}: {split['paragraphs']} paragraphs, "
            f"{split['characters']} characters"
        )
    print(f"Saved processed files to: {args.output_dir.resolve()}")
    print(f"License note: {summary['license_note']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
