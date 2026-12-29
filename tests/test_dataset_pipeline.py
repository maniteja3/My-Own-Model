from __future__ import annotations

import json

import pytest

from data.inspect_dataset import inspect_dataset
from data.prepare_dataset import (
    clean_paragraphs,
    extract_gutenberg_body,
    prepare_dataset,
    split_paragraphs,
)


def test_extract_gutenberg_body_excludes_license_notices() -> None:
    source = (
        "license header\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
        "The book.\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
        "license footer\n"
    )

    assert extract_gutenberg_body(source) == "\nThe book.\n"


def test_extract_gutenberg_body_requires_both_markers() -> None:
    with pytest.raises(ValueError, match="start marker"):
        extract_gutenberg_body("not a Gutenberg eBook")


def test_clean_paragraphs_normalizes_and_deduplicates() -> None:
    paragraphs = clean_paragraphs(
        "Cafe\u0301\nis ready.\n\nCafé is ready.\n\nSecond\u0000 paragraph."
    )

    assert paragraphs == ["Café is ready.", "Second paragraph."]


def test_split_paragraphs_preserves_order_and_has_no_overlap() -> None:
    paragraphs = [f"paragraph {index}" for index in range(10)]

    splits = split_paragraphs(paragraphs)

    assert splits["train"] == paragraphs[:8]
    assert splits["validation"] == paragraphs[8:9]
    assert splits["test"] == paragraphs[9:]
    assert sum(map(len, splits.values())) == len(paragraphs)


def test_split_paragraphs_rejects_invalid_ratios() -> None:
    with pytest.raises(ValueError, match="must be less than 1"):
        split_paragraphs(["a", "b", "c"], 0.8, 0.2)


def test_prepare_and_inspect_local_source(tmp_path) -> None:
    source = tmp_path / "source.txt"
    paragraphs = [f"Paragraph number {index}." for index in range(10)]
    source.write_text(
        "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n\n"
        + "\n\n".join(paragraphs)
        + "\n\n*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "processed"

    info = prepare_dataset(source_file=source, output_dir=output_dir)
    inspected = inspect_dataset(output_dir, sample_characters=30)

    assert info["paragraphs_after_cleaning"] == 10
    assert info["splits"]["train"]["paragraphs"] == 8
    assert info["splits"]["validation"]["paragraphs"] == 1
    assert info["splits"]["test"]["paragraphs"] == 1
    assert len(inspected["unique_characters"]) > 0
    assert inspected["sample"].startswith("Paragraph number 0.")
    assert json.loads((output_dir / "dataset_info.json").read_text())["dataset"]
