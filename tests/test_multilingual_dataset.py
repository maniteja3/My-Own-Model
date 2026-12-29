from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest

from data.prepare_multilingual_dataset import (
    LANGUAGES,
    prepare_multilingual_dataset,
)


_NATIVE_SAMPLES = {
    "hin": "नमस्ते",
    "ara": "مرحبا",
    "ben": "নমস্কার",
    "cmn": "你好",
    "jpn": "こんにちは",
    "tel": "నమస్కారం",
}


def _write_tatoeba_rows(path: Path, rows: list[list[str]]) -> None:
    path.write_text(
        "".join("\t".join(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_prepare_multilingual_dataset_balances_splits_and_keeps_attribution(
    tmp_path: Path,
) -> None:
    rows: list[list[str]] = []
    sentence_id = 1
    for code in LANGUAGES:
        for index in range(100):
            sample = _NATIVE_SAMPLES.get(code, f"Sample {code}")
            rows.append(
                [
                    str(sentence_id),
                    code,
                    f"{sample} {index}.",
                    f"contributor-{code}-{index}",
                    "2026-01-01",
                    "2026-01-01",
                ]
            )
            sentence_id += 1
    rows.append(
        [
            str(sentence_id),
            "hin",
            "नमस्ते 0.",
            "duplicate-contributor",
            "2026-01-01",
            "2026-01-01",
        ]
    )
    rows.append(
        [
            str(sentence_id + 1),
            "deu",
            "Ignored language.",
            "contributor-deu",
            "2026-01-01",
            "2026-01-01",
        ]
    )
    rows.append(
        [
            str(sentence_id + 2),
            "tel",
            "అనామక వాక్యం",
            "",
            "2026-01-01",
            "2026-01-01",
        ]
    )

    source = tmp_path / "sentences_detailed.tsv"
    output = tmp_path / "processed"
    _write_tatoeba_rows(source, rows)

    summary = prepare_multilingual_dataset(source, output, 50)

    assert summary["total_sentences"] == len(LANGUAGES) * 50
    assert summary["license"] == "CC BY 2.0 FR"
    assert summary["skipped_sentences_without_attribution"] == 1
    for code in LANGUAGES:
        assert summary["split_counts"]["train"][code] == 40
        assert summary["split_counts"]["validation"][code] == 5
        assert summary["split_counts"]["test"][code] == 5

    split_text = "\n".join(
        (output / f"{split_name}.txt").read_text(encoding="utf-8")
        for split_name in ("train", "validation", "test")
    )
    assert "<lang:hin>" in split_text
    assert "नमस्ते" in split_text
    assert "Ignored language." not in split_text
    assert "అనామక వాక్యం" not in split_text

    attributions = [
        json.loads(line)
        for line in (output / "attributions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(attributions) == len(LANGUAGES) * 50
    assert all(item["username"] for item in attributions)
    assert all(
        item["source_url"].startswith("https://tatoeba.org/")
        for item in attributions
    )

    repeated_output = tmp_path / "repeated"
    prepare_multilingual_dataset(source, repeated_output, 50)
    assert (output / "train.txt").read_bytes() == (
        repeated_output / "train.txt"
    ).read_bytes()


def test_prepare_multilingual_dataset_rejects_malformed_rows(
    tmp_path: Path,
) -> None:
    source = tmp_path / "malformed.tsv"
    source.write_text("1\thing\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected six tab-separated fields"):
        prepare_multilingual_dataset(source, tmp_path / "processed")


def test_prepare_multilingual_dataset_reads_official_tar_bz2_archive(
    tmp_path: Path,
) -> None:
    rows: list[list[str]] = []
    sentence_id = 1
    for code in LANGUAGES:
        for index in range(10):
            rows.append(
                [
                    str(sentence_id),
                    code,
                    f"Sample {code} {index}.",
                    f"contributor-{code}-{index}",
                    "2026-01-01",
                    "2026-01-01",
                ]
            )
            sentence_id += 1
    tsv = tmp_path / "sentences_detailed.csv"
    _write_tatoeba_rows(tsv, rows)
    archive_path = tmp_path / "sentences_detailed.tar.bz2"
    with tarfile.open(archive_path, mode="w:bz2") as archive:
        archive.add(tsv, arcname=tsv.name)

    summary = prepare_multilingual_dataset(
        archive_path,
        tmp_path / "processed",
        max_sentences_per_language=10,
    )

    assert summary["total_sentences"] == len(LANGUAGES) * 10


def test_prepare_multilingual_dataset_rejects_missing_target_languages(
    tmp_path: Path,
) -> None:
    source = tmp_path / "partial.tsv"
    rows = [
        [
            str(index),
            "eng",
            f"English sample {index}",
            f"contributor-{index}",
            "2026-01-01",
            "2026-01-01",
        ]
        for index in range(1, 12)
    ]
    _write_tatoeba_rows(source, rows)

    with pytest.raises(ValueError, match="fewer than 10 unique attributed sentences"):
        prepare_multilingual_dataset(source, tmp_path / "processed")
