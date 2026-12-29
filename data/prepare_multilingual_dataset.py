"""Prepare a balanced, attributed Tatoeba text corpus for HELIOS training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import io
import json
import tarfile
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, TextIO


SOURCE_URL = "https://tatoeba.org/en/downloads"
SOURCE_LICENSE = "CC BY 2.0 FR"
LANGUAGES = {
    "eng": "English",
    "hin": "Hindi",
    "spa": "Spanish",
    "fra": "French",
    "ara": "Arabic",
    "ben": "Bengali",
    "cmn": "Mandarin Chinese",
    "por": "Portuguese",
    "rus": "Russian",
    "jpn": "Japanese",
    "tel": "Telugu",
}


@dataclass(frozen=True)
class Sentence:
    sentence_id: str
    language_code: str
    text: str
    username: str
    priority: int


def _clean_text(value: str) -> str:
    normalized = unicodedata.normalize("NFC", value)
    printable = "".join(
        character if character.isprintable() else " " for character in normalized
    )
    return " ".join(printable.split())


def _priority(language_code: str, text: str) -> int:
    identity = f"{language_code}\0{text}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(identity).digest()[:16], "big")


def _text_digest(language_code: str, text: str) -> bytes:
    return hashlib.sha256(f"{language_code}\0{text}".encode("utf-8")).digest()


@contextmanager
def _open_detailed_sentences(input_path: Path) -> Iterator[TextIO]:
    if not input_path.name.lower().endswith(".tar.bz2"):
        with input_path.open("r", encoding="utf-8", newline="") as source_file:
            yield source_file
        return

    try:
        archive = tarfile.open(input_path, mode="r:bz2")
    except tarfile.ReadError as exc:
        raise ValueError(f"Invalid Tatoeba archive: {input_path}") from exc

    with archive:
        members = [
            member
            for member in archive.getmembers()
            if Path(member.name).name == "sentences_detailed.csv"
            and member.isfile()
        ]
        if len(members) != 1:
            raise ValueError(
                "Tatoeba archive must contain exactly one sentences_detailed.csv."
            )
        extracted_file = archive.extractfile(members[0])
        if extracted_file is None:
            raise ValueError("Could not read sentences_detailed.csv from the archive.")
        with io.TextIOWrapper(
            extracted_file,
            encoding="utf-8",
            newline="",
        ) as source_file:
            yield source_file


def _offer_sentence(
    sentence: Sentence,
    limit: int,
    heaps: dict[str, list[tuple[int, int]]],
    selected: dict[str, dict[int, Sentence]],
    selected_text_digests: dict[str, set[bytes]],
) -> None:
    candidates = selected[sentence.language_code]
    if sentence.priority in candidates:
        return

    code = sentence.language_code
    text_digest = _text_digest(code, sentence.text)
    language_text_digests = selected_text_digests[code]
    if text_digest in language_text_digests:
        return

    sentence_number = int(sentence.sentence_id)
    heap = heaps[code]
    key = (sentence.priority, sentence_number)
    if len(candidates) < limit:
        heapq.heappush(heap, (-key[0], -key[1]))
        candidates[sentence.priority] = sentence
        language_text_digests.add(text_digest)
        return

    largest_key = (-heap[0][0], -heap[0][1])
    if key >= largest_key:
        return

    heapq.heapreplace(heap, (-key[0], -key[1]))
    removed_priority, _ = largest_key
    removed = candidates.pop(removed_priority)
    language_text_digests.remove(_text_digest(code, removed.text))
    candidates[sentence.priority] = sentence
    language_text_digests.add(text_digest)


def _read_sentences(
    input_path: Path,
    max_sentences_per_language: int,
) -> tuple[dict[str, dict[int, Sentence]], int]:
    heaps = {code: [] for code in LANGUAGES}
    selected = {code: {} for code in LANGUAGES}
    selected_text_digests = {code: set() for code in LANGUAGES}
    skipped_without_author = 0

    with _open_detailed_sentences(input_path) as source_file:
        reader = csv.reader(source_file, delimiter="\t")
        for line_number, row in enumerate(reader, start=1):
            if len(row) != 6:
                raise ValueError(
                    f"Expected six tab-separated fields in {input_path} "
                    f"at line {line_number}; found {len(row)}."
                )
            sentence_id, language_code, text, username, _, _ = row
            if language_code not in LANGUAGES:
                continue
            if not sentence_id.isdigit():
                raise ValueError(
                    f"Invalid Tatoeba sentence ID in {input_path} "
                    f"at line {line_number}."
                )
            cleaned_text = _clean_text(text)
            author = username.strip()
            if not cleaned_text:
                continue
            if not author:
                skipped_without_author += 1
                continue

            _offer_sentence(
                Sentence(
                    sentence_id=sentence_id,
                    language_code=language_code,
                    text=cleaned_text,
                    username=author,
                    priority=_priority(language_code, cleaned_text),
                ),
                max_sentences_per_language,
                heaps,
                selected,
                selected_text_digests,
            )

    return selected, skipped_without_author


def _split_sentences(
    sentences: list[Sentence],
) -> dict[str, list[Sentence]]:
    if len(sentences) < 10:
        raise ValueError(
            "Each target language needs at least 10 unique attributed sentences "
            "to create train, validation, and test splits."
        )

    ordered = sorted(sentences, key=lambda sentence: sentence.priority)
    train_end = max(1, int(len(ordered) * 0.8))
    validation_end = max(train_end + 1, int(len(ordered) * 0.9))
    return {
        "train": ordered[:train_end],
        "validation": ordered[train_end:validation_end],
        "test": ordered[validation_end:],
    }


def prepare_multilingual_dataset(
    detailed_sentences_file: Path,
    output_dir: Path,
    max_sentences_per_language: int = 2000,
) -> dict[str, object]:
    """Create deterministic language-balanced splits and contributor attributions."""
    if not detailed_sentences_file.is_file():
        raise FileNotFoundError(
            f"Tatoeba detailed sentences file not found: {detailed_sentences_file}"
        )
    if (
        isinstance(max_sentences_per_language, bool)
        or not isinstance(max_sentences_per_language, int)
        or max_sentences_per_language < 10
    ):
        raise ValueError("max_sentences_per_language must be an integer of at least 10.")

    selected, skipped_without_author = _read_sentences(
        detailed_sentences_file,
        max_sentences_per_language,
    )
    missing_languages = [
        f"{LANGUAGES[code]} ({code})"
        for code, records in selected.items()
        if len(records) < 10
    ]
    if missing_languages:
        raise ValueError(
            "Tatoeba data has fewer than 10 unique attributed sentences for: "
            + ", ".join(missing_languages)
        )

    splits_by_language = {
        code: _split_sentences(list(records.values()))
        for code, records in selected.items()
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    split_counts: dict[str, dict[str, int]] = {
        split_name: {} for split_name in ("train", "validation", "test")
    }
    attribution_path = output_dir / "attributions.jsonl"
    with attribution_path.open("w", encoding="utf-8", newline="\n") as manifest:
        for split_name in ("train", "validation", "test"):
            lines: list[str] = []
            for code in LANGUAGES:
                sentences = splits_by_language[code][split_name]
                split_counts[split_name][code] = len(sentences)
                for sentence in sentences:
                    lines.append(f"<lang:{code}> {sentence.text}")
                    manifest.write(
                        json.dumps(
                            {
                                "sentence_id": sentence.sentence_id,
                                "language_code": code,
                                "language": LANGUAGES[code],
                                "username": sentence.username,
                                "split": split_name,
                                "source_url": (
                                    "https://tatoeba.org/en/sentences/show/"
                                    f"{sentence.sentence_id}"
                                ),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            (output_dir / f"{split_name}.txt").write_text(
                "\n".join(lines) + "\n",
                encoding="utf-8",
                newline="\n",
            )

    total_sentences = sum(
        sum(counts.values()) for counts in split_counts.values()
    )
    dataset_info: dict[str, object] = {
        "dataset": "Tatoeba detailed sentences",
        "source_url": SOURCE_URL,
        "license": SOURCE_LICENSE,
        "language_codes": LANGUAGES,
        "max_sentences_per_language": max_sentences_per_language,
        "total_sentences": total_sentences,
        "skipped_sentences_without_attribution": skipped_without_author,
        "split_counts": split_counts,
        "attribution_manifest": attribution_path.name,
        "text_format": "<lang:ISO-639-3> sentence",
    }
    (output_dir / "dataset_info.json").write_text(
        json.dumps(dataset_info, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return dataset_info


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--detailed-sentences",
        type=Path,
        required=True,
        help=(
            "Path to Tatoeba's Detailed Sentences TSV export or "
            "sentences_detailed.tar.bz2 archive."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data" / "multilingual_processed",
    )
    parser.add_argument(
        "--max-sentences-per-language",
        type=int,
        default=2000,
        help="Maximum unique sentences kept for each target language.",
    )
    args = parser.parse_args()

    summary = prepare_multilingual_dataset(
        args.detailed_sentences,
        args.output_dir,
        args.max_sentences_per_language,
    )
    print(f"Dataset: {summary['dataset']}")
    print(f"License: {summary['license']}")
    print(f"Sentences: {summary['total_sentences']}")
    print(f"Saved splits and contributor attributions to: {args.output_dir.resolve()}")
    for split_name, counts in summary["split_counts"].items():
        print(
            f"{split_name}: "
            + ", ".join(
                f"{LANGUAGES[code]}={count}" for code, count in counts.items()
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
