"""Exact local lookup for a small set of sourced factual questions."""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path


_CAPITAL_QUESTION_PATTERNS = (
    re.compile(
        r"^(?:what(?:\s+is|'s)\s+)?(?:the\s+)?capital(?:\s+city)?\s+of\s+"
        r"(?P<country>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:what(?:\s+is|'s)\s+)?(?P<country>.+?)(?:'s|’s)\s+"
        r"(?:the\s+)?capital(?:\s+city)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?P<country>[\w][\w\s.'’-]*)\s+capital$",
        re.IGNORECASE,
    ),
)
_ENTITY_ID_PATTERN = re.compile(r"^Q[1-9]\d*$")


def _normalize_name(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _required_text(record: dict[str, object], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Country-capital data has an invalid {key!r} value.")
    return value.strip()


@lru_cache(maxsize=1)
def _load_country_capitals() -> dict[str, tuple[str, str, str]]:
    data_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "knowledge"
        / "country_capitals.json"
    )
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("facts"), list):
        raise ValueError("Country-capital data must contain a facts list.")

    index: dict[str, tuple[str, str, str]] = {}
    for record in payload["facts"]:
        if not isinstance(record, dict):
            raise ValueError("Country-capital facts must be JSON objects.")
        country = _required_text(record, "country")
        country_id = _required_text(record, "country_id")
        capital = _required_text(record, "capital")
        if not _ENTITY_ID_PATTERN.fullmatch(country_id):
            raise ValueError("Country-capital data has an invalid country entity ID.")

        key = _normalize_name(country)
        if key in index:
            raise ValueError("Country-capital data contains a duplicate country.")
        index[key] = (country, capital, country_id)
    return index


def retrieve_country_capital_answer(question: str) -> str | None:
    """Return a cited answer for a recognized country-capital lookup."""
    normalized_question = unicodedata.normalize("NFKC", question).strip()
    normalized_question = normalized_question.rstrip("?.!").strip()
    country_name: str | None = None
    for pattern in _CAPITAL_QUESTION_PATTERNS:
        match = pattern.fullmatch(normalized_question)
        if match is not None:
            country_name = match.group("country").strip()
            break
    if not country_name:
        return None

    fact = _load_country_capitals().get(_normalize_name(country_name))
    if fact is None:
        return None

    country, capital, country_id = fact
    source_url = f"https://www.wikidata.org/wiki/{country_id}"
    return (
        f"The capital of {country} is {capital}.\n"
        f"Source: Wikidata ({country_id}, property P36; CC0 1.0): {source_url}"
    )
