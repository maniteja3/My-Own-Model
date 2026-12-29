from __future__ import annotations

import pytest

from api.fact_retrieval import retrieve_country_capital_answer


@pytest.mark.parametrize(
    "question",
    [
        "What is the capital of India?",
        "capital city of INDIA",
        "What's India's capital?",
        "India capital",
    ],
)
def test_country_capital_variants_return_a_cited_fact(question: str) -> None:
    answer = retrieve_country_capital_answer(question)

    assert answer is not None
    assert "The capital of India is New Delhi." in answer
    assert "Wikidata (Q668, property P36; CC0 1.0)" in answer
    assert "https://www.wikidata.org/wiki/Q668" in answer


@pytest.mark.parametrize(
    "question",
    [
        "What is the capital of Atlantis?",
        "What is the capital of South Africa?",
        "Explain how a Transformer works.",
    ],
)
def test_unknown_or_ambiguous_questions_are_not_presented_as_facts(
    question: str,
) -> None:
    assert retrieve_country_capital_answer(question) is None
