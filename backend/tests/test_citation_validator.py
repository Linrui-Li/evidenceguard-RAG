import pytest

from backend.app.rag.chunker import DocumentChunk
from backend.app.rag.reranker import RerankResult
from backend.app.rag.prompt_builder import PromptBuilder
from backend.app.rag.citation_validator import CitationValidator
from backend.app.rag.generation_types import (
    LLMOutput,
    CitationValidationError,
    REFUSAL_MESSAGE,
)


@pytest.fixture
def validator():
    """Create a citation validator."""

    return CitationValidator()


@pytest.fixture
def prompt():
    """Create a prompt containing two document evidence items."""

    evidence = [
        RerankResult(
            chunk=DocumentChunk(
                chunk_id="chunk-1",
                source="normal.pdf",
                page_numbers=[1],
                content=(
                    "Full-time employees receive 24 days "
                    "of paid annual leave per year."
                ),
                content_types=["text"],
                metadata={
                    "section_title": "Annual leave"
                },
            ),
            score=0.98,
            rank=1,
            retrieval_score=0.03,
            retrieval_rank=2,
        ),
        RerankResult(
            chunk=DocumentChunk(
                chunk_id="chunk-2",
                source="remote_work.pdf",
                page_numbers=[2],
                content=(
                    "Employees may work remotely up to "
                    "three days per week with manager approval."
                ),
                content_types=["text"],
                metadata={
                    "section_title": "Remote work"
                },
            ),
            score=0.95,
            rank=2,
            retrieval_score=0.02,
            retrieval_rank=1,
        ),
    ]

    return PromptBuilder().build(
        query="What are the employee benefits?",
        evidence=evidence,
    )


def test_valid_citation_and_source_mapping(
    validator,
    prompt,
):
    """Ensure citations resolve to the original document evidence."""

    output = LLMOutput(
        answerable=True,
        answer="Full-time employees receive 24 days of annual leave. [1]",
        citation_ids=[1],
    )

    answer, citations = validator.validate(
        output=output,
        prompt=prompt,
    )

    assert answer == output.answer
    assert len(citations) == 1

    citation = citations[0]
    original = prompt.evidence[0].result

    assert citation.citation_id == 1
    assert citation.chunk_id == original.chunk.chunk_id
    assert citation.source == "normal.pdf"
    assert citation.page_numbers == [1]
    assert citation.section_title == "Annual leave"
    assert citation.content == original.chunk.content
    assert citation.content_types == ["text"]
    assert citation.relevance_score == 0.98
    assert citation.retrieval_score == 0.03
    assert citation.retrieval_rank == 2
    assert citation.rerank_rank == 1


def test_missing_inline_citations(
    validator,
    prompt,
):
    """Ensure missing inline citations are appended safely."""

    output = LLMOutput(
        answerable=True,
        answer=(
            "Employees receive 24 days of annual leave "
            "and may work remotely up to three days per week."
        ),
        citation_ids=[1, 2],
    )

    answer, citations = validator.validate(
        output=output,
        prompt=prompt,
    )

    assert answer == f"{output.answer} [1] [2]"
    assert len(citations) == 2

    assert [c.citation_id for c in citations] == [1, 2]

    assert citations[0].source == "normal.pdf"
    assert citations[1].source == "remote_work.pdf"
    assert citations[1].page_numbers == [2]


def test_unknown_citation_is_rejected(
    validator,
    prompt,
):
    """Ensure fabricated citation IDs are rejected."""

    output = LLMOutput(
        answerable=True,
        answer="Employees receive 999 days of annual leave. [99]",
        citation_ids=[99],
    )

    with pytest.raises(
        CitationValidationError,
        match="Unknown citation IDs",
    ):
        validator.validate(
            output=output,
            prompt=prompt,
        )


def test_mismatched_inline_citations(
    validator,
    prompt,
):
    """Ensure inline citations match the declared citation IDs."""

    output = LLMOutput(
        answerable=True,
        answer="Employees receive 24 days of annual leave. [2]",
        citation_ids=[1],
    )

    with pytest.raises(
        CitationValidationError,
        match="Inline citations do not match",
    ):
        validator.validate(
            output=output,
            prompt=prompt,
        )


def test_valid_refusal(
    validator,
    prompt,
):
    """Ensure insufficient evidence produces a standard refusal."""

    output = LLMOutput(
        answerable=False,
        answer="",
        citation_ids=[],
    )

    answer, citations = validator.validate(
        output=output,
        prompt=prompt,
    )

    assert answer == REFUSAL_MESSAGE
    assert citations == []


def test_refusal_with_citations_is_rejected(
    validator,
    prompt,
):
    """Ensure contradictory refusal responses are rejected."""

    output = LLMOutput(
        answerable=False,
        answer="",
        citation_ids=[1],
    )

    with pytest.raises(
        CitationValidationError,
        match="must not contain citations",
    ):
        validator.validate(
            output=output,
            prompt=prompt,
        )