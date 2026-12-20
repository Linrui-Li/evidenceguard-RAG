import json
from dataclasses import asdict

import pytest

from backend.app.rag.chunker import DocumentChunk
from backend.app.rag.reranker import RerankResult
from backend.app.rag.generation_types import (
    AnswerStatus,
    Citation,
    CitationValidationError,
    ERROR_MESSAGE,
    EvidenceItem,
    GenerationError,
    GenerationMetrics,
    LLMOutput,
    LLMServiceError,
    OutputValidationError,
    PromptPackage,
    RAGResponse,
    REFUSAL_MESSAGE,
)


@pytest.fixture
def evidence_item():
    """Create a reusable evidence item."""

    chunk = DocumentChunk(
        chunk_id="chunk-1",
        source="normal.pdf",
        page_numbers=[1],
        content="Employees receive 24 days of annual leave.",
        content_types=["text"],
        metadata={
            "section_title": "Annual leave"
        },
    )

    result = RerankResult(
        chunk=chunk,
        score=0.98,
        rank=1,
        retrieval_score=0.03,
        retrieval_rank=2,
    )

    return EvidenceItem(
        citation_id=1,
        result=result,
    )


@pytest.fixture
def citation():
    """Create a reusable citation."""

    return Citation(
        citation_id=1,
        chunk_id="chunk-1",
        source="normal.pdf",
        page_numbers=[1],
        section_title="Annual leave",
        content="Employees receive 24 days of annual leave.",
        content_types=["text"],
        relevance_score=0.98,
        retrieval_score=0.03,
        retrieval_rank=2,
        rerank_rank=1,
    )


@pytest.mark.parametrize(
    "status, expected",
    [
        (AnswerStatus.ANSWERED, "answered"),
        (
            AnswerStatus.INSUFFICIENT_EVIDENCE,
            "insufficient_evidence",
        ),
        (AnswerStatus.ERROR, "error"),
    ],
)
def test_answer_status_values(status, expected):
    """Ensure response status values remain stable."""

    assert status.value == expected
    assert str(status) == expected


@pytest.mark.parametrize(
    "error_class",
    [
        LLMServiceError,
        OutputValidationError,
        CitationValidationError,
    ],
)
def test_generation_error_inheritance(error_class):
    """Ensure generation exceptions share a common base."""

    error = error_class("Test error")

    assert isinstance(error, GenerationError)
    assert isinstance(error, Exception)
    assert str(error) == "Test error"


def test_evidence_item(evidence_item):
    """Ensure evidence preserves its original retrieval result."""

    assert evidence_item.citation_id == 1
    assert evidence_item.result.chunk.chunk_id == "chunk-1"
    assert evidence_item.result.score == 0.98
    assert evidence_item.result.rank == 1
    assert evidence_item.result.retrieval_rank == 2


def test_empty_prompt_package():
    """Ensure an empty prompt reports no evidence."""

    package = PromptPackage(
        system_prompt="System instructions",
        user_prompt="User question",
    )

    assert package.evidence == []
    assert package.evidence_count == 0
    assert not package.has_evidence


def test_prompt_package_with_evidence(evidence_item):
    """Ensure prompt evidence properties are calculated correctly."""

    package = PromptPackage(
        system_prompt="System instructions",
        user_prompt="User question",
        evidence=[evidence_item],
    )

    assert package.evidence_count == 1
    assert package.has_evidence
    assert package.evidence[0] is evidence_item


def test_prompt_package_default_list_is_independent(evidence_item):
    """Ensure prompt instances do not share evidence lists."""

    first = PromptPackage("System", "Question")
    second = PromptPackage("System", "Question")

    first.evidence.append(evidence_item)

    assert first.evidence_count == 1
    assert second.evidence_count == 0
    assert first.evidence is not second.evidence


def test_llm_output_answerable():
    """Ensure an answerable output preserves its fields."""

    output = LLMOutput(
        answerable=True,
        answer="24 days. [1]",
        citation_ids=[1],
    )

    assert output.answerable is True
    assert output.answer == "24 days. [1]"
    assert output.citation_ids == [1]


def test_llm_output_refusal():
    """Ensure a refusal can contain an empty answer."""

    output = LLMOutput(
        answerable=False,
        answer="",
    )

    assert output.answerable is False
    assert output.answer == ""
    assert output.citation_ids == []


def test_llm_output_default_list_is_independent():
    """Ensure LLM outputs do not share citation ID lists."""

    first = LLMOutput(False, "")
    second = LLMOutput(False, "")

    first.citation_ids.append(1)

    assert first.citation_ids == [1]
    assert second.citation_ids == []
    assert first.citation_ids is not second.citation_ids


def test_citation_metadata(citation):
    """Ensure citation metadata is preserved."""

    assert citation.citation_id == 1
    assert citation.chunk_id == "chunk-1"
    assert citation.source == "normal.pdf"
    assert citation.page_numbers == [1]
    assert citation.section_title == "Annual leave"
    assert citation.content_types == ["text"]
    assert citation.relevance_score == 0.98
    assert citation.retrieval_score == 0.03
    assert citation.retrieval_rank == 2
    assert citation.rerank_rank == 1


def test_generation_metrics_defaults():
    """Ensure all metrics initially contain zero values."""

    metrics = GenerationMetrics()

    values = asdict(metrics)

    assert len(values) == 10
    assert all(value == 0 for value in values.values())


def test_generation_metrics_custom_values():
    """Ensure metrics preserve supplied measurements."""

    metrics = GenerationMetrics(
        candidate_count=20,
        retrieved_evidence_count=5,
        evidence_count=3,
        citation_count=2,
        retrieval_time_ms=100.0,
        reranking_time_ms=500.0,
        prompt_building_time_ms=2.0,
        generation_time_ms=8000.0,
        validation_time_ms=1.0,
        total_time_ms=8605.0,
    )

    assert metrics.candidate_count == 20
    assert metrics.retrieved_evidence_count == 5
    assert metrics.evidence_count == 3
    assert metrics.citation_count == 2
    assert metrics.generation_time_ms == 8000.0
    assert metrics.total_time_ms == 8605.0


@pytest.mark.parametrize(
    "status, answered, refused, error",
    [
        (
            AnswerStatus.ANSWERED,
            True,
            False,
            False,
        ),
        (
            AnswerStatus.INSUFFICIENT_EVIDENCE,
            False,
            True,
            False,
        ),
        (
            AnswerStatus.ERROR,
            False,
            False,
            True,
        ),
    ],
)
def test_rag_response_status_properties(
    status,
    answered,
    refused,
    error,
):
    """Ensure response status properties are mutually exclusive."""

    response = RAGResponse(
        query="Test question",
        status=status,
        answer="Test answer",
        model="mistral:latest",
    )

    assert response.is_answered is answered
    assert response.is_refused is refused
    assert response.has_error is error


def test_rag_response_with_citations(citation):
    """Ensure a response exposes its resolved citations."""

    response = RAGResponse(
        query="How many days of annual leave?",
        status=AnswerStatus.ANSWERED,
        answer="24 days. [1]",
        model="mistral:latest",
        citations=[citation],
    )

    assert response.has_citations
    assert len(response.citations) == 1
    assert response.citations[0].source == "normal.pdf"


def test_rag_response_default_values():
    """Ensure optional response fields have safe defaults."""

    response = RAGResponse(
        query="Test question",
        status=AnswerStatus.INSUFFICIENT_EVIDENCE,
        answer=REFUSAL_MESSAGE,
        model="mistral:latest",
    )

    assert response.citations == []
    assert not response.has_citations
    assert response.error_code is None
    assert isinstance(response.metrics, GenerationMetrics)
    assert response.metrics.total_time_ms == 0.0


def test_rag_response_default_objects_are_independent(citation):
    """Ensure responses do not share mutable default objects."""

    first = RAGResponse(
        query="First question",
        status=AnswerStatus.ANSWERED,
        answer="First answer",
        model="mistral:latest",
    )

    second = RAGResponse(
        query="Second question",
        status=AnswerStatus.ANSWERED,
        answer="Second answer",
        model="mistral:latest",
    )

    first.citations.append(citation)
    first.metrics.candidate_count = 10

    assert second.citations == []
    assert second.metrics.candidate_count == 0

    assert first.citations is not second.citations
    assert first.metrics is not second.metrics


def test_rag_response_error_code():
    """Ensure error responses preserve stable error codes."""

    response = RAGResponse(
        query="Test question",
        status=AnswerStatus.ERROR,
        answer=ERROR_MESSAGE,
        model="mistral:latest",
        error_code="llm_service_error",
    )

    assert response.has_error
    assert response.error_code == "llm_service_error"
    assert not response.has_citations


def test_rag_response_json_serialization(citation):
    """Ensure nested response data can be serialized as JSON."""

    response = RAGResponse(
        query="How many days of annual leave?",
        status=AnswerStatus.ANSWERED,
        answer="24 days. [1]",
        model="mistral:latest",
        citations=[citation],
        metrics=GenerationMetrics(
            candidate_count=5,
            retrieved_evidence_count=2,
            evidence_count=2,
            citation_count=1,
        ),
    )

    serialized = json.dumps(asdict(response))
    restored = json.loads(serialized)

    assert restored["status"] == "answered"
    assert restored["answer"] == "24 days. [1]"
    assert restored["model"] == "mistral:latest"
    assert restored["citations"][0]["citation_id"] == 1
    assert restored["citations"][0]["source"] == "normal.pdf"
    assert restored["citations"][0]["page_numbers"] == [1]
    assert restored["metrics"]["candidate_count"] == 5
    assert restored["metrics"]["citation_count"] == 1
    assert restored["error_code"] is None


def test_standard_response_messages():
    """Ensure refusal and error messages remain distinct."""

    assert isinstance(REFUSAL_MESSAGE, str)
    assert isinstance(ERROR_MESSAGE, str)
    assert REFUSAL_MESSAGE.strip()
    assert ERROR_MESSAGE.strip()
    assert REFUSAL_MESSAGE != ERROR_MESSAGE