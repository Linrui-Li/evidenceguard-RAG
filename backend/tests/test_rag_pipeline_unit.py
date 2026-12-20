from unittest.mock import Mock

import pytest

from backend.app.rag.chunker import DocumentChunk
from backend.app.rag.reranker import RerankResult
from backend.app.rag.retrieval_pipeline import (
    RetrievalPipeline,
    RetrievalPipelineResult,
)
from backend.app.rag.prompt_builder import PromptBuilder
from backend.app.rag.llm_service import LLMService
from backend.app.rag.citation_validator import CitationValidator
from backend.app.rag.rag_pipeline import RAGPipeline
from backend.app.rag.generation_types import (
    AnswerStatus,
    LLMOutput,
    LLMServiceError,
    REFUSAL_MESSAGE,
    ERROR_MESSAGE,
)


QUERY = "How many days of annual leave do I get?"


@pytest.fixture
def pipeline():
    """Create a RAG pipeline with mocked retrieval and generation."""

    chunk = DocumentChunk(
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
    )

    evidence = RerankResult(
        chunk=chunk,
        score=0.98,
        rank=1,
        retrieval_score=0.03,
        retrieval_rank=1,
    )

    retrieval = Mock(spec=RetrievalPipeline)

    retrieval.retrieve.return_value = RetrievalPipelineResult(
        query=QUERY,
        candidates=[evidence],
        evidence=[evidence],
        retrieval_time_ms=10.0,
        reranking_time_ms=20.0,
        total_time_ms=30.0,
    )

    llm = Mock(spec=LLMService)
    llm.model_name = "mistral:latest"

    llm.generate.return_value = LLMOutput(
        answerable=True,
        answer=(
            "Full-time employees receive 24 days "
            "of paid annual leave per year."
        ),
        citation_ids=[1],
    )

    return RAGPipeline(
        retrieval_pipeline=retrieval,
        prompt_builder=PromptBuilder(),
        llm_service=llm,
        citation_validator=CitationValidator(),
    )


def test_successful_answer(pipeline):
    """Ensure the pipeline returns an answer with resolved citations."""

    response = pipeline.answer(QUERY)

    assert response.status == AnswerStatus.ANSWERED
    assert response.is_answered
    assert "24 days" in response.answer
    assert response.answer.endswith("[1]")

    assert len(response.citations) == 1
    assert response.citations[0].source == "normal.pdf"
    assert response.citations[0].page_numbers == [1]
    assert response.citations[0].chunk_id == "chunk-1"

    assert response.metrics.candidate_count == 1
    assert response.metrics.retrieved_evidence_count == 1
    assert response.metrics.evidence_count == 1
    assert response.metrics.citation_count == 1

    assert response.metrics.retrieval_time_ms == 10.0
    assert response.metrics.reranking_time_ms == 20.0
    assert response.metrics.total_time_ms >= 0

    assert response.error_code is None

    pipeline.retrieval_pipeline.retrieve.assert_called_once_with(
        query=QUERY,
        top_k=5,
        document_id=None,
        min_score=0.01,
    )

    pipeline.llm_service.generate.assert_called_once()


def test_no_retrieved_evidence(pipeline):
    """Ensure missing evidence prevents an unnecessary LLM call."""

    result = pipeline.retrieval_pipeline.retrieve.return_value

    result.evidence = []

    response = pipeline.answer(QUERY)

    assert response.is_refused
    assert response.answer == REFUSAL_MESSAGE
    assert response.citations == []

    assert response.metrics.candidate_count == 1
    assert response.metrics.retrieved_evidence_count == 0
    assert response.metrics.evidence_count == 0
    assert response.metrics.generation_time_ms == 0

    assert response.error_code is None

    pipeline.llm_service.generate.assert_not_called()


def test_context_budget_refusal(pipeline):
    """Ensure oversized evidence cannot bypass the prompt budget."""

    result = pipeline.retrieval_pipeline.retrieve.return_value

    result.evidence[0].chunk.content = (
        "Oversized document evidence. " * 2000
    )

    response = pipeline.answer(QUERY)

    assert response.is_refused
    assert response.answer == REFUSAL_MESSAGE

    assert response.metrics.retrieved_evidence_count == 1
    assert response.metrics.evidence_count == 0
    assert response.metrics.citation_count == 0
    assert response.metrics.generation_time_ms == 0

    assert response.citations == []
    assert response.error_code is None

    pipeline.llm_service.generate.assert_not_called()


def test_model_refusal(pipeline):
    """Ensure model refusals become standardized responses."""

    pipeline.llm_service.generate.return_value = LLMOutput(
        answerable=False,
        answer="",
        citation_ids=[],
    )

    response = pipeline.answer(QUERY)

    assert response.is_refused
    assert response.answer == REFUSAL_MESSAGE
    assert response.citations == []

    assert response.metrics.evidence_count == 1
    assert response.metrics.citation_count == 0

    assert response.error_code is None

    pipeline.llm_service.generate.assert_called_once()


def test_llm_service_failure(pipeline):
    """Ensure model failures return a safe error response."""

    pipeline.llm_service.generate.side_effect = LLMServiceError(
        "Simulated Ollama connection failure"
    )

    response = pipeline.answer(QUERY)

    assert response.has_error
    assert not response.is_refused
    assert response.answer == ERROR_MESSAGE
    assert response.error_code == "llm_service_error"
    assert response.citations == []

    assert response.metrics.evidence_count == 1
    assert response.metrics.citation_count == 0

    assert "Simulated" not in response.answer


def test_retrieval_failure(pipeline):
    """Ensure retrieval failures do not trigger answer generation."""

    pipeline.retrieval_pipeline.retrieve.side_effect = RuntimeError(
        "Simulated database connection failure"
    )

    response = pipeline.answer(QUERY)

    assert response.has_error
    assert not response.is_refused
    assert response.answer == ERROR_MESSAGE
    assert response.error_code == "retrieval_error"

    assert response.citations == []
    assert response.metrics.evidence_count == 0
    assert response.metrics.generation_time_ms == 0

    pipeline.llm_service.generate.assert_not_called()