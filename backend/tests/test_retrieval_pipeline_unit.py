from unittest.mock import Mock
from uuid import uuid4

import pytest

from backend.app.rag.chunker import DocumentChunk
from backend.app.rag.retriever import RetrievalResult
from backend.app.rag.hybrid_retriever import HybridRetriever
from backend.app.rag.reranker import (
    RerankerService,
    RerankResult,
)
from backend.app.rag.retrieval_pipeline import (
    RetrievalPipeline,
    RetrievalPipelineResult,
)


def create_candidate(
    chunk_id: str,
    rank: int,
    score: float = 0.03,
) -> RetrievalResult:
    """Create a synthetic hybrid retrieval result."""

    return RetrievalResult(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            source="test.pdf",
            page_numbers=[1],
            content=f"Content of chunk {chunk_id}",
            content_types=["text"],
        ),
        score=score,
        rank=rank,
    )


def create_evidence(
    candidate: RetrievalResult,
    rank: int,
    score: float,
) -> RerankResult:
    """Create a synthetic reranking result."""

    return RerankResult(
        chunk=candidate.chunk,
        score=score,
        rank=rank,
        retrieval_score=candidate.score,
        retrieval_rank=candidate.rank,
    )


@pytest.fixture
def hybrid():
    """Provide a mock hybrid retriever."""

    return Mock(spec=HybridRetriever)


@pytest.fixture
def reranker():
    """Provide a mock reranker."""

    return Mock(spec=RerankerService)


@pytest.fixture
def pipeline(hybrid, reranker):
    """Provide a pipeline with mocked dependencies."""

    return RetrievalPipeline(
        hybrid_retriever=hybrid,
        reranker=reranker,
        candidate_k=20,
    )


def test_retrieval_pipeline(
    pipeline,
    hybrid,
    reranker,
):
    """Verify the complete two-stage retrieval flow."""

    candidates = [
        create_candidate("A", 1),
        create_candidate("B", 2),
        create_candidate("C", 3),
    ]

    evidence = [
        create_evidence(candidates[1], 1, 0.98),
        create_evidence(candidates[0], 2, 0.85),
    ]

    hybrid.retrieve.return_value = candidates
    reranker.rerank.return_value = evidence

    document_id = uuid4()
    query = "annual leave"

    result = pipeline.retrieve(
        query=query,
        top_k=2,
        document_id=document_id,
        min_score=0.5,
    )

    assert isinstance(
        result,
        RetrievalPipelineResult,
    )

    assert result.query == query
    assert result.candidates == candidates
    assert result.evidence == evidence

    assert result.has_evidence is True
    assert result.candidate_count == 3
    assert result.evidence_count == 2

    hybrid.retrieve.assert_called_once_with(
        query=query,
        top_k=20,
        document_id=document_id,
    )

    reranker.rerank.assert_called_once_with(
        query=query,
        candidates=candidates,
        top_k=2,
        min_score=0.5,
    )


def test_timing_information(
    pipeline,
    hybrid,
    reranker,
):
    """Verify that timing information is recorded."""

    candidate = create_candidate("A", 1)

    hybrid.retrieve.return_value = [candidate]

    reranker.rerank.return_value = [
        create_evidence(candidate, 1, 0.9)
    ]

    result = pipeline.retrieve("annual leave")

    assert result.retrieval_time_ms >= 0
    assert result.reranking_time_ms >= 0
    assert result.total_time_ms >= 0

    assert result.total_time_ms >= (
        result.retrieval_time_ms
        + result.reranking_time_ms
    )


def test_no_candidates(
    pipeline,
    hybrid,
    reranker,
):
    """Skip reranking when retrieval returns no candidates."""

    hybrid.retrieve.return_value = []

    result = pipeline.retrieve("annual leave")

    assert result.candidates == []
    assert result.evidence == []
    assert result.has_evidence is False

    assert result.candidate_count == 0
    assert result.evidence_count == 0
    assert result.reranking_time_ms == 0.0

    reranker.rerank.assert_not_called()


def test_no_evidence_after_filtering(
    pipeline,
    hybrid,
    reranker,
):
    """Preserve candidates when no evidence passes filtering."""

    candidates = [
        create_candidate("A", 1),
        create_candidate("B", 2),
    ]

    hybrid.retrieve.return_value = candidates
    reranker.rerank.return_value = []

    result = pipeline.retrieve(
        query="unrelated question",
        min_score=0.5,
    )

    assert result.candidates == candidates
    assert result.evidence == []
    assert result.has_evidence is False

    assert result.candidate_count == 2
    assert result.evidence_count == 0

    reranker.rerank.assert_called_once()


def test_candidate_k_expansion(
    hybrid,
    reranker,
):
    """Expand the candidate pool for larger top_k values."""

    pipeline = RetrievalPipeline(
        hybrid_retriever=hybrid,
        reranker=reranker,
        candidate_k=2,
    )

    hybrid.retrieve.return_value = []

    pipeline.retrieve(
        query="annual leave",
        top_k=5,
    )

    hybrid.retrieve.assert_called_once_with(
        query="annual leave",
        top_k=5,
        document_id=None,
    )


def test_default_parameters(
    pipeline,
    hybrid,
    reranker,
):
    """Verify default retrieval and reranking parameters."""

    candidates = [create_candidate("A", 1)]

    hybrid.retrieve.return_value = candidates
    reranker.rerank.return_value = []

    pipeline.retrieve("annual leave")

    hybrid.retrieve.assert_called_once_with(
        query="annual leave",
        top_k=20,
        document_id=None,
    )

    reranker.rerank.assert_called_once_with(
        query="annual leave",
        candidates=candidates,
        top_k=5,
        min_score=None,
    )


@pytest.mark.parametrize("query", ["", "   ", "\n"])
def test_empty_query(
    pipeline,
    hybrid,
    reranker,
    query,
):
    """Reject empty queries before invoking dependencies."""

    with pytest.raises(
        ValueError,
        match="Query cannot be empty",
    ):
        pipeline.retrieve(query)

    hybrid.retrieve.assert_not_called()
    reranker.rerank.assert_not_called()


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_invalid_top_k(
    pipeline,
    hybrid,
    reranker,
    top_k,
):
    """Reject invalid result limits."""

    with pytest.raises(ValueError, match="top_k"):
        pipeline.retrieve(
            query="annual leave",
            top_k=top_k,
        )

    hybrid.retrieve.assert_not_called()
    reranker.rerank.assert_not_called()


@pytest.mark.parametrize(
    "min_score",
    [-0.1, 1.1, float("nan"), float("inf"), True, "0.5"],
)
def test_invalid_min_score(
    pipeline,
    hybrid,
    reranker,
    min_score,
):
    """Reject invalid thresholds before retrieval."""

    with pytest.raises(ValueError, match="min_score"):
        pipeline.retrieve(
            query="annual leave",
            min_score=min_score,
        )

    hybrid.retrieve.assert_not_called()
    reranker.rerank.assert_not_called()


@pytest.mark.parametrize(
    "candidate_k",
    [0, -1, 1.5, True],
)
def test_invalid_candidate_k(
    hybrid,
    reranker,
    candidate_k,
):
    """Reject invalid candidate pool sizes."""

    with pytest.raises(
        ValueError,
        match="candidate_k",
    ):
        RetrievalPipeline(
            hybrid_retriever=hybrid,
            reranker=reranker,
            candidate_k=candidate_k,
        )


def test_retrieval_error_propagation(
    pipeline,
    hybrid,
    reranker,
):
    """Propagate hybrid retrieval failures."""

    hybrid.retrieve.side_effect = RuntimeError(
        "Retrieval failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Retrieval failed",
    ):
        pipeline.retrieve("annual leave")

    reranker.rerank.assert_not_called()


def test_reranking_error_propagation(
    pipeline,
    hybrid,
    reranker,
):
    """Propagate reranking failures."""

    hybrid.retrieve.return_value = [
        create_candidate("A", 1)
    ]

    reranker.rerank.side_effect = RuntimeError(
        "Reranking failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Reranking failed",
    ):
        pipeline.retrieve("annual leave")