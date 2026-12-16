from unittest.mock import Mock

import numpy as np
import pytest
from torch import nn
from sentence_transformers import CrossEncoder

from backend.app.rag.chunker import DocumentChunk
from backend.app.rag.retriever import RetrievalResult
from backend.app.rag.reranker import (
    RerankerService,
    RerankResult,
)


def create_result(
    chunk_id: str,
    rank: int,
    score: float = 0.03,
    content: str | None = None,
) -> RetrievalResult:
    """Create a synthetic retrieval candidate."""

    return RetrievalResult(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            source="test.pdf",
            page_numbers=[1],
            content=(
                content
                if content is not None
                else f"Content of chunk {chunk_id}"
            ),
            content_types=["text"],
            metadata={
                "section_title": "Test Section"
            },
        ),
        score=score,
        rank=rank,
    )


@pytest.fixture
def mock_model():
    """Provide a mock cross-encoder model."""

    return Mock(spec=CrossEncoder)


@pytest.fixture
def reranker(mock_model):
    """Provide a reranker without loading real model weights."""

    return RerankerService(model=mock_model)


def test_reranking(reranker, mock_model):
    """Verify relevance-based reranking."""

    candidates = [
        create_result("A", 1, 0.032),
        create_result("B", 2, 0.031),
        create_result("C", 3, 0.030),
    ]

    mock_model.predict.return_value = np.array([
        0.2,
        0.95,
        0.6,
    ])

    results = reranker.rerank(
        query="annual leave",
        candidates=candidates,
        top_k=3,
    )

    assert [
        result.chunk.chunk_id
        for result in results
    ] == ["B", "C", "A"]

    assert [
        result.rank
        for result in results
    ] == [1, 2, 3]

    assert [
        result.score
        for result in results
    ] == pytest.approx([0.95, 0.6, 0.2])

    assert all(
        isinstance(result, RerankResult)
        for result in results
    )


def test_preserve_retrieval_information(
    reranker,
    mock_model,
):
    """Preserve original retrieval scores and metadata."""

    candidate = create_result(
        chunk_id="A",
        rank=3,
        score=0.031,
    )

    mock_model.predict.return_value = np.array([0.98])

    results = reranker.rerank(
        query="annual leave",
        candidates=[candidate],
    )

    result = results[0]

    assert result.rank == 1
    assert result.score == pytest.approx(0.98)

    assert result.retrieval_rank == 3
    assert result.retrieval_score == pytest.approx(0.031)

    assert result.chunk is candidate.chunk
    assert result.chunk.source == "test.pdf"
    assert result.chunk.page_numbers == [1]

    assert result.chunk.metadata == {
        "section_title": "Test Section"
    }

    # Ensure the original candidate is not modified.
    assert candidate.rank == 3
    assert candidate.score == pytest.approx(0.031)

    assert isinstance(result, RetrievalResult)


def test_model_predict_arguments(
    reranker,
    mock_model,
):
    """Verify model inputs and inference configuration."""

    candidates = [
        create_result("A", 1),
        create_result("B", 2),
    ]

    mock_model.predict.return_value = np.array([
        0.9,
        0.1,
    ])

    reranker.rerank(
        query="annual leave",
        candidates=candidates,
    )

    mock_model.predict.assert_called_once_with(
        [
            ("annual leave", "Content of chunk A"),
            ("annual leave", "Content of chunk B"),
        ],
        batch_size=4,
        show_progress_bar=False,
        activation_fn=reranker.activation,
        convert_to_numpy=True,
    )

    assert isinstance(
        reranker.activation,
        nn.Sigmoid,
    )


def test_top_k_limit(reranker, mock_model):
    """Return only the requested number of results."""

    candidates = [
        create_result("A", 1),
        create_result("B", 2),
        create_result("C", 3),
    ]

    mock_model.predict.return_value = np.array([
        0.3,
        0.9,
        0.7,
    ])

    results = reranker.rerank(
        query="annual leave",
        candidates=candidates,
        top_k=2,
    )

    assert len(results) == 2

    assert [
        result.chunk.chunk_id
        for result in results
    ] == ["B", "C"]


def test_top_k_larger_than_candidates(
    reranker,
    mock_model,
):
    """Return available results without padding."""

    mock_model.predict.return_value = np.array([0.9])

    results = reranker.rerank(
        query="annual leave",
        candidates=[create_result("A", 1)],
        top_k=10,
    )

    assert len(results) == 1


def test_minimum_score(reranker, mock_model):
    """Filter candidates below the relevance threshold."""

    candidates = [
        create_result("A", 1),
        create_result("B", 2),
        create_result("C", 3),
    ]

    mock_model.predict.return_value = np.array([
        0.1,
        0.95,
        0.5,
    ])

    results = reranker.rerank(
        query="annual leave",
        candidates=candidates,
        min_score=0.5,
    )

    assert [
        result.chunk.chunk_id
        for result in results
    ] == ["B", "C"]

    assert all(
        result.score >= 0.5
        for result in results
    )


def test_all_candidates_filtered(
    reranker,
    mock_model,
):
    """Return no evidence when all scores are too low."""

    mock_model.predict.return_value = np.array([
        0.01,
        0.02,
    ])

    results = reranker.rerank(
        query="annual leave",
        candidates=[
            create_result("A", 1),
            create_result("B", 2),
        ],
        min_score=0.5,
    )

    assert results == []


def test_empty_candidates(reranker, mock_model):
    """Skip model inference when no candidates exist."""

    results = reranker.rerank(
        query="annual leave",
        candidates=[],
    )

    assert results == []

    mock_model.predict.assert_not_called()


def test_duplicate_candidates(reranker, mock_model):
    """Score each unique chunk only once."""

    candidates = [
        create_result("A", 1),
        create_result("A", 2),
        create_result("B", 3),
    ]

    mock_model.predict.return_value = np.array([
        0.9,
        0.8,
    ])

    results = reranker.rerank(
        query="annual leave",
        candidates=candidates,
    )

    assert len(results) == 2

    assert [
        result.chunk.chunk_id
        for result in results
    ] == ["A", "B"]

    assert results[0].retrieval_rank == 1

    pairs = mock_model.predict.call_args.args[0]

    assert len(pairs) == 2


def test_deterministic_tie_breaking(
    reranker,
    mock_model,
):
    """Resolve equal scores using original rank and chunk ID."""

    candidates = [
        create_result("C", 2),
        create_result("B", 1),
        create_result("A", 1),
    ]

    mock_model.predict.return_value = np.array([
        0.8,
        0.8,
        0.8,
    ])

    results = reranker.rerank(
        query="annual leave",
        candidates=candidates,
    )

    assert [
        result.chunk.chunk_id
        for result in results
    ] == ["A", "B", "C"]


@pytest.mark.parametrize("query", ["", "   ", "\n"])
def test_empty_query(reranker, mock_model, query):
    """Reject empty queries before inference."""

    with pytest.raises(
        ValueError,
        match="Query cannot be empty",
    ):
        reranker.rerank(
            query=query,
            candidates=[],
        )

    mock_model.predict.assert_not_called()


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_invalid_top_k(reranker, top_k):
    """Reject invalid result limits."""

    with pytest.raises(ValueError, match="top_k"):
        reranker.rerank(
            query="annual leave",
            candidates=[],
            top_k=top_k,
        )


@pytest.mark.parametrize(
    "min_score",
    [-0.1, 1.1, float("nan"), float("inf"), True, "0.5"],
)
def test_invalid_min_score(reranker, min_score):
    """Reject invalid relevance thresholds."""

    with pytest.raises(ValueError, match="min_score"):
        reranker.rerank(
            query="annual leave",
            candidates=[],
            min_score=min_score,
        )


@pytest.mark.parametrize(
    "parameter",
    ["max_length", "batch_size"],
)
@pytest.mark.parametrize(
    "value",
    [0, -1, 1.5, True],
)
def test_invalid_configuration(
    mock_model,
    parameter,
    value,
):
    """Reject invalid inference configuration."""

    with pytest.raises(ValueError, match=parameter):
        RerankerService(
            model=mock_model,
            **{parameter: value},
        )


def test_empty_model_name(mock_model):
    """Reject an empty model name."""

    with pytest.raises(
        ValueError,
        match="Model name cannot be empty",
    ):
        RerankerService(
            model_name=" ",
            model=mock_model,
        )


def test_empty_chunk_content(reranker, mock_model):
    """Reject empty candidate content."""

    candidate = create_result(
        chunk_id="A",
        rank=1,
        content=" ",
    )

    with pytest.raises(
        ValueError,
        match="Candidate chunk content cannot be empty",
    ):
        reranker.rerank(
            query="annual leave",
            candidates=[candidate],
        )

    mock_model.predict.assert_not_called()


@pytest.mark.parametrize(
    "scores",
    [
        np.array([]),
        np.array([0.1, 0.2]),
        np.array([[0.9]]),
    ],
)
def test_invalid_score_dimensions(
    reranker,
    mock_model,
    scores,
):
    """Reject unexpected model output shapes."""

    mock_model.predict.return_value = scores

    with pytest.raises(
        ValueError,
        match="Unexpected reranker score dimensions",
    ):
        reranker.rerank(
            query="annual leave",
            candidates=[create_result("A", 1)],
        )


@pytest.mark.parametrize(
    "score",
    [float("nan"), float("inf"), float("-inf")],
)
def test_non_finite_scores(
    reranker,
    mock_model,
    score,
):
    """Reject non-finite model scores."""

    mock_model.predict.return_value = np.array([score])

    with pytest.raises(
        ValueError,
        match="Reranker scores must be finite",
    ):
        reranker.rerank(
            query="annual leave",
            candidates=[create_result("A", 1)],
        )


@pytest.mark.parametrize("score", [-0.1, 1.1])
def test_out_of_range_scores(
    reranker,
    mock_model,
    score,
):
    """Reject scores outside the normalized range."""

    mock_model.predict.return_value = np.array([score])

    with pytest.raises(
        ValueError,
        match="Reranker scores must be between 0 and 1",
    ):
        reranker.rerank(
            query="annual leave",
            candidates=[create_result("A", 1)],
        )


def test_model_error_propagation(
    reranker,
    mock_model,
):
    """Propagate inference failures to the caller."""

    mock_model.predict.side_effect = RuntimeError(
        "Model inference failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Model inference failed",
    ):
        reranker.rerank(
            query="annual leave",
            candidates=[create_result("A", 1)],
        )