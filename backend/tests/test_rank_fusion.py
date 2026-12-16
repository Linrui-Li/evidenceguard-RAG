import pytest

from backend.app.rag.chunker import DocumentChunk
from backend.app.rag.retriever import RetrievalResult
from backend.app.rag.rank_fusion import ReciprocalRankFusion


def create_result(
    chunk_id: str,
    rank: int,
    score: float = 0.5,
) -> RetrievalResult:
    """Create a synthetic retrieval result."""

    chunk = DocumentChunk(
        chunk_id=chunk_id,
        source="test.pdf",
        page_numbers=[1],
        content=f"Content of chunk {chunk_id}",
        content_types=["text"],
    )

    return RetrievalResult(
        chunk=chunk,
        score=score,
        rank=rank,
    )


def test_rank_fusion():
    fusion = ReciprocalRankFusion(k=60)

    dense_results = [
        create_result("B", 1, 0.86),
        create_result("A", 2, 0.84),
        create_result("C", 3, 0.71),
    ]

    keyword_results = [
        create_result("A", 1, 0.35),
        create_result("C", 2, 0.12),
    ]

    results = fusion.fuse(
        [dense_results, keyword_results],
        top_k=3,
    )

    assert [
        result.chunk.chunk_id
        for result in results
    ] == ["A", "C", "B"]

    assert results[0].score == pytest.approx(
        1 / 62 + 1 / 61
    )

    assert results[1].score == pytest.approx(
        1 / 63 + 1 / 62
    )

    assert results[2].score == pytest.approx(
        1 / 61
    )

    assert [result.rank for result in results] == [1, 2, 3]


def test_empty_ranked_lists():
    fusion = ReciprocalRankFusion()

    assert fusion.fuse([]) == []
    assert fusion.fuse([[], []]) == []


def test_single_ranked_list():
    fusion = ReciprocalRankFusion()

    results = fusion.fuse([
        [create_result("A", 1)],
        [],
    ])

    assert len(results) == 1
    assert results[0].chunk.chunk_id == "A"
    assert results[0].score == pytest.approx(1 / 61)


def test_duplicate_chunks():
    fusion = ReciprocalRankFusion()

    results = fusion.fuse([
        [
            create_result("A", 1),
            create_result("A", 2),
        ],
        [
            create_result("A", 1),
        ],
    ])

    assert len(results) == 1
    assert results[0].score == pytest.approx(2 / 61)


def test_top_k_limit():
    fusion = ReciprocalRankFusion()

    results = fusion.fuse(
        [
            [
                create_result("A", 1),
                create_result("B", 2),
                create_result("C", 3),
            ]
        ],
        top_k=2,
    )

    assert len(results) == 2

    assert [
        result.chunk.chunk_id
        for result in results
    ] == ["A", "B"]


def test_deterministic_tie_breaking():
    fusion = ReciprocalRankFusion()

    results = fusion.fuse([
        [create_result("B", 1)],
        [create_result("A", 1)],
    ])

    assert results[0].score == results[1].score

    assert [
        result.chunk.chunk_id
        for result in results
    ] == ["A", "B"]


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_rrf_k(k):
    with pytest.raises(ValueError):
        ReciprocalRankFusion(k=k)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_invalid_top_k(top_k):
    fusion = ReciprocalRankFusion()

    with pytest.raises(ValueError):
        fusion.fuse([], top_k=top_k)