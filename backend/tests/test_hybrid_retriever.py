from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

from backend.app.database.connection import SessionLocal
from backend.app.database.repository import (
    DocumentRepository,
    ChunkRepository,
)
from backend.app.rag.document_processor import DocumentProcessor
from backend.app.rag.chunker import (
    DocumentChunk,
    StructureAwareChunker,
)
from backend.app.rag.embedding import EmbeddingService
from backend.app.rag.database_retriever import DatabaseRetriever
from backend.app.rag.keyword_retriever import KeywordRetriever
from backend.app.rag.hybrid_retriever import HybridRetriever
from backend.app.rag.retriever import RetrievalResult


def create_result(
    chunk_id: str,
    rank: int,
    score: float = 0.5,
) -> RetrievalResult:
    """Create a synthetic retrieval result."""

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


def test_hybrid_rank_fusion():
    """Verify coordination and fusion of both retrievers."""

    dense = Mock(spec=DatabaseRetriever)
    keyword = Mock(spec=KeywordRetriever)

    dense.retrieve.return_value = [
        create_result("B", 1, 0.86),
        create_result("A", 2, 0.84),
    ]

    keyword.retrieve.return_value = [
        create_result("A", 1, 0.35),
    ]

    retriever = HybridRetriever(
        dense_retriever=dense,
        keyword_retriever=keyword,
        candidate_k=20,
        rrf_k=60,
    )

    document_id = uuid4()
    query = "annual leave"

    results = retriever.retrieve(
        query=query,
        top_k=2,
        document_id=document_id,
    )

    assert [
        result.chunk.chunk_id
        for result in results
    ] == ["A", "B"]

    assert results[0].score == pytest.approx(
        1 / 62 + 1 / 61
    )

    assert [result.rank for result in results] == [1, 2]

    dense.retrieve.assert_called_once_with(
        query=query,
        top_k=20,
        document_id=document_id,
    )

    keyword.retrieve.assert_called_once_with(
        query=query,
        top_k=20,
        document_id=document_id,
    )


@pytest.mark.parametrize(
    "dense_ids, keyword_ids, expected_ids",
    [
        (["A"], [], ["A"]),
        ([], ["B"], ["B"]),
        ([], [], []),
    ],
)
def test_empty_retrieval_branches(
    dense_ids,
    keyword_ids,
    expected_ids,
):
    """Handle empty results from either retrieval branch."""

    dense = Mock(spec=DatabaseRetriever)
    keyword = Mock(spec=KeywordRetriever)

    dense.retrieve.return_value = [
        create_result(chunk_id, rank)
        for rank, chunk_id in enumerate(dense_ids, start=1)
    ]

    keyword.retrieve.return_value = [
        create_result(chunk_id, rank)
        for rank, chunk_id in enumerate(keyword_ids, start=1)
    ]

    retriever = HybridRetriever(dense, keyword)

    results = retriever.retrieve("annual leave")

    assert [
        result.chunk.chunk_id
        for result in results
    ] == expected_ids


def test_candidate_k_expansion():
    """Expand the candidate pool when top_k is larger."""

    dense = Mock(spec=DatabaseRetriever)
    keyword = Mock(spec=KeywordRetriever)

    dense.retrieve.return_value = []
    keyword.retrieve.return_value = []

    retriever = HybridRetriever(
        dense,
        keyword,
        candidate_k=2,
    )

    retriever.retrieve(
        query="annual leave",
        top_k=5,
    )

    dense.retrieve.assert_called_once_with(
        query="annual leave",
        top_k=5,
        document_id=None,
    )

    keyword.retrieve.assert_called_once_with(
        query="annual leave",
        top_k=5,
        document_id=None,
    )


@pytest.mark.parametrize("query", ["", "   ", "\n"])
def test_empty_query(query):
    """Reject empty queries before invoking either retriever."""

    dense = Mock(spec=DatabaseRetriever)
    keyword = Mock(spec=KeywordRetriever)

    retriever = HybridRetriever(dense, keyword)

    with pytest.raises(ValueError, match="Query cannot be empty"):
        retriever.retrieve(query)

    dense.retrieve.assert_not_called()
    keyword.retrieve.assert_not_called()


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_invalid_top_k(top_k):
    """Reject invalid result limits."""

    retriever = HybridRetriever(
        Mock(spec=DatabaseRetriever),
        Mock(spec=KeywordRetriever),
    )

    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve(
            query="annual leave",
            top_k=top_k,
        )


@pytest.mark.parametrize("candidate_k", [0, -1, 1.5, True])
def test_invalid_candidate_k(candidate_k):
    """Reject invalid candidate pool sizes."""

    with pytest.raises(ValueError, match="candidate_k"):
        HybridRetriever(
            Mock(spec=DatabaseRetriever),
            Mock(spec=KeywordRetriever),
            candidate_k=candidate_k,
        )


def test_retrieval_error_propagation():
    """Do not silently ignore retrieval failures."""

    dense = Mock(spec=DatabaseRetriever)
    keyword = Mock(spec=KeywordRetriever)

    dense.retrieve.side_effect = RuntimeError(
        "Dense retrieval failed"
    )

    retriever = HybridRetriever(dense, keyword)

    with pytest.raises(
        RuntimeError,
        match="Dense retrieval failed",
    ):
        retriever.retrieve("annual leave")

    keyword.retrieve.assert_not_called()


def test_hybrid_retrieval_pipeline():
    """Verify hybrid retrieval using a real PDF document."""

    project_root = Path(__file__).resolve().parents[2]
    file_path = project_root / "sample_documents" / "normal.pdf"

    processor = DocumentProcessor()
    chunker = StructureAwareChunker()
    embedding_service = EmbeddingService()

    elements = processor.process(file_path)
    chunks = chunker.chunk(elements)

    assert len(chunks) > 0

    embeddings = embedding_service.encode_chunks(chunks)

    with SessionLocal() as session:
        document_repository = DocumentRepository(session)
        chunk_repository = ChunkRepository(session)

        document = document_repository.create_document(
            filename=file_path.name,
            file_path=str(file_path),
            status="processing",
        )

        chunk_repository.save_chunks(
            document_id=document.id,
            chunks=chunks,
            embeddings=embeddings,
        )

        document_repository.update_status(
            document.id,
            "completed",
        )

        dense_retriever = DatabaseRetriever(
            embedding_service=embedding_service,
            chunk_repository=chunk_repository,
        )

        keyword_retriever = KeywordRetriever(
            chunk_repository=chunk_repository,
        )

        hybrid_retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            keyword_retriever=keyword_retriever,
            candidate_k=20,
            rrf_k=60,
        )

        query = "How many days of annual leave do I get?"

        dense_results = dense_retriever.retrieve(
            query=query,
            top_k=20,
            document_id=document.id,
        )

        keyword_results = keyword_retriever.retrieve(
            query=query,
            top_k=20,
            document_id=document.id,
        )

        hybrid_results = hybrid_retriever.retrieve(
            query=query,
            top_k=3,
            document_id=document.id,
        )

        assert len(dense_results) > 0
        assert len(keyword_results) > 0
        assert len(hybrid_results) == min(3, len(chunks))

        assert "24 days" in hybrid_results[0].chunk.content
        assert hybrid_results[0].chunk.source == "normal.pdf"
        assert 1 in hybrid_results[0].chunk.page_numbers

        chunk_ids = [
            result.chunk.chunk_id
            for result in hybrid_results
        ]

        assert len(chunk_ids) == len(set(chunk_ids))

        original_ids = {
            chunk.chunk_id for chunk in chunks
        }

        assert set(chunk_ids).issubset(original_ids)

        scores = [
            result.score
            for result in hybrid_results
        ]

        assert scores == sorted(scores, reverse=True)

        assert [
            result.rank
            for result in hybrid_results
        ] == list(range(1, len(hybrid_results) + 1))

        print(f"\nQuery: {query}")

        for name, results in [
            ("Dense Search", dense_results),
            ("Keyword Search", keyword_results),
            ("Hybrid Search", hybrid_results),
        ]:
            print(f"\n{'=' * 60}")
            print(name)
            print("=" * 60)

            for result in results:
                print(f"Rank: {result.rank}")
                print(f"Score: {result.score:.6f}")
                print(f"Source: {result.chunk.source}")
                print(f"Pages: {result.chunk.page_numbers}")
                print(f"Content: {result.chunk.content}")
                print("-" * 60)

        print("\nPASSED: Hybrid retrieval pipeline")