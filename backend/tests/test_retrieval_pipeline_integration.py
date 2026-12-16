from pathlib import Path
from uuid import uuid4

import pytest

from backend.app.database.connection import SessionLocal
from backend.app.database.repository import (
    DocumentRepository,
    ChunkRepository,
)
from backend.app.rag.document_processor import DocumentProcessor
from backend.app.rag.chunker import StructureAwareChunker
from backend.app.rag.embedding import EmbeddingService
from backend.app.rag.database_retriever import DatabaseRetriever
from backend.app.rag.keyword_retriever import KeywordRetriever
from backend.app.rag.hybrid_retriever import HybridRetriever
from backend.app.rag.reranker import RerankerService
from backend.app.rag.retrieval_pipeline import (
    RetrievalPipeline,
    RetrievalPipelineResult,
)


TEST_MIN_SCORE = 0.5


@pytest.fixture(scope="module")
def prepared_pipeline():
    """Prepare a real document and shared retrieval models."""

    project_root = Path(__file__).resolve().parents[2]

    file_path = (
        project_root
        / "sample_documents"
        / "normal.pdf"
    )

    assert file_path.is_file()

    processor = DocumentProcessor()

    chunker = StructureAwareChunker(
        max_chunk_size=1000,
        chunk_overlap=150,
    )

    embedding_service = EmbeddingService(
        device="cpu",
    )

    reranker = RerankerService(
        device="cpu",
        max_length=1024,
        batch_size=4,
    )

    # Parse and chunk the document.
    elements = processor.process(file_path)
    chunks = chunker.chunk(elements)

    assert len(elements) > 0
    assert len(chunks) > 0

    # Generate document embeddings once.
    embeddings = embedding_service.encode_chunks(chunks)

    assert embeddings.shape == (
        len(chunks),
        embedding_service.embedding_dimension,
    )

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

        pipeline = RetrievalPipeline(
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
            candidate_k=20,
        )

        print("\nIntegration test environment prepared.")
        print(f"Document: {file_path.name}")
        print(f"Elements: {len(elements)}")
        print(f"Chunks: {len(chunks)}")
        print(f"Embedding shape: {embeddings.shape}")

        try:
            yield pipeline, document.id, chunks
        finally:
            session.rollback()


def display_results(
    result: RetrievalPipelineResult,
) -> None:
    """Display retrieval and reranking diagnostics."""

    print(f"\n{'=' * 70}")
    print(f"Query: {result.query}")
    print(f"Candidates: {result.candidate_count}")
    print(f"Selected evidence: {result.evidence_count}")

    print(
        f"Retrieval time: "
        f"{result.retrieval_time_ms:.2f} ms"
    )

    print(
        f"Reranking time: "
        f"{result.reranking_time_ms:.2f} ms"
    )

    print(
        f"Total time: "
        f"{result.total_time_ms:.2f} ms"
    )

    print("\nHybrid retrieval candidates:")

    for candidate in result.candidates:
        print(
            f"Rank {candidate.rank} | "
            f"RRF score: {candidate.score:.6f} | "
            f"Pages: {candidate.chunk.page_numbers}"
        )

        print(
            candidate.chunk.content[:150]
        )

    print("\nReranked evidence:")

    for evidence in result.evidence:
        print("-" * 70)

        print(
            f"Original rank: {evidence.retrieval_rank}"
        )

        print(
            f"Original score: "
            f"{evidence.retrieval_score:.6f}"
        )

        print(f"Final rank: {evidence.rank}")
        print(f"Reranker score: {evidence.score:.6f}")
        print(f"Source: {evidence.chunk.source}")
        print(f"Pages: {evidence.chunk.page_numbers}")
        print(f"Content: {evidence.chunk.content}")

    if not result.has_evidence:
        print("No evidence passed the relevance threshold.")

    print("=" * 70)


@pytest.mark.parametrize(
    "query, expected_content, expected_page",
    [
        (
            "How many days of annual leave do I get?",
            "24 days",
            1,
        ),
        (
            "How many days per week can employees work remotely?",
            "three days",
            1,
        ),
        (
            "What is the minimum password length?",
            "14 characters",
            2,
        ),
        (
            "What is the annual professional development allowance?",
            "1,200",
            2,
        ),
    ],
)
def test_answerable_queries(
    prepared_pipeline,
    query,
    expected_content,
    expected_page,
):
    """Verify retrieval of relevant evidence for answerable queries."""

    pipeline, document_id, chunks = prepared_pipeline

    result = pipeline.retrieve(
        query=query,
        top_k=5,
        document_id=document_id,
        min_score=TEST_MIN_SCORE,
    )

    display_results(result)

    assert isinstance(
        result,
        RetrievalPipelineResult,
    )

    assert result.query == query
    assert result.has_evidence is True
    assert result.candidate_count > 0
    assert 1 <= result.evidence_count <= 5

    best_evidence = result.evidence[0]

    assert expected_content.lower() in (
        best_evidence.chunk.content.lower()
    )

    assert best_evidence.chunk.source == "normal.pdf"

    assert expected_page in (
        best_evidence.chunk.page_numbers
    )

    assert best_evidence.rank == 1

    assert all(
        evidence.score >= TEST_MIN_SCORE
        for evidence in result.evidence
    )

    # Verify evidence originates from the selected document.
    original_ids = {
        chunk.chunk_id for chunk in chunks
    }

    evidence_ids = [
        evidence.chunk.chunk_id
        for evidence in result.evidence
    ]

    assert set(evidence_ids).issubset(original_ids)
    assert len(evidence_ids) == len(set(evidence_ids))

    # Verify original retrieval information is preserved.
    candidates_by_id = {
        candidate.chunk.chunk_id: candidate
        for candidate in result.candidates
    }

    for evidence in result.evidence:
        original = candidates_by_id[
            evidence.chunk.chunk_id
        ]

        assert evidence.retrieval_rank == original.rank

        assert evidence.retrieval_score == pytest.approx(
            original.score
        )

    # Verify final ranking.
    scores = [
        evidence.score
        for evidence in result.evidence
    ]

    assert scores == sorted(scores, reverse=True)

    assert [
        evidence.rank
        for evidence in result.evidence
    ] == list(
        range(1, result.evidence_count + 1)
    )

    # Verify timing information.
    assert result.retrieval_time_ms >= 0
    assert result.reranking_time_ms >= 0

    assert result.total_time_ms >= (
        result.retrieval_time_ms
        + result.reranking_time_ms
    )


def test_unanswerable_query(prepared_pipeline):
    """Verify filtering of irrelevant evidence."""

    pipeline, document_id, _ = prepared_pipeline

    result = pipeline.retrieve(
        query="What is the boiling point of mercury?",
        top_k=5,
        document_id=document_id,
        min_score=TEST_MIN_SCORE,
    )

    display_results(result)

    # Dense retrieval can still return unrelated candidates.
    assert result.candidate_count > 0

    # The reranker should reject irrelevant evidence.
    assert result.evidence == []
    assert result.evidence_count == 0
    assert result.has_evidence is False


def test_unfiltered_retrieval(prepared_pipeline):
    """Verify retrieval without relevance filtering."""

    pipeline, document_id, chunks = prepared_pipeline

    result = pipeline.retrieve(
        query="How many days of annual leave do I get?",
        top_k=3,
        document_id=document_id,
        min_score=None,
    )

    display_results(result)

    assert result.has_evidence is True

    assert result.evidence_count == min(
        3,
        len(chunks),
    )

    assert "24 days" in (
        result.evidence[0].chunk.content
    )

    assert all(
        0.0 <= evidence.score <= 1.0
        for evidence in result.evidence
    )


def test_nonexistent_document(prepared_pipeline):
    """Verify behavior when the selected document does not exist."""

    pipeline, _, _ = prepared_pipeline

    result = pipeline.retrieve(
        query="How many days of annual leave do I get?",
        document_id=uuid4(),
        min_score=TEST_MIN_SCORE,
    )

    display_results(result)

    assert result.candidates == []
    assert result.evidence == []

    assert result.has_evidence is False
    assert result.candidate_count == 0
    assert result.evidence_count == 0

    assert result.reranking_time_ms == 0.0