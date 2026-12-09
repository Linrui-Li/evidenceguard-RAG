from uuid import uuid4

import numpy as np
import pytest

from backend.app.database.connection import SessionLocal
from backend.app.database.repository import (
    DocumentRepository,
    ChunkRepository,
    EMBEDDING_DIMENSION,
)
from backend.app.rag.chunker import DocumentChunk


def create_test_chunk() -> DocumentChunk:
    """Create a synthetic document chunk."""

    return DocumentChunk(
        chunk_id=str(uuid4()),
        source="test.pdf",
        page_numbers=[1],
        content="Employees receive 24 days of annual leave.",
        content_types=["text"],
        metadata={"section_title": "Annual leave"},
    )


def create_test_embedding() -> np.ndarray:
    """Create a valid synthetic unit vector."""

    embedding = np.zeros(
        EMBEDDING_DIMENSION,
        dtype=np.float32,
    )

    embedding[0] = 1.0

    return embedding


def test_invalid_document_status():
    with SessionLocal() as session:
        repository = DocumentRepository(session)

        with pytest.raises(ValueError, match="Invalid document status"):
            repository.create_document(
                filename="test.pdf",
                file_path="sample_documents/test.pdf",
                status="invalid",
            )

    print("PASSED: Invalid document status")


def test_invalid_embedding_shape():
    with SessionLocal() as session:
        repository = ChunkRepository(session)

        chunks = [create_test_chunk()]
        embeddings = np.ones((1, 768), dtype=np.float32)

        with pytest.raises(ValueError, match="1024 dimensions"):
            repository.save_chunks(
                document_id=uuid4(),
                chunks=chunks,
                embeddings=embeddings,
            )

    print("PASSED: Invalid embedding shape")


def test_non_finite_embedding():
    with SessionLocal() as session:
        repository = ChunkRepository(session)

        chunks = [create_test_chunk()]
        embeddings = create_test_embedding().reshape(1, -1)

        embeddings[0, 0] = np.nan

        with pytest.raises(ValueError, match="finite values"):
            repository.save_chunks(
                document_id=uuid4(),
                chunks=chunks,
                embeddings=embeddings,
            )

    print("PASSED: Non-finite embedding")


def test_zero_embedding():
    with SessionLocal() as session:
        repository = ChunkRepository(session)

        chunks = [create_test_chunk()]

        embeddings = np.zeros(
            (1, EMBEDDING_DIMENSION),
            dtype=np.float32,
        )

        with pytest.raises(ValueError, match="zero vectors"):
            repository.save_chunks(
                document_id=uuid4(),
                chunks=chunks,
                embeddings=embeddings,
            )

    print("PASSED: Zero embedding")


def test_invalid_query_embedding():
    with SessionLocal() as session:
        repository = ChunkRepository(session)

        with pytest.raises(ValueError, match="1024 dimensions"):
            repository.search_similar_chunks(
                query_embedding=np.ones(768),
            )

        with pytest.raises(ValueError, match="zero vector"):
            repository.search_similar_chunks(
                query_embedding=np.zeros(EMBEDDING_DIMENSION),
            )

    print("PASSED: Invalid query embedding")


def test_invalid_top_k():
    with SessionLocal() as session:
        repository = ChunkRepository(session)

        with pytest.raises(ValueError, match="top_k must be positive"):
            repository.search_similar_chunks(
                query_embedding=create_test_embedding(),
                top_k=0,
            )

    print("PASSED: Invalid top_k")


def test_document_status_filter():
    with SessionLocal() as session:
        document_repository = DocumentRepository(session)
        chunk_repository = ChunkRepository(session)

        embedding = create_test_embedding()

        document = document_repository.create_document(
            filename="test.pdf",
            file_path="sample_documents/test.pdf",
            status="pending",
        )

        chunk_repository.save_chunks(
            document_id=document.id,
            chunks=[create_test_chunk()],
            embeddings=embedding.reshape(1, -1),
        )

        for status in ["pending", "processing", "failed"]:
            document_repository.update_status(
                document.id,
                status,
            )

            results = chunk_repository.search_similar_chunks(
                query_embedding=embedding,
                document_id=document.id,
            )

            assert results == []

        document_repository.update_status(
            document.id,
            "completed",
        )

        results = chunk_repository.search_similar_chunks(
            query_embedding=embedding,
            document_id=document.id,
        )

        assert len(results) == 1
        assert np.isclose(results[0][1], 1.0)

    print("PASSED: Document status filter")


if __name__ == "__main__":
    test_invalid_document_status()
    test_invalid_embedding_shape()
    test_non_finite_embedding()
    test_zero_embedding()
    test_invalid_query_embedding()
    test_invalid_top_k()
    test_document_status_filter()