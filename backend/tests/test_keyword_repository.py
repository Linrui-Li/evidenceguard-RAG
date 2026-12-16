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


def create_test_document(
    session,
    contents: list[str],
    status: str = "completed",
):
    """Create a synthetic document with searchable chunks."""

    document_repository = DocumentRepository(session)
    chunk_repository = ChunkRepository(session)

    document = document_repository.create_document(
        filename="keyword_test.pdf",
        file_path="sample_documents/keyword_test.pdf",
        status=status,
    )

    chunks = [
        DocumentChunk(
            chunk_id=str(uuid4()),
            source="keyword_test.pdf",
            page_numbers=[index],
            content=content,
            content_types=["text"],
        )
        for index, content in enumerate(contents, start=1)
    ]

    embeddings = np.zeros(
        (len(chunks), EMBEDDING_DIMENSION),
        dtype=np.float32,
    )

    embeddings[:, 0] = 1.0

    chunk_repository.save_chunks(
        document_id=document.id,
        chunks=chunks,
        embeddings=embeddings,
    )

    return document.id


@pytest.mark.parametrize(
    "query, expected",
    [
        (
            "How many days of annual leave do I get?",
            ["days", "annual", "leave"],
        ),
        (
            "What is the result for NS-042?",
            ["result", "ns-042"],
        ),
        (
            "Annual annual leave",
            ["annual", "leave"],
        ),
        (
            "!!! ???",
            [],
        ),
        (
            "IT",
            ["it"],
        ),
    ],
)
def test_extract_keywords(query, expected):
    """Verify keyword extraction and normalization."""

    assert ChunkRepository._extract_keywords(query) == expected


def test_keyword_search():
    """Verify keyword retrieval and relevance ranking."""

    with SessionLocal() as session:
        document_id = create_test_document(
            session,
            [
                "Employees receive 24 days of annual leave.",
                "Employees may work remotely.",
                "Passwords must contain 14 characters.",
            ],
        )

        repository = ChunkRepository(session)

        results = repository.search_keyword_chunks(
            query="How many days of annual leave do I get?",
            top_k=3,
            document_id=document_id,
        )

        assert len(results) == 1

        chunk, score = results[0]

        assert "24 days" in chunk.content
        assert chunk.page_numbers == [1]
        assert chunk.document.filename == "keyword_test.pdf"
        assert score > 0


def test_identifier_search():
    """Verify retrieval of a hyphenated asset identifier."""

    with SessionLocal() as session:
        document_id = create_test_document(
            session,
            [
                "Asset NS-042 passed its load test.",
                "Asset NS-043 failed its load test.",
            ],
        )

        repository = ChunkRepository(session)

        results = repository.search_keyword_chunks(
            query="NS-042",
            document_id=document_id,
        )

        assert len(results) > 0
        assert "NS-042" in results[0][0].content


def test_no_matching_keywords():
    """Return an empty list when no keywords match."""

    with SessionLocal() as session:
        document_id = create_test_document(
            session,
            ["Employees receive annual leave."],
        )

        repository = ChunkRepository(session)

        results = repository.search_keyword_chunks(
            query="volcano",
            document_id=document_id,
        )

        assert results == []


def test_punctuation_only_query():
    """Return no results for a query without valid terms."""

    with SessionLocal() as session:
        repository = ChunkRepository(session)

        assert repository.search_keyword_chunks(
            query="!!! ???"
        ) == []


def test_keyword_status_filter():
    """Exclude documents that have not completed processing."""

    with SessionLocal() as session:
        document_id = create_test_document(
            session,
            ["Employees receive annual leave."],
            status="pending",
        )

        repository = ChunkRepository(session)
        document_repository = DocumentRepository(session)

        for status in ["pending", "processing", "failed"]:
            document_repository.update_status(
                document_id,
                status,
            )

            assert repository.search_keyword_chunks(
                query="annual leave",
                document_id=document_id,
            ) == []

        document_repository.update_status(
            document_id,
            "completed",
        )

        results = repository.search_keyword_chunks(
            query="annual leave",
            document_id=document_id,
        )

        assert len(results) == 1


def test_keyword_document_filter():
    """Restrict retrieval to the requested document."""

    with SessionLocal() as session:
        first_id = create_test_document(
            session,
            ["Employees receive annual leave."],
        )

        second_id = create_test_document(
            session,
            ["Managers receive annual leave."],
        )

        repository = ChunkRepository(session)

        results = repository.search_keyword_chunks(
            query="annual leave",
            document_id=first_id,
        )

        assert len(results) == 1
        assert results[0][0].document_id == first_id
        assert results[0][0].document_id != second_id


def test_keyword_top_k():
    """Limit results and preserve relevance ordering."""

    with SessionLocal() as session:
        document_id = create_test_document(
            session,
            [
                "Annual leave policy.",
                "Annual leave requests.",
                "Annual leave allowance.",
            ],
        )

        repository = ChunkRepository(session)

        results = repository.search_keyword_chunks(
            query="annual leave",
            top_k=2,
            document_id=document_id,
        )

        assert len(results) == 2

        scores = [score for _, score in results]

        assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("query", ["", "   ", "\n"])
def test_empty_query(query):
    """Reject empty keyword queries."""

    with SessionLocal() as session:
        repository = ChunkRepository(session)

        with pytest.raises(
            ValueError,
            match="Query cannot be empty",
        ):
            repository.search_keyword_chunks(query=query)


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_invalid_top_k(top_k):
    """Reject invalid result limits."""

    with SessionLocal() as session:
        repository = ChunkRepository(session)

        with pytest.raises(ValueError, match="top_k"):
            repository.search_keyword_chunks(
                query="annual leave",
                top_k=top_k,
            )