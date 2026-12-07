from backend.app.rag.chunker import DocumentChunk
from backend.app.rag.embedding import EmbeddingService
from backend.app.rag.retriever import DenseRetriever
import numpy as np

def test_top_k_retrieval():
    # Arrange
    service = EmbeddingService()
    retriever = DenseRetriever(service)

    chunks = [
        DocumentChunk(
            chunk_id="chunk-001",
            source="test.pdf",
            page_numbers=[1],
            content="Employees may work remotely.",
            content_types=["text"],
        ),
        DocumentChunk(
            chunk_id="chunk-002",
            source="test.pdf",
            page_numbers=[2],
            content="Passwords must contain at least 14 characters.",
            content_types=["text"],
        ),
        DocumentChunk(
            chunk_id="chunk-003",
            source="test.pdf",
            page_numbers=[3],
            content="Employees receive 24 days of annual leave.",
            content_types=["text"],
        ),
    ]
    document_embeddings = service.encode_chunks(chunks)
    query = "How many days of annual leave do I get?"

    # Act
    results = retriever.retrieve(
        query=query,
        chunks=chunks,
        document_embeddings=document_embeddings,
        top_k=2,
    )

    # Assert
    assert len(results) == 2
    assert results[0].chunk.chunk_id == "chunk-003"
    assert results[0].rank == 1
    assert results[1].rank == 2
    assert results[0].score >= results[1].score
    assert results[0].chunk.page_numbers == [3]

    print(f"Query: {query}")

    for result in results:
        print(f"Rank: {result.rank}")
        print(f"Score: {result.score:.4f}")
        print(f"Chunk ID: {result.chunk.chunk_id}")
        print(f"Source: {result.chunk.source}")
        print(f"Pages: {result.chunk.page_numbers}")
        print(f"Content: {result.chunk.content}")
        print()

    print("PASSED: Top-k retrieval")

def test_empty_chunks():
    # Arrange
    service = EmbeddingService()
    retriever = DenseRetriever(service)

    chunks = []

    document_embeddings = np.empty(
        (0, service.embedding_dimension),
        dtype=np.float32,
    )

    # Act
    results = retriever.retrieve(
        query="How many days of annual leave do I get?",
        chunks=chunks,
        document_embeddings=document_embeddings,
        top_k=3,
    )

    # Assert
    assert results == []

    print("PASSED: Empty chunks")

def test_invalid_top_k():
    # Arrange
    service = EmbeddingService()
    retriever = DenseRetriever(service)

    chunks = []

    document_embeddings = np.empty(
        (0, service.embedding_dimension),
        dtype=np.float32,
    )

    # Act & Assert
    try:
        retriever.retrieve(
            query="Annual leave",
            chunks=chunks,
            document_embeddings=document_embeddings,
            top_k=0,
        )

    except ValueError as error:
        assert str(error) == "top_k must be positive"

    else:
        raise AssertionError("Expected ValueError")

    print("PASSED: Invalid top_k")

if __name__ == "__main__":
    # test_top_k_retrieval()
    test_empty_chunks()
    test_invalid_top_k()