from backend.app.database.connection import SessionLocal
from backend.app.database.repository import ChunkRepository
from backend.app.rag.embedding import EmbeddingService
from backend.app.rag.database_retriever import DatabaseRetriever
from backend.app.rag.retriever import RetrievalResult
from backend.tests.database_helpers import prepare_test_document


def test_database_retriever():
    # Arrange
    embedding_service = EmbeddingService()

    query = "How many days of annual leave do I get?"

    with SessionLocal() as session:
        document_id = prepare_test_document(
            session,
            embedding_service,
        )

        repository = ChunkRepository(session)

        retriever = DatabaseRetriever(
            embedding_service=embedding_service,
            chunk_repository=repository,
        )

        # Act
        results = retriever.retrieve(
            query=query,
            top_k=3,
            document_id=document_id,
        )

    # Assert outside the database session
    assert len(results) == 3

    assert all(
        isinstance(result, RetrievalResult)
        for result in results
    )

    assert results[0].rank == 1
    assert results[0].chunk.source == "normal.pdf"
    assert results[0].chunk.page_numbers == [1]
    assert "24 days" in results[0].chunk.content

    assert [result.rank for result in results] == [1, 2, 3]

    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)

    print(f"Query: {query}")
    print()

    for result in results:
        print(f"Rank: {result.rank}")
        print(f"Score: {result.score:.4f}")
        print(f"Source: {result.chunk.source}")
        print(f"Pages: {result.chunk.page_numbers}")
        print(f"Content: {result.chunk.content}")
        print("-" * 60)

    print("PASSED: Database retriever")


if __name__ == "__main__":
    test_database_retriever()