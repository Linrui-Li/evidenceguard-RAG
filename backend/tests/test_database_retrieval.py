from backend.app.database.connection import SessionLocal
from backend.app.database.repository import ChunkRepository
from backend.app.rag.embedding import EmbeddingService
from backend.tests.database_helpers import prepare_test_document


def test_database_retrieval():
    # Arrange
    service = EmbeddingService()

    query = "How many days of annual leave do I get?"
    query_embedding = service.encode_query(query)

    with SessionLocal() as session:
        document_id = prepare_test_document(
            session,
            service,
        )

        repository = ChunkRepository(session)

        # Act
        results = repository.search_similar_chunks(
            query_embedding=query_embedding,
            top_k=3,
            document_id=document_id,
        )

        # Assert
        assert len(results) == 3
        assert "24 days" in results[0][0].content
        assert 1 in results[0][0].page_numbers

        assert all(
            chunk.document_id == document_id
            for chunk, score in results
        )

        scores = [
            score for chunk, score in results
        ]

        assert scores == sorted(scores, reverse=True)

        print(f"Query: {query}")
        print()

        for rank, (chunk, score) in enumerate(
            results,
            start=1,
        ):
            print(f"Rank: {rank}")
            print(f"Score: {score:.4f}")
            print(f"Source: {chunk.document.filename}")
            print(f"Pages: {chunk.page_numbers}")
            print(f"Content: {chunk.content}")
            print("-" * 60)

        print("PASSED: Database retrieval")


if __name__ == "__main__":
    test_database_retrieval()