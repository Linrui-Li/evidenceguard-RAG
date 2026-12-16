from backend.app.database.connection import SessionLocal
from backend.app.database.repository import ChunkRepository
from backend.app.rag.keyword_retriever import KeywordRetriever
from backend.app.rag.retriever import RetrievalResult
from backend.tests.test_keyword_repository import create_test_document


def test_keyword_retriever():
    """Verify keyword retrieval and result conversion."""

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
        retriever = KeywordRetriever(repository)

        results = retriever.retrieve(
            query="How many days of annual leave do I get?",
            top_k=3,
            document_id=document_id,
        )

        assert len(results) == 1

        result = results[0]

        assert isinstance(result, RetrievalResult)
        assert result.rank == 1
        assert result.score > 0
        assert "24 days" in result.chunk.content
        assert result.chunk.source == "keyword_test.pdf"
        assert result.chunk.page_numbers == [1]


def test_keyword_retriever_no_results():
    """Verify that unmatched queries return no results."""

    with SessionLocal() as session:
        document_id = create_test_document(
            session,
            ["Employees receive annual leave."],
        )

        retriever = KeywordRetriever(
            ChunkRepository(session)
        )

        results = retriever.retrieve(
            query="volcano",
            document_id=document_id,
        )

        assert results == []