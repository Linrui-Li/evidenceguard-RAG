from uuid import UUID

from ..database.repository import ChunkRepository
from .chunker import DocumentChunk
from .retriever import RetrievalResult


class KeywordRetriever:
    """Retrieve document chunks using full-text search."""

    def __init__(
        self,
        chunk_repository: ChunkRepository,
    ):
        self.chunk_repository = chunk_repository

    def retrieve(
        self,
        query: str,
        top_k: int = 20,
        document_id: UUID | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve the most relevant keyword-matched chunks."""

        rows = self.chunk_repository.search_keyword_chunks(
            query=query,
            top_k=top_k,
            document_id=document_id,
        )

        results = []

        for rank, (record, score) in enumerate(rows, start=1):
            chunk = DocumentChunk(
                chunk_id=str(record.id),
                source=record.document.filename,
                page_numbers=record.page_numbers,
                content=record.content,
                content_types=record.content_types,
                metadata=record.chunk_metadata,
            )

            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=score,
                    rank=rank,
                )
            )

        return results