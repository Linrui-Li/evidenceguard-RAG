from uuid import UUID

from ..database.repository import ChunkRepository
from .chunker import DocumentChunk
from .embedding import EmbeddingService
from .retriever import RetrievalResult


class DatabaseRetriever:
    """Retrieve document chunks from PostgreSQL using pgvector."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        chunk_repository: ChunkRepository,
    ):
        self.embedding_service = embedding_service
        self.chunk_repository = chunk_repository

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        document_id: UUID | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve the most relevant document chunks."""

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_embedding = self.embedding_service.encode_query(
            query
        )

        rows = self.chunk_repository.search_similar_chunks(
            query_embedding=query_embedding,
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

            result = RetrievalResult(
                chunk=chunk,
                score=score,
                rank=rank,
            )

            results.append(result)

        return results