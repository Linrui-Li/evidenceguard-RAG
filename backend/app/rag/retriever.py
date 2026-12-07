from dataclasses import dataclass

import numpy as np

from .chunker import DocumentChunk
from .embedding import EmbeddingService


@dataclass
class RetrievalResult:
    """A retrieved document chunk with its similarity score."""

    chunk: DocumentChunk
    score: float
    rank: int

class DenseRetriever:
    """Retrieve document chunks using dense vector similarity."""

    def __init__(self, embedding_service: EmbeddingService):
        self.embedding_service = embedding_service

    def retrieve(
        self,
        query: str,
        chunks: list[DocumentChunk],
        document_embeddings: np.ndarray,
        top_k: int = 3,
    ) -> list[RetrievalResult]:
        """Retrieve the top-k most relevant document chunks."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if len(chunks) != len(document_embeddings):
            raise ValueError("Chunks and embeddings must have the same length")
        if not chunks:
            return []

        query_embedding = self.embedding_service.encode_query(query)
        similarities = self.embedding_service.compute_similarity(
            query_embedding,
            document_embeddings,
        )
        top_indices = np.argsort(-similarities)[:top_k]
        results = []
        for rank, index in enumerate(top_indices, start=1):
            result = RetrievalResult(
                chunk=chunks[index],
                score=float(similarities[index]),
                rank=rank,
            )
            results.append(result)
        return results