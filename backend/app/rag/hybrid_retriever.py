from uuid import UUID

from .database_retriever import DatabaseRetriever
from .keyword_retriever import KeywordRetriever
from .rank_fusion import ReciprocalRankFusion
from .retriever import RetrievalResult


class HybridRetriever:
    """Combine dense and keyword retrieval using RRF."""

    def __init__(
        self,
        dense_retriever: DatabaseRetriever,
        keyword_retriever: KeywordRetriever,
        candidate_k: int = 20,
        rrf_k: int = 60,
    ):
        if (
            isinstance(candidate_k, bool)
            or not isinstance(candidate_k, int)
        ):
            raise ValueError("candidate_k must be an integer")

        if candidate_k <= 0:
            raise ValueError("candidate_k must be positive")

        self.dense_retriever = dense_retriever
        self.keyword_retriever = keyword_retriever
        self.candidate_k = candidate_k

        self.rank_fusion = ReciprocalRankFusion(k=rrf_k)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        document_id: UUID | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve and fuse dense and keyword search results."""

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be an integer")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        candidate_k = max(self.candidate_k, top_k)

        dense_results = self.dense_retriever.retrieve(
            query=query,
            top_k=candidate_k,
            document_id=document_id,
        )

        keyword_results = self.keyword_retriever.retrieve(
            query=query,
            top_k=candidate_k,
            document_id=document_id,
        )

        return self.rank_fusion.fuse(
            ranked_lists=[
                dense_results,
                keyword_results,
            ],
            top_k=top_k,
        )