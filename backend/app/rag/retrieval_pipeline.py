from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from uuid import UUID

from .hybrid_retriever import HybridRetriever
from .reranker import RerankerService, RerankResult
from .retriever import RetrievalResult


@dataclass
class RetrievalPipelineResult:
    """Store retrieval results, evidence and timing information."""

    query: str
    candidates: list[RetrievalResult]
    evidence: list[RerankResult]

    retrieval_time_ms: float
    reranking_time_ms: float
    total_time_ms: float

    @property
    def has_evidence(self) -> bool:
        """Return whether any evidence remains after reranking."""

        return bool(self.evidence)

    @property
    def candidate_count(self) -> int:
        """Return the number of retrieved candidates."""

        return len(self.candidates)

    @property
    def evidence_count(self) -> int:
        """Return the number of selected evidence chunks."""

        return len(self.evidence)


class RetrievalPipeline:
    """Coordinate hybrid retrieval and cross-encoder reranking."""

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker: RerankerService,
        candidate_k: int = 20,
    ):
        self._validate_positive_integer(
            candidate_k,
            "candidate_k",
        )

        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.candidate_k = candidate_k

    @staticmethod
    def _validate_positive_integer(
        value: int,
        name: str,
    ) -> None:
        """Validate positive integer parameters."""

        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")

        if value <= 0:
            raise ValueError(f"{name} must be positive")

    @staticmethod
    def _validate_min_score(
        min_score: float | None,
    ) -> None:
        """Validate the optional relevance threshold."""

        if min_score is None:
            return

        if (
            isinstance(min_score, bool)
            or not isinstance(min_score, (int, float))
            or not isfinite(min_score)
            or not 0.0 <= min_score <= 1.0
        ):
            raise ValueError(
                "min_score must be between 0 and 1"
            )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        document_id: UUID | None = None,
        min_score: float | None = None,
    ) -> RetrievalPipelineResult:
        """Retrieve, rerank and select relevant evidence."""

        if not query.strip():
            raise ValueError("Query cannot be empty")

        self._validate_positive_integer(
            top_k,
            "top_k",
        )

        self._validate_min_score(min_score)

        candidate_k = max(
            self.candidate_k,
            top_k,
        )

        total_start = perf_counter()

        # Stage 1: Hybrid retrieval.
        retrieval_start = perf_counter()

        candidates = self.hybrid_retriever.retrieve(
            query=query,
            top_k=candidate_k,
            document_id=document_id,
        )

        retrieval_time_ms = (
            perf_counter() - retrieval_start
        ) * 1000

        # Stage 2: Cross-encoder reranking.
        evidence: list[RerankResult] = []
        reranking_time_ms = 0.0

        if candidates:
            reranking_start = perf_counter()

            evidence = self.reranker.rerank(
                query=query,
                candidates=candidates,
                top_k=top_k,
                min_score=min_score,
            )

            reranking_time_ms = (
                perf_counter() - reranking_start
            ) * 1000

        total_time_ms = (
            perf_counter() - total_start
        ) * 1000

        return RetrievalPipelineResult(
            query=query,
            candidates=candidates,
            evidence=evidence,
            retrieval_time_ms=retrieval_time_ms,
            reranking_time_ms=reranking_time_ms,
            total_time_ms=total_time_ms,
        )