from dataclasses import dataclass
from math import isfinite

import numpy as np
from torch import nn
from sentence_transformers import CrossEncoder

from .retriever import RetrievalResult


@dataclass
class RerankResult(RetrievalResult):
    """Store reranked results and original retrieval information."""

    retrieval_score: float
    retrieval_rank: int


class RerankerService:
    """Rerank retrieved document chunks using a cross-encoder."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cpu",
        max_length: int = 1024,
        batch_size: int = 4,
        model: CrossEncoder | None = None,
    ):
        if not model_name.strip():
            raise ValueError("Model name cannot be empty")

        self._validate_positive_integer(
            max_length,
            "max_length",
        )

        self._validate_positive_integer(
            batch_size,
            "batch_size",
        )

        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size

        self.model = (
            model
            if model is not None
            else CrossEncoder(
                model_name,
                device=device,
                max_length=max_length,
            )
        )

        self.activation = nn.Sigmoid()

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

    @staticmethod
    def _deduplicate_candidates(
        candidates: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """Remove duplicate chunks while preserving input order."""

        unique_candidates = []
        seen_ids: set[str] = set()

        for candidate in candidates:
            chunk_id = candidate.chunk.chunk_id

            if chunk_id in seen_ids:
                continue

            seen_ids.add(chunk_id)
            unique_candidates.append(candidate)

        return unique_candidates

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int = 5,
        min_score: float | None = None,
    ) -> list[RerankResult]:
        """Score and rerank candidate chunks against a query."""

        if not query.strip():
            raise ValueError("Query cannot be empty")

        self._validate_positive_integer(
            top_k,
            "top_k",
        )

        self._validate_min_score(min_score)

        if not candidates:
            return []

        unique_candidates = self._deduplicate_candidates(
            candidates
        )

        pairs = []

        for candidate in unique_candidates:
            if not candidate.chunk.content.strip():
                raise ValueError(
                    "Candidate chunk content cannot be empty"
                )

            pairs.append(
                (query, candidate.chunk.content)
            )

        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            activation_fn=self.activation,
            convert_to_numpy=True,
        )

        scores = np.asarray(
            scores,
            dtype=np.float64,
        )

        if scores.shape != (len(unique_candidates),):
            raise ValueError(
                "Unexpected reranker score dimensions"
            )

        if not np.isfinite(scores).all():
            raise ValueError(
                "Reranker scores must be finite"
            )

        if np.any((scores < 0.0) | (scores > 1.0)):
            raise ValueError(
                "Reranker scores must be between 0 and 1"
            )

        ranked_candidates = sorted(
            zip(unique_candidates, scores),
            key=lambda item: (
                -float(item[1]),
                item[0].rank,
                item[0].chunk.chunk_id,
            ),
        )

        results = []

        for candidate, score in ranked_candidates:
            score = float(score)

            if min_score is not None and score < min_score:
                continue

            results.append(
                RerankResult(
                    chunk=candidate.chunk,
                    score=score,
                    rank=len(results) + 1,
                    retrieval_score=candidate.score,
                    retrieval_rank=candidate.rank,
                )
            )

            if len(results) >= top_k:
                break

        return results