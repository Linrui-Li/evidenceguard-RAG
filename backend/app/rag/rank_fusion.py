from collections import defaultdict

from .chunker import DocumentChunk
from .retriever import RetrievalResult


class ReciprocalRankFusion:
    """Combine ranked retrieval results using RRF."""

    def __init__(self, k: int = 60):
        if isinstance(k, bool) or not isinstance(k, int):
            raise ValueError("k must be an integer")

        if k <= 0:
            raise ValueError("k must be positive")

        self.k = k

    def fuse(
        self,
        ranked_lists: list[list[RetrievalResult]],
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """Fuse multiple ranked lists into a single result list."""

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be an integer")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        scores: dict[str, float] = defaultdict(float)
        chunks: dict[str, DocumentChunk] = {}

        for ranked_results in ranked_lists:
            seen_ids: set[str] = set()

            for rank, result in enumerate(
                ranked_results,
                start=1,
            ):
                chunk_id = result.chunk.chunk_id

                # Prevent duplicate contributions from one list.
                if chunk_id in seen_ids:
                    continue

                seen_ids.add(chunk_id)

                # Accumulate the reciprocal rank score.
                scores[chunk_id] += 1.0 / (self.k + rank)

                # Preserve the first occurrence of each chunk.
                chunks.setdefault(chunk_id, result.chunk)

        # Sort by descending score and ascending chunk ID.
        sorted_ids = sorted(
            scores,
            key=lambda chunk_id: (
                -scores[chunk_id],
                chunk_id,
            ),
        )

        results = []

        for rank, chunk_id in enumerate(
            sorted_ids[:top_k],
            start=1,
        ):
            results.append(
                RetrievalResult(
                    chunk=chunks[chunk_id],
                    score=scores[chunk_id],
                    rank=rank,
                )
            )

        return results