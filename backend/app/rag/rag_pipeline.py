import logging
from math import isfinite
from time import perf_counter
from uuid import UUID

from .citation_validator import CitationValidator
from .generation_types import (
    AnswerStatus,
    Citation,
    CitationValidationError,
    ERROR_MESSAGE,
    GenerationError,
    GenerationMetrics,
    LLMServiceError,
    OutputValidationError,
    RAGResponse,
    REFUSAL_MESSAGE,
)
from .llm_service import LLMService
from .prompt_builder import PromptBuilder
from .retrieval_pipeline import RetrievalPipeline


logger = logging.getLogger(__name__)


class RAGPipeline:
    """Orchestrate evidence retrieval and grounded answer generation."""

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        prompt_builder: PromptBuilder,
        llm_service: LLMService,
        citation_validator: CitationValidator,
    ):
        self.retrieval_pipeline = retrieval_pipeline
        self.prompt_builder = prompt_builder
        self.llm_service = llm_service
        self.citation_validator = citation_validator

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        """Validate the requested number of evidence items."""

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be an integer")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

    @staticmethod
    def _validate_min_score(
        min_score: float | None,
    ) -> None:
        """Validate the optional evidence relevance threshold."""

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

    def _validate_request(
        self,
        query: str,
        top_k: int,
        document_id: UUID | None,
        min_score: float | None,
    ) -> str:
        """Validate request parameters before running the pipeline."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty")

        query = query.strip()

        if len(query) > self.prompt_builder.max_query_chars:
            raise ValueError(
                "Query exceeds the maximum allowed length"
            )

        self._validate_top_k(top_k)
        self._validate_min_score(min_score)

        if (
            document_id is not None
            and not isinstance(document_id, UUID)
        ):
            raise ValueError(
                "document_id must be a UUID"
            )

        return query

    def _build_response(
        self,
        query: str,
        status: AnswerStatus,
        answer: str,
        metrics: GenerationMetrics,
        total_start: float,
        citations: list[Citation] | None = None,
        error_code: str | None = None,
    ) -> RAGResponse:
        """Construct a consistent final response."""

        resolved_citations = (
            list(citations)
            if citations is not None
            else []
        )

        metrics.citation_count = len(resolved_citations)

        metrics.total_time_ms = (
            perf_counter() - total_start
        ) * 1000

        return RAGResponse(
            query=query,
            status=status,
            answer=answer,
            model=self.llm_service.model_name,
            citations=resolved_citations,
            metrics=metrics,
            error_code=error_code,
        )

    def _build_refusal(
        self,
        query: str,
        metrics: GenerationMetrics,
        total_start: float,
    ) -> RAGResponse:
        """Return a standardized insufficient-evidence response."""

        return self._build_response(
            query=query,
            status=AnswerStatus.INSUFFICIENT_EVIDENCE,
            answer=REFUSAL_MESSAGE,
            metrics=metrics,
            total_start=total_start,
        )

    def _build_error(
        self,
        query: str,
        metrics: GenerationMetrics,
        total_start: float,
        error_code: str,
    ) -> RAGResponse:
        """Return a safe error response without internal details."""

        return self._build_response(
            query=query,
            status=AnswerStatus.ERROR,
            answer=ERROR_MESSAGE,
            metrics=metrics,
            total_start=total_start,
            error_code=error_code,
        )

    @staticmethod
    def _resolve_generation_error(
        error: GenerationError,
    ) -> str:
        """Map generation exceptions to stable error codes."""

        if isinstance(error, LLMServiceError):
            return "llm_service_error"

        if isinstance(error, OutputValidationError):
            return "output_validation_error"

        if isinstance(error, CitationValidationError):
            return "citation_validation_error"

        return "generation_error"
    
# The default relevance threshold is empirically selected
# to retain structured and multimodal evidence.
# Further calibration is required on a larger evaluation set.
    def answer(
        self,
        query: str,
        top_k: int = 5,
        document_id: UUID | None = None,
        min_score: float | None = 0.01,
    ) -> RAGResponse:
        """Answer a question using retrieved document evidence."""

        total_start = perf_counter()

        query = self._validate_request(
            query=query,
            top_k=top_k,
            document_id=document_id,
            min_score=min_score,
        )

        metrics = GenerationMetrics()

        # Stage 1: Retrieve and rerank document evidence.
        retrieval_start = perf_counter()

        try:
            retrieval_result = self.retrieval_pipeline.retrieve(
                query=query,
                top_k=top_k,
                document_id=document_id,
                min_score=min_score,
            )

        except Exception:
            metrics.retrieval_time_ms = (
                perf_counter() - retrieval_start
            ) * 1000

            logger.exception("Evidence retrieval failed")

            return self._build_error(
                query=query,
                metrics=metrics,
                total_start=total_start,
                error_code="retrieval_error",
            )

        metrics.candidate_count = (
            retrieval_result.candidate_count
        )

        metrics.retrieved_evidence_count = (
            retrieval_result.evidence_count
        )

        metrics.retrieval_time_ms = (
            retrieval_result.retrieval_time_ms
        )

        metrics.reranking_time_ms = (
            retrieval_result.reranking_time_ms
        )

        if not retrieval_result.has_evidence:
            return self._build_refusal(
                query=query,
                metrics=metrics,
                total_start=total_start,
            )

        # Stage 2: Build a bounded evidence-aware prompt.
        prompt_start = perf_counter()

        try:
            prompt = self.prompt_builder.build(
                query=query,
                evidence=retrieval_result.evidence,
            )

        except Exception:
            metrics.prompt_building_time_ms = (
                perf_counter() - prompt_start
            ) * 1000

            logger.exception("Prompt construction failed")

            return self._build_error(
                query=query,
                metrics=metrics,
                total_start=total_start,
                error_code="prompt_building_error",
            )

        metrics.prompt_building_time_ms = (
            perf_counter() - prompt_start
        ) * 1000

        metrics.evidence_count = prompt.evidence_count

        if not prompt.has_evidence:
            return self._build_refusal(
                query=query,
                metrics=metrics,
                total_start=total_start,
            )

        # Stage 3: Generate a structured LLM response.
        generation_start = perf_counter()

        try:
            llm_output = self.llm_service.generate(
                prompt=prompt,
            )

        except GenerationError as exc:
            metrics.generation_time_ms = (
                perf_counter() - generation_start
            ) * 1000

            logger.exception("LLM generation failed")

            return self._build_error(
                query=query,
                metrics=metrics,
                total_start=total_start,
                error_code=self._resolve_generation_error(exc),
            )

        except Exception:
            metrics.generation_time_ms = (
                perf_counter() - generation_start
            ) * 1000

            logger.exception("Unexpected generation failure")

            return self._build_error(
                query=query,
                metrics=metrics,
                total_start=total_start,
                error_code="unexpected_generation_error",
            )

        metrics.generation_time_ms = (
            perf_counter() - generation_start
        ) * 1000

        # Stage 4: Validate the answer and resolve citations.
        validation_start = perf_counter()

        try:
            answer, citations = self.citation_validator.validate(
                output=llm_output,
                prompt=prompt,
            )

        except GenerationError as exc:
            metrics.validation_time_ms = (
                perf_counter() - validation_start
            ) * 1000

            logger.exception("Answer validation failed")

            return self._build_error(
                query=query,
                metrics=metrics,
                total_start=total_start,
                error_code=self._resolve_generation_error(exc),
            )

        except Exception:
            metrics.validation_time_ms = (
                perf_counter() - validation_start
            ) * 1000

            logger.exception("Unexpected validation failure")

            return self._build_error(
                query=query,
                metrics=metrics,
                total_start=total_start,
                error_code="unexpected_validation_error",
            )

        metrics.validation_time_ms = (
            perf_counter() - validation_start
        ) * 1000

        if not llm_output.answerable:
            return self._build_refusal(
                query=query,
                metrics=metrics,
                total_start=total_start,
            )

        # Stage 5: Return the validated final response.
        return self._build_response(
            query=query,
            status=AnswerStatus.ANSWERED,
            answer=answer,
            citations=citations,
            metrics=metrics,
            total_start=total_start,
        )