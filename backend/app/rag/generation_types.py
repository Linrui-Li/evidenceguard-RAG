from dataclasses import dataclass, field
from enum import StrEnum

from .reranker import RerankResult


REFUSAL_MESSAGE = (
    "I cannot answer this question based on "
    "the available document evidence."
)

ERROR_MESSAGE = (
    "Unable to generate a valid evidence-supported response."
)


class AnswerStatus(StrEnum):
    """Represent the final status of a RAG response."""

    ANSWERED = "answered"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    ERROR = "error"


class GenerationError(Exception):
    """Base exception for generation-related failures."""


class LLMServiceError(GenerationError):
    """Raised when communication with the LLM fails."""


class OutputValidationError(GenerationError):
    """Raised when the LLM returns an invalid output."""


class CitationValidationError(GenerationError):
    """Raised when generated citations are invalid."""


@dataclass
class EvidenceItem:
    """Associate a temporary citation ID with retrieved evidence."""

    citation_id: int
    result: RerankResult


@dataclass
class PromptPackage:
    """Contain the prompts and evidence supplied to the LLM."""

    system_prompt: str
    user_prompt: str
    evidence: list[EvidenceItem] = field(default_factory=list)

    @property
    def evidence_count(self) -> int:
        return len(self.evidence)

    @property
    def has_evidence(self) -> bool:
        return bool(self.evidence)


@dataclass
class LLMOutput:
    """Represent the structured output returned by the LLM."""

    answerable: bool
    answer: str
    citation_ids: list[int] = field(default_factory=list)


@dataclass
class Citation:
    """Represent a citation resolved from actual document evidence."""

    citation_id: int
    chunk_id: str
    source: str
    page_numbers: list[int]
    section_title: str
    content: str
    content_types: list[str]
    relevance_score: float
    retrieval_score: float
    retrieval_rank: int
    rerank_rank: int


@dataclass
class GenerationMetrics:
    """Track evidence counts and processing latency."""

    candidate_count: int = 0
    retrieved_evidence_count: int = 0
    evidence_count: int = 0
    citation_count: int = 0

    retrieval_time_ms: float = 0.0
    reranking_time_ms: float = 0.0
    prompt_building_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    validation_time_ms: float = 0.0
    total_time_ms: float = 0.0


@dataclass
class RAGResponse:
    """Represent the final response returned by the RAG pipeline."""

    query: str
    status: AnswerStatus
    answer: str
    model: str

    citations: list[Citation] = field(default_factory=list)
    metrics: GenerationMetrics = field(
        default_factory=GenerationMetrics
    )

    error_code: str | None = None

    @property
    def is_answered(self) -> bool:
        return self.status == AnswerStatus.ANSWERED

    @property
    def is_refused(self) -> bool:
        return self.status == AnswerStatus.INSUFFICIENT_EVIDENCE

    @property
    def has_error(self) -> bool:
        return self.status == AnswerStatus.ERROR

    @property
    def has_citations(self) -> bool:
        return bool(self.citations)