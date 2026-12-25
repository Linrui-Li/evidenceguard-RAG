
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from ..rag.generation_types import AnswerStatus


class ChatRequest(BaseModel):
    """Request for evidence-grounded document question answering."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=2000,
        description="Question to answer using document evidence.",
    )

    document_id: UUID | None = Field(
        default=None,
        description="Restrict retrieval to a specific document.",
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        strict=True,
        description="Maximum number of retrieved evidence items.",
    )

    @field_validator("query", mode="before")
    @classmethod
    def validate_query(cls, value: str) -> str:
        """Strip whitespace and reject empty questions."""

        if not isinstance(value, str):
            raise ValueError("Query must be a string")

        value = value.strip()

        if not value:
            raise ValueError("Query cannot be empty")

        return value


class CitationResponse(BaseModel):
    """Document evidence supporting a generated answer."""

    model_config = ConfigDict(from_attributes=True)

    citation_id: int = Field(ge=1)
    chunk_id: str
    source: str
    page_numbers: list[int]
    section_title: str
    content: str
    content_types: list[str]

    relevance_score: float = Field(ge=0.0, le=1.0)
    retrieval_score: float
    retrieval_rank: int = Field(ge=1)
    rerank_rank: int = Field(ge=1)


class GenerationMetricsResponse(BaseModel):
    """Performance metrics for a RAG request."""

    model_config = ConfigDict(from_attributes=True)

    candidate_count: int = Field(ge=0)
    retrieved_evidence_count: int = Field(ge=0)
    evidence_count: int = Field(ge=0)
    citation_count: int = Field(ge=0)

    retrieval_time_ms: float = Field(ge=0)
    reranking_time_ms: float = Field(ge=0)
    prompt_building_time_ms: float = Field(ge=0)
    generation_time_ms: float = Field(ge=0)
    validation_time_ms: float = Field(ge=0)
    total_time_ms: float = Field(ge=0)


class ChatResponse(BaseModel):
    """Structured response from the evidence-grounded RAG system."""

    model_config = ConfigDict(from_attributes=True)

    query: str
    status: AnswerStatus
    answer: str
    model: str

    citations: list[CitationResponse] = Field(
        default_factory=list
    )

    metrics: GenerationMetricsResponse

    error_code: str | None = None
