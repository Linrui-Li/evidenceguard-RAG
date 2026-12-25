
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


DocumentStatus = Literal[
    "pending",
    "processing",
    "completed",
    "failed",
]


class DocumentResponse(BaseModel):
    """Public representation of a stored document."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    status: DocumentStatus
    created_at: datetime


class DocumentDetailResponse(DocumentResponse):
    """Detailed document information."""

    chunk_count: int = Field(default=0, ge=0)


class DocumentUploadResponse(DocumentDetailResponse):
    """Result of a document upload and processing request."""

    message: str


class DocumentListResponse(BaseModel):
    """Collection of stored documents."""

    documents: list[DocumentResponse]
    total: int = Field(ge=0)


class DocumentDeleteResponse(BaseModel):
    """Result of a document deletion request."""

    document_id: UUID
    message: str
