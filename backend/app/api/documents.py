
import logging
from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    File,
    HTTPException,
    UploadFile,
    status,
)

from .dependencies import (
    DatabaseSession,
    ModelManagerDependency,
)
from ..schemas.documents import (
    DocumentUploadResponse,
    DocumentListResponse,
    DocumentDetailResponse,
    DocumentDeleteResponse,
)
from ..services.document_service import (
    DocumentService,
    DocumentServiceError,
    InvalidDocumentError,
    DocumentTooLargeError,
    DocumentNotFoundError,
    DocumentConflictError,
    DocumentProcessingError,
    DocumentStorageError,
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


def document_http_error(
    error: DocumentServiceError,
) -> HTTPException:
    """Convert document service errors into HTTP responses."""

    if isinstance(error, InvalidDocumentError):
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        )

    if isinstance(error, DocumentTooLargeError):
        return HTTPException(
            status_code=413,
            detail=str(error),
        )

    if isinstance(error, DocumentNotFoundError):
        return HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        )

    if isinstance(error, DocumentConflictError):
        return HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        )

    if isinstance(error, DocumentProcessingError):
        return HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "message": str(error),
                "document_id": str(error.document_id),
            },
        )

    if isinstance(error, DocumentStorageError):
        return HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(error),
        )

    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="An unexpected document service error occurred.",
    )


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and process a PDF document",
)
def upload_document(
    file: Annotated[UploadFile, File(...)],
    db: DatabaseSession,
    models: ModelManagerDependency,
) -> DocumentUploadResponse:
    """Upload a PDF and prepare it for document question answering."""

    service = DocumentService(db, models)

    try:
        return service.upload_document(
            filename=file.filename,
            file=file.file,
        )

    except DocumentServiceError as exc:
        raise document_http_error(exc) from exc

    except Exception as exc:
        logger.exception("Unexpected document upload error.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to upload the document.",
        ) from exc


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List all documents",
)
def list_documents(
    db: DatabaseSession,
    models: ModelManagerDependency,
) -> DocumentListResponse:
    """Return all stored documents."""

    service = DocumentService(db, models)

    try:
        return service.list_documents()

    except Exception as exc:
        logger.exception("Unable to list documents.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to retrieve documents.",
        ) from exc


@router.get(
    "/{document_id}",
    response_model=DocumentDetailResponse,
    summary="Get document details",
)
def get_document(
    document_id: UUID,
    db: DatabaseSession,
    models: ModelManagerDependency,
) -> DocumentDetailResponse:
    """Return document information and chunk count."""

    service = DocumentService(db, models)

    try:
        return service.get_document(document_id)

    except DocumentServiceError as exc:
        raise document_http_error(exc) from exc

    except Exception as exc:
        logger.exception("Unable to retrieve document details.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to retrieve document details.",
        ) from exc


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete a document",
)
def delete_document(
    document_id: UUID,
    db: DatabaseSession,
    models: ModelManagerDependency,
) -> DocumentDeleteResponse:
    """Delete a document and its associated chunks."""

    service = DocumentService(db, models)

    try:
        return service.delete_document(document_id)

    except DocumentServiceError as exc:
        raise document_http_error(exc) from exc

    except Exception as exc:
        logger.exception("Unexpected document deletion error.")

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to delete the document.",
        ) from exc
