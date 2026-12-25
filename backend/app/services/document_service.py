
import logging
from pathlib import Path
from typing import BinaryIO
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from ..database.repository import (
    DocumentRepository,
    ChunkRepository,
)
from ..rag.chunker import StructureAwareChunker
from ..schemas.documents import (
    DocumentResponse,
    DocumentDetailResponse,
    DocumentUploadResponse,
    DocumentListResponse,
    DocumentDeleteResponse,
)
from .model_manager import ModelManager


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
UPLOAD_DIRECTORY = PROJECT_ROOT / "uploads"

MAX_FILE_SIZE = 20 * 1024 * 1024
READ_BUFFER_SIZE = 1024 * 1024


class DocumentServiceError(Exception):
    """Base exception for document service operations."""


class InvalidDocumentError(DocumentServiceError):
    """Raised when an uploaded document is invalid."""


class DocumentTooLargeError(DocumentServiceError):
    """Raised when a document exceeds the upload size limit."""


class DocumentNotFoundError(DocumentServiceError):
    """Raised when a requested document does not exist."""


class DocumentConflictError(DocumentServiceError):
    """Raised when a document cannot be modified safely."""


class DocumentProcessingError(DocumentServiceError):
    """Raised when document processing fails."""

    def __init__(self, document_id: UUID) -> None:
        self.document_id = document_id

        super().__init__(
            "Unable to process the uploaded document."
        )


class DocumentStorageError(DocumentServiceError):
    """Raised when a document storage operation fails."""


class DocumentService:
    """Manage document storage, processing, and persistence."""

    def __init__(
        self,
        session: Session,
        model_manager: ModelManager,
        upload_directory: Path = UPLOAD_DIRECTORY,
    ) -> None:
        self.session = session
        self.model_manager = model_manager

        self.document_repository = DocumentRepository(session)
        self.chunk_repository = ChunkRepository(session)

        self.chunker = StructureAwareChunker()

        self.upload_directory = upload_directory.resolve()

    @staticmethod
    def _validate_filename(filename: str | None) -> str:
        """Validate and normalize the original filename."""

        if not filename:
            raise InvalidDocumentError(
                "A filename is required."
            )

        filename = filename.replace("\\", "/")
        filename = Path(filename).name.strip()

        if not filename or len(filename) > 255:
            raise InvalidDocumentError(
                "Invalid filename."
            )

        if any(ord(character) < 32 for character in filename):
            raise InvalidDocumentError(
                "Invalid characters in filename."
            )

        if Path(filename).suffix.lower() != ".pdf":
            raise InvalidDocumentError(
                "Only PDF documents are supported."
            )

        return filename

    @staticmethod
    def _remove_file(file_path: Path) -> None:
        """Attempt to remove a stored file."""

        try:
            file_path.unlink(missing_ok=True)

        except OSError:
            logger.exception(
                "Unable to remove stored document: %s",
                file_path,
            )

    def _save_uploaded_file(
        self,
        file: BinaryIO,
    ) -> Path:
        """Save a validated PDF using a unique storage name."""

        file_path = self.upload_directory / f"{uuid4()}.pdf"

        try:
            self.upload_directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            file.seek(0)

            header = file.read(5)

            if header != b"%PDF-":
                raise InvalidDocumentError(
                    "The uploaded file is not a valid PDF."
                )

            file.seek(0)

            total_size = 0

            with file_path.open("xb") as destination:
                while True:
                    data = file.read(READ_BUFFER_SIZE)

                    if not data:
                        break

                    total_size += len(data)

                    if total_size > MAX_FILE_SIZE:
                        raise DocumentTooLargeError(
                            "The maximum file size is 20 MB."
                        )

                    destination.write(data)

        except DocumentServiceError:
            self._remove_file(file_path)
            raise

        except Exception as exc:
            self._remove_file(file_path)

            logger.exception("Unable to save uploaded file.")

            raise DocumentStorageError(
                "Unable to save the uploaded document."
            ) from exc

        return file_path

    def _mark_document_failed(
        self,
        document_id: UUID,
    ) -> None:
        """Record a failed processing attempt."""

        try:
            self.document_repository.update_status(
                document_id,
                "failed",
            )

            self.session.commit()

        except Exception:
            self.session.rollback()

            logger.exception(
                "Unable to update failed document status: %s",
                document_id,
            )

    def upload_document(
        self,
        filename: str | None,
        file: BinaryIO,
    ) -> DocumentUploadResponse:
        """Store and process an uploaded PDF document."""

        filename = self._validate_filename(filename)
        file_path = self._save_uploaded_file(file)

        try:
            document = self.document_repository.create_document(
                filename=filename,
                file_path=str(file_path),
                status="pending",
            )

            document_id = document.id

            self.session.commit()

        except Exception as exc:
            self.session.rollback()
            self._remove_file(file_path)

            logger.exception(
                "Unable to create document record."
            )

            raise DocumentStorageError(
                "Unable to create the document record."
            ) from exc

        try:
            self.document_repository.update_status(
                document_id,
                "processing",
            )

            self.session.commit()

            with self.model_manager.inference_session():
                elements = (
                    self.model_manager.document_processor.process(
                        file_path
                    )
                )

                if not elements:
                    raise ValueError(
                        "No document elements were extracted."
                    )

                chunks = self.chunker.chunk(elements)

                if not chunks:
                    raise ValueError(
                        "No document chunks were generated."
                    )

                embeddings = (
                    self.model_manager.embedding_service.encode_chunks(
                        chunks
                    )
                )

            self.chunk_repository.save_chunks(
                document_id=document_id,
                chunks=chunks,
                embeddings=embeddings,
            )

            self.document_repository.update_status(
                document_id,
                "completed",
            )

            response = DocumentUploadResponse(
                id=document_id,
                filename=filename,
                status="completed",
                created_at=document.created_at,
                chunk_count=len(chunks),
                message="Document processed successfully.",
            )

            self.session.commit()

            return response

        except Exception as exc:
            self.session.rollback()

            logger.exception(
                "Document processing failed: %s",
                document_id,
            )

            self._mark_document_failed(document_id)

            raise DocumentProcessingError(
                document_id
            ) from exc

    def list_documents(self) -> DocumentListResponse:
        """Return all stored document records."""

        documents = self.document_repository.list_documents()

        results = [
            DocumentResponse.model_validate(document)
            for document in documents
        ]

        return DocumentListResponse(
            documents=results,
            total=len(results),
        )

    def get_document(
        self,
        document_id: UUID,
    ) -> DocumentDetailResponse:
        """Return document details and chunk count."""

        document = self.document_repository.get_document(
            document_id
        )

        if document is None:
            raise DocumentNotFoundError(
                "Document not found."
            )

        chunks = self.chunk_repository.get_chunks_by_document(
            document_id
        )

        return DocumentDetailResponse(
            id=document.id,
            filename=document.filename,
            status=document.status,
            created_at=document.created_at,
            chunk_count=len(chunks),
        )

    def delete_document(
        self,
        document_id: UUID,
    ) -> DocumentDeleteResponse:
        """Delete a document and its associated chunks."""

        document = self.document_repository.get_document(
            document_id
        )

        if document is None:
            raise DocumentNotFoundError(
                "Document not found."
            )

        if document.status in {"pending", "processing"}:
            raise DocumentConflictError(
                "A document cannot be deleted while processing."
            )

        file_path = Path(document.file_path).resolve()

        is_managed_file = (
            file_path.parent == self.upload_directory
        )

        try:
            deleted = self.document_repository.delete_document(
                document_id
            )

            if not deleted:
                raise DocumentNotFoundError(
                    "Document not found."
                )

            self.session.commit()

        except DocumentServiceError:
            self.session.rollback()
            raise

        except Exception as exc:
            self.session.rollback()

            logger.exception(
                "Unable to delete document: %s",
                document_id,
            )

            raise DocumentStorageError(
                "Unable to delete the document."
            ) from exc

        if is_managed_file:
            self._remove_file(file_path)

        return DocumentDeleteResponse(
            document_id=document_id,
            message="Document deleted successfully.",
        )
