from pathlib import Path
from uuid import UUID

from sqlalchemy.orm import Session

from backend.app.database.repository import (
    DocumentRepository,
    ChunkRepository,
)
from backend.app.rag.document_processor import DocumentProcessor
from backend.app.rag.chunker import StructureAwareChunker
from backend.app.rag.embedding import EmbeddingService


def prepare_test_document(
    session: Session,
    embedding_service: EmbeddingService,
) -> UUID:
    """Prepare a real PDF document for database tests."""

    file_path = Path("sample_documents/normal.pdf")

    processor = DocumentProcessor()
    chunker = StructureAwareChunker()

    elements = processor.process(file_path)
    chunks = chunker.chunk(elements)
    embeddings = embedding_service.encode_chunks(chunks)

    if not chunks:
        raise ValueError("Test document contains no chunks")

    document_repository = DocumentRepository(session)
    chunk_repository = ChunkRepository(session)

    document = document_repository.create_document(
        filename=file_path.name,
        file_path=str(file_path),
    )

    chunk_repository.save_chunks(
        document_id=document.id,
        chunks=chunks,
        embeddings=embeddings,
    )

    document_repository.update_status(
        document.id,
        "completed",
    )

    return document.id