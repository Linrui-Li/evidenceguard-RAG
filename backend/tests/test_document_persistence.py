from pathlib import Path

import numpy as np

from backend.app.database.connection import SessionLocal
from backend.app.database.repository import (
    DocumentRepository,
    ChunkRepository,
)
from backend.app.rag.document_processor import DocumentProcessor
from backend.app.rag.chunker import StructureAwareChunker
from backend.app.rag.embedding import EmbeddingService


def test_document_persistence():
    # Arrange
    file_path = Path("sample_documents/normal.pdf")

    processor = DocumentProcessor()
    chunker = StructureAwareChunker()
    embedding_service = EmbeddingService()

    elements = processor.process(file_path)
    chunks = chunker.chunk(elements)
    embeddings = embedding_service.encode_chunks(chunks)

    assert len(chunks) > 0

    document_id = None

    try:
        # Act: Commit document and chunks
        with SessionLocal.begin() as session:
            document_repository = DocumentRepository(session)
            chunk_repository = ChunkRepository(session)

            document = document_repository.create_document(
                filename=file_path.name,
                file_path=str(file_path),
            )

            document_id = document.id

            chunk_repository.save_chunks(
                document_id=document_id,
                chunks=chunks,
                embeddings=embeddings,
            )

            document_repository.update_status(
                document_id,
                "completed",
            )

        print("Document committed successfully.")

        # Assert: Read from a new session
        with SessionLocal() as session:
            document_repository = DocumentRepository(session)
            chunk_repository = ChunkRepository(session)

            document = document_repository.get_document(
                document_id
            )

            retrieved_chunks = (
                chunk_repository.get_chunks_by_document(
                    document_id
                )
            )

            assert document is not None
            assert document.filename == file_path.name
            assert document.status == "completed"
            assert len(retrieved_chunks) == len(chunks)

            retrieved_by_id = {
                str(record.id): record
                for record in retrieved_chunks
            }

            for chunk, embedding in zip(chunks, embeddings):
                record = retrieved_by_id[chunk.chunk_id]

                assert record.document_id == document_id
                assert record.content == chunk.content
                assert record.page_numbers == chunk.page_numbers
                assert record.content_types == chunk.content_types
                assert record.chunk_metadata == chunk.metadata

                assert np.allclose(
                    record.embedding,
                    embedding,
                )

            print(f"Document ID: {document.id}")
            print(f"Status: {document.status}")
            print(f"Retrieved chunks: {len(retrieved_chunks)}")
            print("PASSED: Document persistence")

    finally:
        # Cleanup: Delete only the document created by this test
        if document_id is not None:
            with SessionLocal.begin() as session:
                repository = DocumentRepository(session)
                repository.delete_document(document_id)

    # Verify cascade deletion in a new session
    with SessionLocal() as session:
        document_repository = DocumentRepository(session)
        chunk_repository = ChunkRepository(session)

        assert document_repository.get_document(
            document_id
        ) is None

        assert chunk_repository.get_chunks_by_document(
            document_id
        ) == []

    print("PASSED: Cascade deletion")
    print("PASSED: Test data cleanup")


if __name__ == "__main__":
    test_document_persistence()