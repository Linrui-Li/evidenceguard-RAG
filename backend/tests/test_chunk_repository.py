from uuid import uuid4

import numpy as np

from backend.app.database.connection import SessionLocal
from backend.app.database.repository import (
    DocumentRepository,
    ChunkRepository,
)
from backend.app.rag.chunker import DocumentChunk


def test_save_chunks():
    # Arrange
    chunks = [
        DocumentChunk(
            chunk_id=str(uuid4()),
            source="test.pdf",
            page_numbers=[1],
            content="Employees receive 24 days of annual leave.",
            content_types=["text"],
            metadata={"section_title": "Annual leave"},
        ),
        DocumentChunk(
            chunk_id=str(uuid4()),
            source="test.pdf",
            page_numbers=[2],
            content="Employees may work remotely.",
            content_types=["text"],
            metadata={"section_title": "Remote work"},
        ),
    ]

    embeddings = np.zeros(
        (2, 1024),
        dtype=np.float32,
    )

    embeddings[0, 0] = 1.0
    embeddings[1, 1] = 1.0

    with SessionLocal() as session:
        document_repository = DocumentRepository(session)
        chunk_repository = ChunkRepository(session)

        try:
            document = document_repository.create_document(
                filename="test.pdf",
                file_path="sample_documents/test.pdf",
            )

            # Act
            records = chunk_repository.save_chunks(
                document_id=document.id,
                chunks=chunks,
                embeddings=embeddings,
            )

            retrieved = chunk_repository.get_chunks_by_document(
                document.id
            )

            # Assert
            assert len(records) == 2
            assert len(retrieved) == 2

            retrieved_by_id = {
                str(record.id): record
                for record in retrieved
            }

            for chunk, embedding in zip(chunks, embeddings):
                record = retrieved_by_id[chunk.chunk_id]

                assert record.document_id == document.id
                assert record.content == chunk.content
                assert record.page_numbers == chunk.page_numbers
                assert record.content_types == chunk.content_types
                assert record.chunk_metadata == chunk.metadata
                assert len(record.embedding) == 1024

                assert np.allclose(
                    record.embedding,
                    embedding,
                )

            print(f"Document ID: {document.id}")
            print(f"Saved chunks: {len(records)}")

            for record in retrieved:
                print(f"Chunk ID: {record.id}")
                print(f"Content: {record.content}")
                print(f"Pages: {record.page_numbers}")
                print(f"Embedding dimension: {len(record.embedding)}")
                print()

            print("PASSED: Save chunks")

        finally:
            session.rollback()


if __name__ == "__main__":
    test_save_chunks()