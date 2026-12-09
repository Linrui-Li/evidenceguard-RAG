from backend.app.database.connection import SessionLocal
from backend.app.database.repository import DocumentRepository


def test_create_document():
    # Arrange
    with SessionLocal() as session:
        repository = DocumentRepository(session)

        try:
            # Act
            document = repository.create_document(
                filename="test.pdf",
                file_path="sample_documents/test.pdf",
            )

            # Assert
            assert document.id is not None
            assert document.filename == "test.pdf"
            assert document.status == "pending"

            retrieved = repository.get_document(document.id)

            assert retrieved is not None
            assert retrieved.id == document.id

            print(f"Document ID: {document.id}")
            print(f"Filename: {document.filename}")
            print(f"Status: {document.status}")
            print("PASSED: Create document")

        finally:
            session.rollback()


if __name__ == "__main__":
    test_create_document()