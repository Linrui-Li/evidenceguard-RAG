from pathlib import Path

from backend.app.rag.document_processor import DocumentProcessor
from backend.app.rag.chunker import StructureAwareChunker


def test_chunking_pipeline(file_path: Path):
    """Test the document parsing and chunking pipeline."""

    processor = DocumentProcessor()

    chunker = StructureAwareChunker(
        max_chunk_size=1000,
        chunk_overlap=150,
    )

    # Step 1: Parse the document
    elements = processor.process(file_path)

    # Step 2: Generate structure-aware chunks
    chunks = chunker.chunk(elements)

    print(f"Document: {file_path.name}")
    print(f"Total elements: {len(elements)}")
    print(f"Total chunks: {len(chunks)}")

    # Step 3: Inspect the generated chunks
    for index, chunk in enumerate(chunks, start=1):
        print(f"\n{'=' * 60}")
        print(f"Chunk {index}")
        print(f"ID: {chunk.chunk_id}")
        print(f"Source: {chunk.source}")
        print(f"Pages: {chunk.page_numbers}")
        print(f"Types: {chunk.content_types}")
        print(f"Section: {chunk.metadata['section_title']}")
        print(f"Length: {len(chunk.content)}")
        print(f"Content:\n{chunk.content}")

    # Step 4: Validate common properties
    assert len(elements) > 0
    assert len(chunks) > 0

    assert all(
        chunk.source == file_path.name
        for chunk in chunks
    )

    assert all(
        len(chunk.page_numbers) > 0
        for chunk in chunks
    )

    assert all(
        chunk.content.strip()
        for chunk in chunks
    )

    # Step 5: Validate document-specific content
    if file_path.name == "charts.pdf":
        assert any(
            "image" in chunk.content_types
            for chunk in chunks
        )

    if file_path.name == "tables.pdf":
        assert any(
            "table" in chunk.content_types
            for chunk in chunks
        )

    print(f"\nPASSED: {file_path.name}")


if __name__ == "__main__":
    files = [
        "normal.pdf",
        "scanned.pdf",
        "tables.pdf",
        "charts.pdf",
    ]

    for filename in files:
        print(f"\n{'#' * 60}")
        print(f"Testing: {filename}")
        print(f"{'#' * 60}")

        test_chunking_pipeline(
            Path("sample_documents") / filename
        )

    print("\nAll document pipeline tests passed.")