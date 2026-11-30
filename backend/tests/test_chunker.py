from backend.app.rag.chunker import StructureAwareChunker
from backend.app.rag.parsers.base_parser import (
    DocumentElement,
    ContentType,
)

def test_split_text():
    chunker = StructureAwareChunker(
        max_chunk_size=100,
        chunk_overlap=20,
    )

    text = (
        "EvidenceGuard is an intelligent document assistant. "
        "It extracts text, tables, and images from PDF documents. "
        "It uses retrieval-augmented generation to answer questions. "
        "Every answer should be supported by reliable evidence."
    )

    chunks = chunker._split_text(text)

    print(f"Original length: {len(text)}")
    print(f"Total chunks: {len(chunks)}")

    for index, chunk in enumerate(chunks, start=1):
        print(f"\nChunk {index}")
        print(f"Length: {len(chunk)}")
        print(f"Content: {chunk}")

    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)

def test_structure_aware_chunking():
    chunker = StructureAwareChunker(
        max_chunk_size=200,
        chunk_overlap=30,
    )

    elements = [
        DocumentElement(
            source="test.pdf",
            page_number=1,
            content_type=ContentType.HEADING,
            content="1. Introduction",
            parser="test",
        ),
        DocumentElement(
            source="test.pdf",
            page_number=1,
            content_type=ContentType.TEXT,
            content="EvidenceGuard is an intelligent document assistant.",
            parser="test",
        ),
        DocumentElement(
            source="test.pdf",
            page_number=1,
            content_type=ContentType.TEXT,
            content="It supports text, tables, and images.",
            parser="test",
        ),
        DocumentElement(
            source="test.pdf",
            page_number=2,
            content_type=ContentType.TABLE,
            content="| Quarter | Sales |\n| Q1 | 100 |\n| Q2 | 200 |",
            parser="test",
        ),
        DocumentElement(
            source="test.pdf",
            page_number=2,
            content_type=ContentType.IMAGE,
            content="A bar chart showing quarterly sales.",
            parser="test",
        ),
        DocumentElement(
            source="test.pdf",
            page_number=3,
            content_type=ContentType.HEADING,
            content="2. Conclusion",
            parser="test",
        ),
        DocumentElement(
            source="test.pdf",
            page_number=3,
            content_type=ContentType.TEXT,
            content="The system provides evidence-based answers.",
            parser="test",
        ),
    ]

    chunks = chunker.chunk(elements)

    print(f"Total elements: {len(elements)}")
    print(f"Total chunks: {len(chunks)}")

    for index, chunk in enumerate(chunks, start=1):
        print(f"\nChunk {index}")
        print(f"Source: {chunk.source}")
        print(f"Pages: {chunk.page_numbers}")
        print(f"Types: {chunk.content_types}")
        print(f"Section: {chunk.metadata['section_title']}")
        print(f"Length: {len(chunk.content)}")
        print(f"Content:\n{chunk.content}")

    assert len(chunks) == 4
    assert chunks[0].metadata["element_count"] == 2
    assert chunks[1].content_types == ["table"]
    assert chunks[2].content_types == ["image"]
    assert chunks[3].metadata["section_title"] == "2. Conclusion"
    assert chunks[3].page_numbers == [3]

def test_empty_elements():
    chunker = StructureAwareChunker()

    chunks = chunker.chunk([])

    assert chunks == []

    print("PASSED: Empty elements")

def test_buffer_overflow():
    chunker = StructureAwareChunker(
        max_chunk_size=100,
        chunk_overlap=20,
    )

    elements = [
        DocumentElement(
            source="test.pdf",
            page_number=1,
            content_type=ContentType.TEXT,
            content="A" * 60,
            parser="test",
        ),
        DocumentElement(
            source="test.pdf",
            page_number=2,
            content_type=ContentType.TEXT,
            content="B" * 60,
            parser="test",
        ),
    ]

    chunks = chunker.chunk(elements)

    assert len(chunks) == 2
    assert chunks[0].content == "A" * 60
    assert chunks[1].content == "B" * 60
    assert chunks[0].page_numbers == [1]
    assert chunks[1].page_numbers == [2]

    print("PASSED: Buffer overflow")

def test_oversized_element():
    chunker = StructureAwareChunker(
        max_chunk_size=100,
        chunk_overlap=20,
    )

    element = DocumentElement(
        source="test.pdf",
        page_number=5,
        content_type=ContentType.TEXT,
        content="A" * 250,
        parser="test",
    )

    chunks = chunker.chunk([element])

    assert len(chunks) == 3

    assert all(
        len(chunk.content) <= 100
        for chunk in chunks
    )

    assert all(
        chunk.page_numbers == [5]
        for chunk in chunks
    )

    assert all(
        chunk.source == "test.pdf"
        for chunk in chunks
    )

    assert element.content == "A" * 250

    print("PASSED: Oversized element")

if __name__ == "__main__":
    test_split_text()
    test_structure_aware_chunking()
    test_empty_elements()
    test_buffer_overflow()
    test_oversized_element()

    print("\nAll chunker tests passed.")