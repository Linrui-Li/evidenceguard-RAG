from pathlib import Path

from backend.app.rag.document_processor import DocumentProcessor
from backend.app.rag.chunker import StructureAwareChunker
from backend.app.rag.embedding import EmbeddingService
from backend.app.rag.retriever import DenseRetriever


def test_retrieval_pipeline():
    # Arrange
    file_path = Path("sample_documents/normal.pdf")

    processor = DocumentProcessor()

    chunker = StructureAwareChunker(
        max_chunk_size=1000,
        chunk_overlap=150,
    )

    service = EmbeddingService()
    retriever = DenseRetriever(service)

    query = "How many days of annual leave do I get?"

    # Act: Parse the document
    elements = processor.process(file_path)

    # Act: Create document chunks
    chunks = chunker.chunk(elements)

    # Act: Generate document embeddings
    document_embeddings = service.encode_chunks(chunks)

    # Act: Retrieve relevant chunks
    results = retriever.retrieve(
        query=query,
        chunks=chunks,
        document_embeddings=document_embeddings,
        top_k=3,
    )

    # Assert
    assert len(elements) > 0
    assert len(chunks) > 0

    assert document_embeddings.shape == (
        len(chunks),
        service.embedding_dimension,
    )

    assert len(results) == min(3, len(chunks))

    assert "24 days" in results[0].chunk.content

    assert results[0].chunk.source == "normal.pdf"

    assert 1 in results[0].chunk.page_numbers

    # Display pipeline information
    print(f"Document: {file_path.name}")
    print(f"Number of elements: {len(elements)}")
    print(f"Number of chunks: {len(chunks)}")
    print(f"Embedding shape: {document_embeddings.shape}")
    print(f"Query: {query}")
    print()

    for result in results:
        print(f"Rank: {result.rank}")
        print(f"Score: {result.score:.4f}")
        print(f"Source: {result.chunk.source}")
        print(f"Pages: {result.chunk.page_numbers}")
        print(f"Content: {result.chunk.content}")
        print("-" * 60)

    print("PASSED: Retrieval pipeline")


if __name__ == "__main__":
    test_retrieval_pipeline()