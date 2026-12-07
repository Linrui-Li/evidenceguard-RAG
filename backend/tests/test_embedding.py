import numpy as np
from backend.app.rag.embedding import EmbeddingService
from backend.app.rag.chunker import DocumentChunk

def test_model_initialization():
    # Arrange
    model_name = "BAAI/bge-m3"
    device = "cpu"

    # Act
    service = EmbeddingService(
        model_name=model_name,
        device=device,
    )

    # Assert
    assert service.model is not None
    assert service.model_name == model_name
    assert service.embedding_dimension == 1024

    print(f"Model: {service.model_name}")
    print(f"Device: {service.device}")
    print(f"Dimension: {service.embedding_dimension}")
    print("PASSED: Model initialization")


def test_encode_text():
    # Arrange
    service = EmbeddingService()
    text = "Employees receive 24 days of annual leave."

    # Act
    embedding = service.encode_text(text)

    # Assert
    assert isinstance(embedding, np.ndarray)
    assert embedding.shape == (1024,)

    assert np.isclose(
        np.linalg.norm(embedding),
        1.0,
    )

    print(f"Text: {text}")
    print(f"Shape: {embedding.shape}")
    print(f"Data type: {embedding.dtype}")
    print(f"First 10 values: {embedding[:10]}")
    print(f"Vector norm: {np.linalg.norm(embedding)}")
    print("PASSED: Encode text")


def test_encode_texts():
    # Arrange
    service = EmbeddingService()

    texts = [
        "Employees receive 24 days of annual leave.",
        "Passwords must contain at least 14 characters.",
        "Employees may work remotely.",
    ]

    # Act
    embeddings = service.encode_texts(texts)

    # Assert
    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (3, 1024)
    assert len(embeddings) == len(texts)

    assert np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1.0,
    )

    print(f"Number of texts: {len(texts)}")
    print(f"Shape: {embeddings.shape}")
    print(f"Data type: {embeddings.dtype}")
    print(f"Vector norms: {np.linalg.norm(embeddings, axis=1)}")
    print("PASSED: Encode texts")

def test_encode_chunks():
    # Arrange
    service = EmbeddingService()

    chunks = [
        DocumentChunk(
            chunk_id="chunk-001",
            source="test.pdf",
            page_numbers=[1],
            content="Employees receive 24 days of annual leave.",
            content_types=["text"],
        ),
        DocumentChunk(
            chunk_id="chunk-002",
            source="test.pdf",
            page_numbers=[2],
            content="Passwords must contain at least 14 characters.",
            content_types=["text"],
        ),
    ]

    # Act
    embeddings = service.encode_chunks(chunks)

    # Assert
    assert isinstance(embeddings, np.ndarray)
    assert embeddings.shape == (2, 1024)
    assert len(embeddings) == len(chunks)

    assert np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1.0,
    )

    print(f"Number of chunks: {len(chunks)}")
    print(f"Shape: {embeddings.shape}")
    print(f"Vector norms: {np.linalg.norm(embeddings, axis=1)}")
    print("PASSED: Encode chunks")

def test_encode_query():
    # Arrange
    service = EmbeddingService()

    query = "How many days of annual leave do I get?"

    # Act
    embedding = service.encode_query(query)

    # Assert
    assert isinstance(embedding, np.ndarray)

    assert embedding.shape == (1024,)

    assert np.isfinite(embedding).all()

    assert np.isclose(
        np.linalg.norm(embedding),
        1.0,
    )

    print(f"Query: {query}")
    print(f"Shape: {embedding.shape}")
    print(f"Data type: {embedding.dtype}")
    print(f"Vector norm: {np.linalg.norm(embedding)}")
    print("PASSED: Encode query")

def test_compute_similarity():
    # Arrange
    service = EmbeddingService()

    texts = [
        "Employees receive 24 days of annual leave.",
        "Employees may work remotely.",
        "Passwords must contain at least 14 characters.",
    ]

    query = "How many days of annual leave do I get?"

    document_embeddings = service.encode_texts(texts)
    query_embedding = service.encode_query(query)

    # Act
    similarities = service.compute_similarity(
        query_embedding,
        document_embeddings,
    )

    # Assert
    assert isinstance(similarities, np.ndarray)
    assert similarities.shape == (3,)
    assert np.isfinite(similarities).all()
    assert np.argmax(similarities) == 0

    print(f"Query: {query}")

    for text, score in zip(texts, similarities):
        print(f"Similarity: {score:.4f}")
        print(f"Text: {text}")
        print()

    print("PASSED: Compute similarity")


if __name__ == "__main__":
    # test_encode_texts()
    # test_encode_chunks()
    # test_encode_query()
    test_compute_similarity()