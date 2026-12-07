import numpy as np
from sentence_transformers import SentenceTransformer
from .chunker import DocumentChunk

class EmbeddingService:
    """Generate semantic embeddings for documents and queries."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.device = device

        self.model = SentenceTransformer(
            model_name,
            device=device,
        )

        self.embedding_dimension = (
            self.model.get_embedding_dimension()
        )

        if self.embedding_dimension is None:
            raise ValueError("Unable to determine embedding dimension")

    def encode_text(self, text: str) -> np.ndarray:
        """Convert a single text into a normalized embedding."""

        if not text.strip():
            raise ValueError("Text cannot be empty")

        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return embedding

    def encode_texts(
        self,
        texts: list[str],
        batch_size: int = 8,
    ) -> np.ndarray:
        """Convert multiple texts into normalized embeddings."""

        if batch_size <= 0:
            raise ValueError("Batch size must be positive")

        if not texts:
            return np.empty(
                (0, self.embedding_dimension),
                dtype=np.float32,
            )

        if any(not text.strip() for text in texts):
            raise ValueError("Texts cannot contain empty strings")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        return embeddings

    def encode_chunks(
        self,
        chunks: list[DocumentChunk],
        batch_size: int = 8,
    ) -> np.ndarray:
        """Generate embeddings for document chunks."""

        texts = [chunk.content for chunk in chunks]

        return self.encode_texts(
            texts,
            batch_size=batch_size,
        )

    def encode_query(self, query: str) -> np.ndarray:
      """Generate a normalized embedding for a user query."""
      return self.encode_text(query)

    def compute_similarity(
        self,
        query_embedding: np.ndarray,
        document_embeddings: np.ndarray,
    ) -> np.ndarray:
        """Compute cosine similarities for normalized embeddings."""

        return document_embeddings @ query_embedding