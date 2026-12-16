import re
from uuid import UUID
import numpy as np
from sqlalchemy import select, func, literal_column
from sqlalchemy.orm import Session, contains_eager
from .models import Document, Chunk
from ..rag.chunker import DocumentChunk

EMBEDDING_DIMENSION = 1024
MAX_KEYWORD_TERMS = 32
VALID_DOCUMENT_STATUSES = {
    "pending",
    "processing",
    "completed",
    "failed",
}

STOP_WORDS = frozenset({
    "a", "an", "the",
    "is", "am", "are", "was", "were",
    "be", "been", "being",
    "do", "does", "did",
    "have", "has", "had",
    "can", "could", "would", "should",
    "will", "shall", "may", "might",
    "i", "me", "my", "you", "your",
    "we", "our", "they", "their",
    "he", "she", "it", "its",
    "what", "which", "who", "whom",
    "when", "where", "why", "how",
    "many", "much",
    "of", "in", "on", "at", "to",
    "for", "from", "with", "by",
    "and", "or",
    "please", "tell", "get",
})

SEARCH_CONFIG = literal_column("'simple'::regconfig")


class DocumentRepository:
    """Manage document records in the database."""

    def __init__(self, session: Session):
        self.session = session

    @staticmethod
    def _validate_status(status: str) -> None:
        """Validate the document processing status."""
        if status not in VALID_DOCUMENT_STATUSES:
            raise ValueError(
                f"Invalid document status: {status}"
            )

    def create_document(
        self,
        filename: str,
        file_path: str,
        status: str = "pending",
    ) -> Document:
        """Create a new document record."""
        if not filename.strip():
            raise ValueError("Filename cannot be empty")
        if not file_path.strip():
            raise ValueError("File path cannot be empty")
        self._validate_status(status)
        document = Document(
            filename=filename,
            file_path=file_path,
            status=status,
        )
        self.session.add(document)
        self.session.flush()
        return document

    def get_document(
        self,
        document_id: UUID,
    ) -> Document | None:
        """Retrieve a document by its ID."""
        return self.session.get(Document, document_id)

    def list_documents(self) -> list[Document]:
        """Retrieve all documents ordered by creation time."""
        statement = select(Document).order_by(
            Document.created_at.desc()
        )
        return list(
            self.session.scalars(statement).all()
        )

    def update_status(
        self,
        document_id: UUID,
        status: str,
    ) -> Document | None:
        """Update the processing status of a document."""
        self._validate_status(status)
        document = self.get_document(document_id)
        if document is None:
            return None
        document.status = status
        self.session.flush()
        return document

    def delete_document(
        self,
        document_id: UUID,
    ) -> bool:
        """Delete a document and its associated chunks."""

        document = self.get_document(document_id)
        if document is None:
            return False
        self.session.delete(document)
        self.session.flush()
        return True


class ChunkRepository:
    """Manage document chunks and retrieval operations."""

    def __init__(self, session: Session):
        self.session = session

    @staticmethod
    def _validate_embeddings(
        embeddings: np.ndarray,
        num_chunks: int,
    ) -> None:
        """Validate document embedding dimensions and values."""
        if embeddings.shape != (
            num_chunks,
            EMBEDDING_DIMENSION,
        ):
            raise ValueError(
                "Embeddings must match the number of chunks "
                f"and have {EMBEDDING_DIMENSION} dimensions"
            )
        if not np.isfinite(embeddings).all():
            raise ValueError(
                "Embeddings must contain only finite values"
            )
        if np.any(np.all(embeddings == 0, axis=1)):
            raise ValueError(
                "Embeddings cannot contain zero vectors"
            )

    @staticmethod
    def _validate_query_embedding(
        query_embedding: np.ndarray,
    ) -> None:
        """Validate the query embedding."""
        if query_embedding.shape != (EMBEDDING_DIMENSION,):
            raise ValueError(
                f"Query embedding must have "
                f"{EMBEDDING_DIMENSION} dimensions"
            )
        if not np.isfinite(query_embedding).all():
            raise ValueError(
                "Query embedding must contain only finite values"
            )
        if np.all(query_embedding == 0):
            raise ValueError(
                "Query embedding cannot be a zero vector"
            )

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        """Validate the requested number of results."""

        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ValueError("top_k must be an integer")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

    @staticmethod
    def _extract_keywords(query: str) -> list[str]:
        """Extract unique search terms from a natural language query."""

        tokens = re.findall(
            r"[^\W_]+(?:[-_][^\W_]+)*",
            query.lower(),
        )

        keywords = [
            token
            for token in tokens
            if token not in STOP_WORDS
        ]

        # Preserve meaningful searches containing only stop words.
        if not keywords:
            keywords = tokens

        # Remove duplicates while preserving the original order.
        return list(
            dict.fromkeys(keywords)
        )[:MAX_KEYWORD_TERMS]

    @staticmethod
    def _build_search_statement(
        score,
        document_id: UUID | None = None,
    ):
        """Build a shared query for completed document chunks."""

        statement = (
            select(Chunk, score)
            .join(
                Document,
                Chunk.document_id == Document.id,
            )
            .options(
                contains_eager(Chunk.document)
            )
            .where(
                Document.status == "completed"
            )
        )

        if document_id is not None:
            statement = statement.where(
                Chunk.document_id == document_id
            )

        return statement

    def save_chunks(
        self,
        document_id: UUID,
        chunks: list[DocumentChunk],
        embeddings: np.ndarray,
    ) -> list[Chunk]:
        """Store document chunks and their embeddings."""
        self._validate_embeddings(
            embeddings,
            len(chunks),
        )
        if not chunks:
            return []
        records = []
        for chunk, embedding in zip(chunks, embeddings):
            if not chunk.content.strip():
                raise ValueError(
                    "Chunk content cannot be empty"
                )
            record = Chunk(
                id=UUID(chunk.chunk_id),
                document_id=document_id,
                content=chunk.content,
                page_numbers=chunk.page_numbers,
                content_types=chunk.content_types,
                chunk_metadata=chunk.metadata,
                embedding=embedding.tolist(),
            )
            records.append(record)
        self.session.add_all(records)
        self.session.flush()
        return records

    def get_chunks_by_document(
        self,
        document_id: UUID,
    ) -> list[Chunk]:
        """Retrieve all chunks belonging to a document."""
        statement = select(Chunk).where(
            Chunk.document_id == document_id
        )
        return list(
            self.session.scalars(statement).all()
        )

    def search_similar_chunks(
        self,
        query_embedding: np.ndarray,
        top_k: int = 3,
        document_id: UUID | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Retrieve chunks using cosine similarity."""

        self._validate_top_k(top_k)
        self._validate_query_embedding(query_embedding)
        distance = Chunk.embedding.cosine_distance(
            query_embedding.tolist()
        )
        similarity = (1 - distance).label("similarity")

        statement = self._build_search_statement(
            score=similarity,
            document_id=document_id,
        )

        statement = statement.order_by(
            distance.asc(),
            Chunk.id.asc(),
        ).limit(top_k)

        rows = self.session.execute(statement).all()

        return [
            (chunk, float(score))
            for chunk, score in rows
        ]

    def search_keyword_chunks(
        self,
        query: str,
        top_k: int = 20,
        document_id: UUID | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Retrieve chunks using PostgreSQL full-text search."""

        self._validate_top_k(top_k)

        if not query.strip():
            raise ValueError("Query cannot be empty")

        keywords = self._extract_keywords(query)

        if not keywords:
            return []

        # Convert each keyword into a safe plain-text tsquery.
        ts_query = func.plainto_tsquery(
            SEARCH_CONFIG,
            keywords[0],
        )

        # Combine individual keyword queries using tsquery OR.
        for keyword in keywords[1:]:
            keyword_query = func.plainto_tsquery(
                SEARCH_CONFIG,
                keyword,
            )

            ts_query = ts_query.op("||")(keyword_query)

        # Calculate full-text relevance.
        keyword_score = func.ts_rank_cd(
            Chunk.search_vector,
            ts_query,
        ).label("keyword_score")

        statement = self._build_search_statement(
            score=keyword_score,
            document_id=document_id,
        )

        statement = (
            statement
            .where(
                Chunk.search_vector.bool_op("@@")(ts_query)
            )
            .order_by(
                keyword_score.desc(),
                Chunk.id.asc(),
            )
            .limit(top_k)
        )

        rows = self.session.execute(statement).all()
        return [
            (chunk, float(score))
            for chunk, score in rows
        ]