
from contextlib import contextmanager
from threading import RLock
from typing import Iterator

from ..rag.document_processor import DocumentProcessor
from ..rag.embedding import EmbeddingService
from ..rag.reranker import RerankerService
from ..rag.llm_service import LLMService


class ModelManager:
    """Manage shared model instances and inference access."""

    def __init__(self) -> None:
        self._lock = RLock()

        self._document_processor: DocumentProcessor | None = None
        self._embedding_service: EmbeddingService | None = None
        self._reranker_service: RerankerService | None = None
        self._llm_service: LLMService | None = None

    @property
    def document_processor(self) -> DocumentProcessor:
        """Lazily initialize the document processing pipeline."""

        with self._lock:
            if self._document_processor is None:
                self._document_processor = DocumentProcessor()

            return self._document_processor

    @property
    def embedding_service(self) -> EmbeddingService:
        """Lazily initialize the shared embedding model."""

        with self._lock:
            if self._embedding_service is None:
                self._embedding_service = EmbeddingService()

            return self._embedding_service

    @property
    def reranker_service(self) -> RerankerService:
        """Lazily initialize the shared reranking model."""

        with self._lock:
            if self._reranker_service is None:
                self._reranker_service = RerankerService()

            return self._reranker_service

    @property
    def llm_service(self) -> LLMService:
        """Lazily initialize the shared Ollama client."""

        with self._lock:
            if self._llm_service is None:
                self._llm_service = LLMService()

            return self._llm_service

    @contextmanager
    def inference_session(self) -> Iterator[None]:
        """Serialize model operations within the current process."""

        with self._lock:
            yield

    def get_model_status(self) -> dict[str, bool]:
        """Report which service instances have been initialized."""

        with self._lock:
            return {
                "document_processor": (
                    self._document_processor is not None
                ),
                "embedding_service": (
                    self._embedding_service is not None
                ),
                "reranker_service": (
                    self._reranker_service is not None
                ),
                "llm_service": (
                    self._llm_service is not None
                ),
            }


model_manager = ModelManager()
