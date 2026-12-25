
from sqlalchemy.orm import Session

from ..database.repository import (
    DocumentRepository,
    ChunkRepository,
)
from ..rag.database_retriever import DatabaseRetriever
from ..rag.keyword_retriever import KeywordRetriever
from ..rag.hybrid_retriever import HybridRetriever
from ..rag.retrieval_pipeline import RetrievalPipeline
from ..rag.prompt_builder import PromptBuilder
from ..rag.citation_validator import CitationValidator
from ..rag.rag_pipeline import RAGPipeline
from ..schemas.chat import ChatRequest, ChatResponse
from .document_service import (
    DocumentNotFoundError,
    DocumentConflictError,
)
from .model_manager import ModelManager


class ChatService:
    """Provide evidence-grounded document question answering."""

    def __init__(
        self,
        session: Session,
        model_manager: ModelManager,
    ) -> None:
        self.session = session
        self.model_manager = model_manager

        self.document_repository = DocumentRepository(session)
        self.chunk_repository = ChunkRepository(session)

    def _validate_document(
        self,
        request: ChatRequest,
    ) -> None:
        """Validate the selected document before retrieval."""

        if request.document_id is None:
            return

        document = self.document_repository.get_document(
            request.document_id
        )

        if document is None:
            raise DocumentNotFoundError(
                "Document not found."
            )

        if document.status != "completed":
            raise DocumentConflictError(
                "The selected document is not ready for questioning."
            )

    def _build_pipeline(self) -> RAGPipeline:
        """Build a request-scoped RAG pipeline using shared models."""

        dense_retriever = DatabaseRetriever(
            embedding_service=self.model_manager.embedding_service,
            chunk_repository=self.chunk_repository,
        )

        keyword_retriever = KeywordRetriever(
            chunk_repository=self.chunk_repository,
        )

        hybrid_retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            keyword_retriever=keyword_retriever,
        )

        retrieval_pipeline = RetrievalPipeline(
            hybrid_retriever=hybrid_retriever,
            reranker=self.model_manager.reranker_service,
        )

        return RAGPipeline(
            retrieval_pipeline=retrieval_pipeline,
            prompt_builder=PromptBuilder(),
            llm_service=self.model_manager.llm_service,
            citation_validator=CitationValidator(),
        )

    def answer(
        self,
        request: ChatRequest,
    ) -> ChatResponse:
        """Generate an answer supported by document evidence."""

        with self.model_manager.inference_session():
            self._validate_document(request)

            pipeline = self._build_pipeline()

            response = pipeline.answer(
                query=request.query,
                document_id=request.document_id,
                top_k=request.top_k,
            )

        return ChatResponse.model_validate(response)
