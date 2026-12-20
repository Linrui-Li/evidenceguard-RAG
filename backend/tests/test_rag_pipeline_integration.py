import json
import re
from dataclasses import asdict
from pathlib import Path

import pytest

from backend.app.database.connection import SessionLocal
from backend.app.database.repository import (
    DocumentRepository,
    ChunkRepository,
)

from backend.app.rag.document_processor import DocumentProcessor
from backend.app.rag.chunker import StructureAwareChunker
from backend.app.rag.embedding import EmbeddingService
from backend.app.rag.database_retriever import DatabaseRetriever
from backend.app.rag.keyword_retriever import KeywordRetriever
from backend.app.rag.hybrid_retriever import HybridRetriever
from backend.app.rag.reranker import RerankerService
from backend.app.rag.retrieval_pipeline import RetrievalPipeline
from backend.app.rag.prompt_builder import PromptBuilder
from backend.app.rag.llm_service import LLMService
from backend.app.rag.citation_validator import CitationValidator
from backend.app.rag.rag_pipeline import RAGPipeline
from backend.app.rag.generation_types import REFUSAL_MESSAGE


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SAMPLE_DIRECTORY = PROJECT_ROOT / "sample_documents"

SAMPLE_FILES = [
    "normal.pdf",
    "scanned.pdf",
    "tables.pdf",
    "charts.pdf",
]


@pytest.fixture(scope="module")
def rag_environment():
    """Prepare real documents, models, repositories, and RAG services."""

    for filename in SAMPLE_FILES:
        file_path = SAMPLE_DIRECTORY / filename

        assert file_path.is_file(), (
            f"Missing sample document: {file_path}"
        )

    print("\nInitializing document processor...")

    processor = DocumentProcessor()
    chunker = StructureAwareChunker()

    processed_documents = {}

    # Process documents before loading retrieval models.
    for filename in SAMPLE_FILES:
        file_path = SAMPLE_DIRECTORY / filename

        print(f"\nProcessing {filename}...")

        elements = processor.process(file_path)
        chunks = chunker.chunk(elements)

        assert elements, f"No elements extracted from {filename}"
        assert chunks, f"No chunks created from {filename}"

        processed_documents[filename] = chunks

        print(
            f"{filename}: "
            f"{len(elements)} elements, "
            f"{len(chunks)} chunks"
        )

    print("\nInitializing embedding model...")

    embedding_service = EmbeddingService()

    print("Initializing reranker model...")

    reranker = RerankerService()

    session = SessionLocal()

    try:
        document_repository = DocumentRepository(session)
        chunk_repository = ChunkRepository(session)

        document_ids = {}

        # Store all test documents in one uncommitted transaction.
        for filename, chunks in processed_documents.items():
            file_path = SAMPLE_DIRECTORY / filename

            print(f"\nEmbedding and storing {filename}...")

            embeddings = embedding_service.encode_chunks(chunks)

            document = document_repository.create_document(
                filename=filename,
                file_path=str(file_path),
                status="processing",
            )

            chunk_repository.save_chunks(
                document_id=document.id,
                chunks=chunks,
                embeddings=embeddings,
            )

            document_repository.update_status(
                document.id,
                "completed",
            )

            document_ids[filename] = document.id

            print(
                f"Stored {len(chunks)} chunks "
                f"for {filename}"
            )

        dense_retriever = DatabaseRetriever(
            embedding_service=embedding_service,
            chunk_repository=chunk_repository,
        )

        keyword_retriever = KeywordRetriever(
            chunk_repository=chunk_repository,
        )

        hybrid_retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            keyword_retriever=keyword_retriever,
        )

        retrieval_pipeline = RetrievalPipeline(
            hybrid_retriever=hybrid_retriever,
            reranker=reranker,
        )

        pipeline = RAGPipeline(
            retrieval_pipeline=retrieval_pipeline,
            prompt_builder=PromptBuilder(),
            llm_service=LLMService(),
            citation_validator=CitationValidator(),
        )

        yield pipeline, document_ids

    finally:
        session.rollback()
        session.close()

        print("\nTest database transaction rolled back.")


def print_response(response):
    """Print the complete response for manual inspection."""

    print(
        json.dumps(
            asdict(response),
            indent=2,
            ensure_ascii=False,
        )
    )


def assert_grounded_response(response, filename):
    """Check answer status and citation source integrity."""

    assert response.is_answered, (
        f"Expected an answer, received {response.status}: "
        f"{response.answer}; error_code={response.error_code}"
    )

    assert response.answer.strip()
    assert response.error_code is None
    assert response.has_citations

    assert response.metrics.candidate_count > 0
    assert response.metrics.retrieved_evidence_count > 0
    assert response.metrics.evidence_count > 0

    assert response.metrics.citation_count == len(
        response.citations
    )

    inline_ids = {
        int(value)
        for value in re.findall(
            r"\[([0-9]+)\]",
            response.answer,
        )
    }

    citation_ids = {
        citation.citation_id
        for citation in response.citations
    }

    assert inline_ids == citation_ids

    for citation in response.citations:
        assert citation.source == filename
        assert citation.chunk_id
        assert citation.content.strip()
        assert citation.page_numbers
        assert all(
            page >= 1
            for page in citation.page_numbers
        )
        assert 0.0 <= citation.relevance_score <= 1.0


def test_normal_pdf_question(rag_environment):
    """Answer a question using a standard text PDF."""

    pipeline, document_ids = rag_environment

    response = pipeline.answer(
        query=(
            "How many days of paid annual leave "
            "do full-time employees receive per year?"
        ),
        document_id=document_ids["normal.pdf"],
    )

    print_response(response)

    assert_grounded_response(response, "normal.pdf")

    assert re.search(
        r"\b24\s+days\b",
        response.answer,
        re.IGNORECASE,
    )

    assert any(
        "24 days" in citation.content
        and 1 in citation.page_numbers
        for citation in response.citations
    )


def test_scanned_pdf_question(rag_environment):
    """Answer a question using OCR-extracted document content."""

    pipeline, document_ids = rag_environment

    response = pipeline.answer(
        query="What is the asset ID in the inspection record?",
        document_id=document_ids["scanned.pdf"],
    )

    print_response(response)

    assert_grounded_response(response, "scanned.pdf")

    assert re.search(
        r"\bNS[\s\-–—]?042\b",
        response.answer,
        re.IGNORECASE,
    )

    assert any(
        re.search(
            r"\bNS[\s\-–—]?042\b",
            citation.content,
            re.IGNORECASE,
        )
        for citation in response.citations
    )


def test_table_pdf_question(rag_environment):
    """Answer a financial question using extracted table evidence."""

    pipeline, document_ids = rag_environment

    response = pipeline.answer(
        query=(
            "What was the revenue of the Solar department "
            "in 2026? Include the currency and units."
        ),
        document_id=document_ids["tables.pdf"],
    )

    print_response(response)

    assert_grounded_response(response, "tables.pdf")

    normalized_answer = (
        response.answer.lower()
        .replace(",", "")
    )

    full_amount = bool(
        re.search(
            r"\b150000(?:\.0+)?\b",
            normalized_answer,
        )
    )

    thousand_amount = bool(
        re.search(
            r"\b150(?:\.0+)?\b",
            normalized_answer,
        )
    ) and (
        "thousand" in normalized_answer
        or bool(
            re.search(
                r"\b150\s*k\b",
                normalized_answer,
            )
        )
    )

    assert full_amount or thousand_amount

    assert (
        "aud" in normalized_answer
        or "australian dollar" in normalized_answer
        or "a$" in normalized_answer
    )

    assert any(
        "table" in citation.content_types
        and "150" in citation.content
        and "solar" in citation.content.lower()
        for citation in response.citations
    )


def test_chart_pdf_question(rag_environment):
    """Answer a question using multimodal chart evidence."""

    pipeline, document_ids = rag_environment

    response = pipeline.answer(
        query="Which quarter has the highest value in the chart?",
        document_id=document_ids["charts.pdf"],
    )

    print_response(response)

    assert_grounded_response(response, "charts.pdf")

    assert re.search(
        r"\bQ\s*4\b|\bquarter\s*4\b|\bfourth quarter\b",
        response.answer,
        re.IGNORECASE,
    )

    assert any(
        "image" in citation.content_types
        or "chart" in citation.content_types
        for citation in response.citations
    )


def test_unanswerable_question(rag_environment):
    """Ensure unrelated questions are refused."""

    pipeline, document_ids = rag_environment

    response = pipeline.answer(
        query="What is the boiling point of mercury?",
        document_id=document_ids["normal.pdf"],
    )

    print_response(response)

    assert response.is_refused
    assert not response.has_error

    assert response.answer == REFUSAL_MESSAGE
    assert response.citations == []
    assert response.error_code is None

    assert response.metrics.citation_count == 0