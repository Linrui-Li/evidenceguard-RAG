from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.app.rag.chunker import DocumentChunk
from backend.app.rag.reranker import RerankResult
from backend.app.rag.generation_types import (
    EvidenceItem,
    PromptPackage,
    LLMServiceError,
    OutputValidationError,
)
from backend.app.rag.llm_service import LLMService


@pytest.fixture
def prompt():
    """Create a valid prompt with document evidence."""

    chunk = DocumentChunk(
        chunk_id="chunk-1",
        source="normal.pdf",
        page_numbers=[1],
        content="Employees receive 24 days of annual leave.",
        content_types=["text"],
    )

    result = RerankResult(
        chunk=chunk,
        score=0.98,
        rank=1,
        retrieval_score=0.03,
        retrieval_rank=1,
    )

    return PromptPackage(
        system_prompt="Answer using document evidence.",
        user_prompt="How many days of annual leave?",
        evidence=[
            EvidenceItem(
                citation_id=1,
                result=result,
            )
        ],
    )


@pytest.fixture
def service():
    """Create an LLM service with a mocked Ollama client."""

    return LLMService(client=Mock())


def create_response(content, done_reason="stop"):
    """Simulate a completed Ollama response."""

    return SimpleNamespace(
        done=True,
        done_reason=done_reason,
        message=SimpleNamespace(
            content=content,
        ),
    )


def test_successful_generation(service, prompt):
    """Ensure a valid model response is parsed correctly."""

    service.client.chat.return_value = create_response(
        '{"answerable": true, '
        '"answer": "24 days. [1]", '
        '"citation_ids": [1]}'
    )

    output = service.generate(prompt)

    assert output.answerable is True
    assert output.answer == "24 days. [1]"
    assert output.citation_ids == [1]

    service.client.chat.assert_called_once()

    arguments = service.client.chat.call_args.kwargs

    assert arguments["model"] == "mistral:latest"
    assert arguments["stream"] is False
    assert arguments["format"]["type"] == "object"
    assert arguments["messages"][0]["content"] == prompt.system_prompt
    assert arguments["messages"][1]["content"] == prompt.user_prompt


def test_invalid_json(service, prompt):
    """Ensure malformed JSON is rejected."""

    service.client.chat.return_value = create_response(
        "This is not valid JSON."
    )

    with pytest.raises(OutputValidationError):
        service.generate(prompt)


def test_invalid_field_type(service, prompt):
    """Ensure invalid citation ID types are rejected."""

    service.client.chat.return_value = create_response(
        '{"answerable": true, '
        '"answer": "24 days.", '
        '"citation_ids": ["1"]}'
    )

    with pytest.raises(OutputValidationError):
        service.generate(prompt)


def test_connection_failure(service, prompt):
    """Ensure connection failures become service errors."""

    service.client.chat.side_effect = ConnectionError(
        "Ollama is unavailable"
    )

    with pytest.raises(LLMServiceError) as exc_info:
        service.generate(prompt)

    assert isinstance(
        exc_info.value.__cause__,
        ConnectionError,
    )


def test_truncated_response(service, prompt):
    """Ensure truncated model responses are rejected."""

    service.client.chat.return_value = create_response(
        '{"answerable": true, '
        '"answer": "24 days.", '
        '"citation_ids": [1]}',
        done_reason="length",
    )

    with pytest.raises(OutputValidationError):
        service.generate(prompt)