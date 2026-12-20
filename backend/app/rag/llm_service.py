import json
from math import isfinite
from typing import Any

from ollama import Client

from .generation_types import (
    LLMOutput,
    LLMServiceError,
    OutputValidationError,
    PromptPackage,
)


class LLMService:
    """Generate structured responses using an Ollama language model."""

    def __init__(
        self,
        model_name: str = "mistral:latest",
        host: str = "http://localhost:11434",
        timeout: float = 180.0,
        temperature: float = 0.0,
        num_ctx: int = 8192,
        num_predict: int = 1024,
        keep_alive: int | str = 0,
        client: Client | None = None,
    ):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Model name cannot be empty")

        if not isinstance(host, str) or not host.strip():
            raise ValueError("Host cannot be empty")

        self._validate_positive_number(timeout, "timeout")
        self._validate_temperature(temperature)
        self._validate_positive_integer(num_ctx, "num_ctx")
        self._validate_positive_integer(num_predict, "num_predict")

        if num_predict >= num_ctx:
            raise ValueError("num_predict must be smaller than num_ctx")

        if (
            isinstance(keep_alive, bool)
            or not isinstance(keep_alive, (int, str))
            or (
                isinstance(keep_alive, str)
                and not keep_alive.strip()
            )
        ):
            raise ValueError("Invalid keep_alive value")

        self.model_name = model_name.strip()
        self.host = host.strip()
        self.timeout = timeout
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.keep_alive = keep_alive

        self.client = (
            client
            if client is not None
            else Client(
                host=self.host,
                timeout=self.timeout,
            )
        )

    @staticmethod
    def _validate_positive_integer(
        value: int,
        name: str,
    ) -> None:
        """Validate positive integer configuration values."""

        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")

        if value <= 0:
            raise ValueError(f"{name} must be positive")

    @staticmethod
    def _validate_positive_number(
        value: float,
        name: str,
    ) -> None:
        """Validate positive and finite numeric values."""

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or value <= 0
        ):
            raise ValueError(
                f"{name} must be a positive finite number"
            )

    @staticmethod
    def _validate_temperature(temperature: float) -> None:
        """Validate the generation temperature."""

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not isfinite(temperature)
            or not 0.0 <= temperature <= 2.0
        ):
            raise ValueError(
                "temperature must be between 0 and 2"
            )

    @staticmethod
    def _build_output_schema() -> dict[str, Any]:
        """Build the JSON schema for structured generation."""

        return {
            "type": "object",
            "properties": {
                "answerable": {
                    "type": "boolean"
                },
                "answer": {
                    "type": "string"
                },
                "citation_ids": {
                    "type": "array",
                    "items": {
                        "type": "integer",
                        "minimum": 1,
                    },
                    "uniqueItems": True,
                },
            },
            "required": [
                "answerable",
                "answer",
                "citation_ids",
            ],
            "additionalProperties": False,
        }

    @staticmethod
    def _reject_duplicate_keys(
        pairs: list[tuple[str, Any]],
    ) -> dict[str, Any]:
        """Reject JSON objects containing duplicate keys."""

        result: dict[str, Any] = {}

        for key, value in pairs:
            if key in result:
                raise OutputValidationError(
                    f"Duplicate JSON field: {key}"
                )

            result[key] = value

        return result

    @staticmethod
    def _reject_invalid_constant(value: str) -> None:
        """Reject non-standard JSON numeric constants."""

        raise OutputValidationError(
            f"Invalid JSON constant: {value}"
        )

    @classmethod
    def _parse_output(cls, raw_content: str) -> LLMOutput:
        """Parse and independently validate the LLM response."""

        if (
            not isinstance(raw_content, str)
            or not raw_content.strip()
        ):
            raise OutputValidationError(
                "LLM returned an empty response"
            )

        try:
            data = json.loads(
                raw_content,
                object_pairs_hook=cls._reject_duplicate_keys,
                parse_constant=cls._reject_invalid_constant,
            )
        except json.JSONDecodeError as exc:
            raise OutputValidationError(
                "LLM returned invalid JSON"
            ) from exc

        if not isinstance(data, dict):
            raise OutputValidationError(
                "LLM output must be a JSON object"
            )

        required_fields = {
            "answerable",
            "answer",
            "citation_ids",
        }

        if set(data.keys()) != required_fields:
            raise OutputValidationError(
                "LLM output contains missing or unexpected fields"
            )

        answerable = data["answerable"]
        answer = data["answer"]
        citation_ids = data["citation_ids"]

        if not isinstance(answerable, bool):
            raise OutputValidationError(
                "answerable must be a boolean"
            )

        if not isinstance(answer, str):
            raise OutputValidationError(
                "answer must be a string"
            )

        if not isinstance(citation_ids, list):
            raise OutputValidationError(
                "citation_ids must be a list"
            )

        for citation_id in citation_ids:
            if (
                isinstance(citation_id, bool)
                or not isinstance(citation_id, int)
                or citation_id <= 0
            ):
                raise OutputValidationError(
                    "Citation IDs must be positive integers"
                )

        if len(citation_ids) != len(set(citation_ids)):
            raise OutputValidationError(
                "Citation IDs must be unique"
            )

        return LLMOutput(
            answerable=answerable,
            answer=answer.strip(),
            citation_ids=citation_ids,
        )

    def generate(
        self,
        prompt: PromptPackage,
    ) -> LLMOutput:
        """Generate and validate a structured LLM response."""

        if not prompt.system_prompt.strip():
            raise ValueError("System prompt cannot be empty")

        if not prompt.user_prompt.strip():
            raise ValueError("User prompt cannot be empty")

        if not prompt.has_evidence:
            raise ValueError(
                "Generation requires at least one evidence item"
            )

        messages = [
            {
                "role": "system",
                "content": prompt.system_prompt,
            },
            {
                "role": "user",
                "content": prompt.user_prompt,
            },
        ]

        try:
            response = self.client.chat(
                model=self.model_name,
                messages=messages,
                format=self._build_output_schema(),
                options={
                    "temperature": self.temperature,
                    "num_ctx": self.num_ctx,
                    "num_predict": self.num_predict,
                },
                stream=False,
                keep_alive=self.keep_alive,
            )
        except Exception as exc:
            raise LLMServiceError(
                "Failed to communicate with the Ollama model"
            ) from exc

        if response.done is not True:
            raise OutputValidationError(
                "LLM generation did not complete"
            )

        if response.done_reason == "length":
            raise OutputValidationError(
                "LLM response exceeded the generation limit"
            )

        return self._parse_output(
            response.message.content
        )