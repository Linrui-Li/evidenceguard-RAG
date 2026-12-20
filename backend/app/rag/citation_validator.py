import re

from .generation_types import (
    Citation,
    CitationValidationError,
    EvidenceItem,
    LLMOutput,
    OutputValidationError,
    PromptPackage,
    REFUSAL_MESSAGE,
)


class CitationValidator:
    """Validate generated citations and resolve document sources."""

    INLINE_CITATION_PATTERN = re.compile(
        r"\[([0-9]+)\]"
    )

    @staticmethod
    def _validate_citation_ids(
        citation_ids: list[int],
    ) -> None:
        """Validate citation ID types, values, and uniqueness."""

        if not isinstance(citation_ids, list):
            raise CitationValidationError(
                "Citation IDs must be a list"
            )

        for citation_id in citation_ids:
            if (
                isinstance(citation_id, bool)
                or not isinstance(citation_id, int)
                or citation_id <= 0
            ):
                raise CitationValidationError(
                    "Citation IDs must be positive integers"
                )

        if len(citation_ids) != len(set(citation_ids)):
            raise CitationValidationError(
                "Duplicate citation IDs are not allowed"
            )

    @classmethod
    def _build_evidence_map(
        cls,
        prompt: PromptPackage,
    ) -> dict[int, EvidenceItem]:
        """Map citation IDs to the evidence supplied to the LLM."""

        citation_ids = [
            item.citation_id
            for item in prompt.evidence
        ]

        cls._validate_citation_ids(citation_ids)

        return {
            item.citation_id: item
            for item in prompt.evidence
        }

    @classmethod
    def _extract_inline_citations(
        cls,
        answer: str,
    ) -> list[int]:
        """Extract numeric citation markers from an answer."""

        return [
            int(match)
            for match in cls.INLINE_CITATION_PATTERN.findall(
                answer
            )
        ]

    @staticmethod
    def _build_citation(
        item: EvidenceItem,
    ) -> Citation:
        """Resolve citation metadata from the original chunk."""

        result = item.result
        chunk = result.chunk

        section_title = chunk.metadata.get(
            "section_title",
            "",
        )

        if not isinstance(section_title, str):
            section_title = ""

        return Citation(
            citation_id=item.citation_id,
            chunk_id=chunk.chunk_id,
            source=chunk.source,
            page_numbers=list(chunk.page_numbers),
            section_title=section_title,
            content=chunk.content,
            content_types=list(chunk.content_types),
            relevance_score=result.score,
            retrieval_score=result.retrieval_score,
            retrieval_rank=result.retrieval_rank,
            rerank_rank=result.rank,
        )

    def validate(
        self,
        output: LLMOutput,
        prompt: PromptPackage,
    ) -> tuple[str, list[Citation]]:
        """Validate an answer and resolve its supporting citations."""

        if not isinstance(output.answerable, bool):
            raise OutputValidationError(
                "answerable must be a boolean"
            )

        if not isinstance(output.answer, str):
            raise OutputValidationError(
                "Answer must be a string"
            )

        self._validate_citation_ids(
            output.citation_ids
        )

        answer = output.answer.strip()

        inline_ids = self._extract_inline_citations(
            answer
        )

        if not output.answerable:
            if output.citation_ids or inline_ids:
                raise CitationValidationError(
                    "An insufficient-evidence response "
                    "must not contain citations"
                )

            return REFUSAL_MESSAGE, []

        if not answer:
            raise OutputValidationError(
                "An answerable response must contain an answer"
            )

        if not output.citation_ids:
            raise CitationValidationError(
                "An answerable response must contain citations"
            )

        evidence_map = self._build_evidence_map(
            prompt
        )

        valid_ids = set(evidence_map.keys())
        declared_ids = set(output.citation_ids)

        unknown_ids = declared_ids - valid_ids

        if unknown_ids:
            raise CitationValidationError(
                f"Unknown citation IDs: {sorted(unknown_ids)}"
            )

        if inline_ids:
            inline_id_set = set(inline_ids)

            unknown_inline_ids = inline_id_set - valid_ids

            if unknown_inline_ids:
                raise CitationValidationError(
                    "Unknown inline citation IDs: "
                    f"{sorted(unknown_inline_ids)}"
                )

            if inline_id_set != declared_ids:
                raise CitationValidationError(
                    "Inline citations do not match "
                    "the declared citation IDs"
                )

            ordered_ids = list(
                dict.fromkeys(inline_ids)
            )

        else:
            ordered_ids = list(output.citation_ids)

            citation_suffix = " ".join(
                f"[{citation_id}]"
                for citation_id in ordered_ids
            )

            answer = f"{answer} {citation_suffix}"

        citations = [
            self._build_citation(
                evidence_map[citation_id]
            )
            for citation_id in ordered_ids
        ]

        return answer, citations