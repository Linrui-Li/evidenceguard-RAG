from typing import Any
from uuid import uuid4
from .parsers.base_parser import DocumentElement, ContentType
from dataclasses import dataclass, field, replace

@dataclass
class DocumentChunk:
    """A searchable chunk derived from document elements."""
    chunk_id: str
    source: str
    page_numbers: list[int]
    content: str
    content_types: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

class StructureAwareChunker:
    """Split document elements into structure-aware chunks."""
    def __init__(
        self,
        max_chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ):
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be positive")

        if not 0 <= chunk_overlap < max_chunk_size:
            raise ValueError("Invalid chunk_overlap")

        self.max_chunk_size = max_chunk_size
        self.chunk_overlap = chunk_overlap

    def _create_chunk(
        self,
        elements: list[DocumentElement],
        section_title: str = "",
    ) -> DocumentChunk:
        """Create a chunk from a group of document elements."""

        content = "\n\n".join(
            element.content for element in elements
        )

        if section_title:
            content = f"{section_title}\n\n{content}"

        return DocumentChunk(
            chunk_id=str(uuid4()),
            source=elements[0].source,
            page_numbers=sorted({
                element.page_number
                for element in elements
            }),
            content=content,
            content_types=list(dict.fromkeys(
                element.content_type.value
                for element in elements
            )),
            metadata={
                "section_title": section_title,
                "element_count": len(elements),
                "elements_metadata": [
                    element.metadata
                    for element in elements
                ],
            },
        )

    def _split_text(self, text: str) -> list[str]:
        """Split long text while preserving contextual overlap."""
        text = text.strip()
        if not text:
            return []
        if len(text) <= self.max_chunk_size:
            return [text]

        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + self.max_chunk_size, text_length)

            # Prefer natural text boundaries
            if end < text_length:
                search_start = max(start + self.max_chunk_size // 2, start + self.chunk_overlap + 1,)
                for separator in ["\n\n", "\n", ". ", " "]:
                    boundary = text.rfind(
                        separator,
                        search_start,
                        end,
                    )
                    if boundary != -1:
                        end = boundary + len(separator)
                        break
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            # Stop when the end of the text is reached
            if end >= text_length:
                break
            # Move forward while preserving overlap
            start = max(
                start + 1,
                end - self.chunk_overlap,
            )
        return chunks

    def chunk(
        self,
        elements: list[DocumentElement],
    ) -> list[DocumentChunk]:
        """Convert document elements into structure-aware chunks."""

        chunks: list[DocumentChunk] = []
        buffer: list[DocumentElement] = []
        buffer_size = 0
        section_title = ""

        def flush_buffer():
            nonlocal buffer_size
            if not buffer:
                return

            chunks.append(
                self._create_chunk(buffer, section_title)
            )

            buffer.clear()
            buffer_size = 0

        for element in elements:
            # 1. Handle section headings
            if element.content_type == ContentType.HEADING:
                flush_buffer()
                section_title = element.content
                continue

            # 2. Preserve structured content as individual chunks
            if element.content_type in {
                ContentType.TABLE,
                ContentType.IMAGE,
                ContentType.CHART,
            }:
                flush_buffer()
                chunks.append(
                    self._create_chunk([element], section_title)
                )
                continue

            # 3. Split oversized text elements
            if len(element.content) > self.max_chunk_size:
                flush_buffer()
                text_parts = self._split_text(element.content)
                for part in text_parts:
                    split_element = replace(
                        element,
                        content=part,
                    )
                    chunks.append(
                        self._create_chunk(
                            [split_element],
                            section_title,
                        )
                    )
                continue

            # 4. Calculate the size including the separator
            separator_size = 2 if buffer else 0
            element_size = len(element.content)

            # 5. Flush the buffer if the new element exceeds the limit
            if buffer_size + separator_size + element_size > self.max_chunk_size:
                flush_buffer()

            # 6. Add the element to the buffer
            if buffer:
                buffer_size += 2
            buffer.append(element)
            buffer_size += element_size

        # 7. Flush any remaining elements
        flush_buffer()

        return chunks