from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from enum import StrEnum


class ContentType(StrEnum):
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    CHART = "chart"
    HEADING = "heading"
    FORMULA = "formula"
    CODE = "code"
    LIST = "list"
    CAPTION = "caption"
    UNKNOWN = "unknown"


@dataclass
class DocumentElement:
    """Represent an extracted element from a document."""

    source: str
    page_number: int
    content_type: ContentType
    content: str
    parser: str
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseParser(ABC):
    """Define a common interface for document parsers."""

    @abstractmethod
    def parse(self, file_path: Path) -> list[DocumentElement]:
        """Parse a document into structured elements."""
        pass


if __name__ == "__main__":
    # Test DocumentElement
    element = DocumentElement(
        source="normal.pdf",
        page_number=1,
        content_type=ContentType.TEXT,
        content="Employees receive 24 days of annual leave.",
        parser="pymupdf"
    )

    print(element)

    # Test ContentType
    print(type(element.content_type))
    print(element.content_type.value)

    # Test abstract class
    try:
        parser = BaseParser()
    except TypeError as e:
        print(e)