from pathlib import Path
import pymupdf
from .base_parser import BaseParser, DocumentElement, ContentType

class PyMuPDFParser(BaseParser):
    """Extract text from PDF documents using PyMuPDF."""

    def parse(self, file_path: Path) -> list[DocumentElement]:
        elements = []

        with pymupdf.open(file_path) as doc:
            for page in doc:
                text = page.get_text().strip()

                if not text:
                    continue

                element = DocumentElement(
                    source=file_path.name,
                    page_number=page.number + 1,
                    content_type=ContentType.TEXT,
                    content=text,
                    parser="pymupdf"
                )

                elements.append(element)

        return elements

if __name__ == "__main__":
    parser = PyMuPDFParser()

    file_path = Path("sample_documents/scanned.pdf")

    elements = parser.parse(file_path)

    print(f"Total elements: {len(elements)}")

    for element in elements:
        print(f"\nSource: {element.source}")
        print(f"Page: {element.page_number}")
        print(f"Type: {element.content_type}")
        print(f"Parser: {element.parser}")
        print(f"Content:\n{element.content}")
        print("-" * 50)