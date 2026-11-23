from pathlib import Path

from backend.app.rag.document_processor import DocumentProcessor
from backend.app.rag.parsers.base_parser import ContentType


processor = DocumentProcessor()

elements = processor.process(
    Path("sample_documents/charts.pdf")
)

print(f"\nTotal elements: {len(elements)}")

for element in elements:
    print("\nType:", element.content_type)
    print("Content:", element.content)

    if element.content_type == ContentType.IMAGE:
        print(
            "Image analysis:",
            element.metadata["image_analysis"]
        )