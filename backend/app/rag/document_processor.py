from pathlib import Path

from .parsers.docling_parser import DoclingParser
from .parsers.base_parser import ContentType
from .image_analyzer import ImageAnalyzer


class DocumentProcessor:
    """Coordinate document parsing and image analysis."""

    def __init__(self):
        self.parser = DoclingParser()
        self.image_analyzer = ImageAnalyzer()

    def process(self, file_path: Path):
        elements = self.parser.parse(file_path)

        for element in elements:
            if element.content_type != ContentType.IMAGE:
                continue

            image_path = Path(element.metadata["image_path"])

            # Analyze the extracted image
            analysis = self.image_analyzer.analyze(image_path)

            # Preserve the structured analysis
            element.metadata["image_analysis"] = analysis

            # Create searchable text from the analysis
            element.content = (
                f"Image type: {analysis.get('image_type', 'unknown')}. "
                f"Title: {analysis.get('title', '')}. "
                f"Description: {analysis.get('description', '')}. "
                f"Units: {analysis.get('units', '')}. "
                f"Extracted values: {analysis.get('extracted_values', {})}."
            )

        return elements