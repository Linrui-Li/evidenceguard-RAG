
from pathlib import Path

from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
)
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.datamodel.accelerator_options import (
    AcceleratorOptions,
    AcceleratorDevice,
)

from .base_parser import BaseParser, DocumentElement, ContentType


LABEL_MAP = {
    "text": ContentType.TEXT,
    "section_header": ContentType.HEADING,
    "title": ContentType.HEADING,
    "table": ContentType.TABLE,
    "picture": ContentType.IMAGE,
    "list_item": ContentType.LIST,
    "formula": ContentType.FORMULA,
    "code": ContentType.CODE,
    "caption": ContentType.CAPTION,
}


class DoclingParser(BaseParser):
    """Parse PDF documents using Docling."""

    def __init__(self):
        # Configure PDF parsing options
        pipeline_options = PdfPipelineOptions()

        # Force CPU execution
        pipeline_options.accelerator_options = AcceleratorOptions(
            device=AcceleratorDevice.CPU
        )

        # Enable OCR
        pipeline_options.do_ocr = True

        # Enable table structure recognition
        pipeline_options.do_table_structure = True

        # Enable picture image generation
        pipeline_options.generate_picture_images = True

        # Create the document converter
        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options
                )
            }
        )

        # Directory for extracted images
        self.image_dir = Path("extracted_images")

    def parse(self, file_path: Path) -> list[DocumentElement]:
        elements = []

        # Convert the document
        result = self.converter.convert(file_path)
        document = result.document

        # Track picture numbers for unique filenames
        picture_count = 0

        # Iterate through document elements
        for item, level in document.iterate_items():

            # Map content type
            content_type = LABEL_MAP.get(
                item.label.value,
                ContentType.UNKNOWN
            )

            # Skip elements without provenance
            if not item.prov:
                continue

            # Extract page number
            page_number = item.prov[0].page_no

            # Extract provenance information
            provenance = []

            for prov in item.prov:
                provenance.append({
                    "page_number": prov.page_no,
                    "bbox": {
                        "l": prov.bbox.l,
                        "t": prov.bbox.t,
                        "r": prov.bbox.r,
                        "b": prov.bbox.b,
                        "coord_origin": prov.bbox.coord_origin.value,
                    },
                    "charspan": list(prov.charspan),
                })

            # Prepare metadata
            metadata = {
                "original_label": item.label.value,
                "level": level,
                "provenance": provenance,
            }

            # Extract content based on element type
            if content_type == ContentType.TABLE:

                # Export table as Markdown
                text = item.export_to_markdown(doc=document)

                # Preserve table dimensions
                metadata["num_rows"] = item.data.num_rows
                metadata["num_cols"] = item.data.num_cols

                # Preserve table cell structure
                cells = []

                for cell in item.data.table_cells:
                    cells.append({
                        "text": cell.text,
                        "row_span": cell.row_span,
                        "col_span": cell.col_span,
                        "start_row": cell.start_row_offset_idx,
                        "end_row": cell.end_row_offset_idx,
                        "start_col": cell.start_col_offset_idx,
                        "end_col": cell.end_col_offset_idx,
                        "column_header": cell.column_header,
                        "row_header": cell.row_header,
                    })

                metadata["cells"] = cells

            elif content_type == ContentType.IMAGE:

                # Retrieve the picture
                image = item.get_image(document)

                # Skip pictures that could not be extracted
                if image is None:
                    print(
                        f"Warning: Could not extract picture "
                        f"on page {page_number}"
                    )
                    continue

                # Create output directory when needed
                self.image_dir.mkdir(
                    parents=True,
                    exist_ok=True
                )

                # Generate a unique picture filename
                picture_count += 1

                image_name = (
                    f"{file_path.stem}_page{page_number}"
                    f"_picture{picture_count}.png"
                )

                image_path = self.image_dir / image_name

                # Save the extracted picture
                image.save(image_path)

                # Store image information
                metadata["image_path"] = str(image_path)
                metadata["image_width"] = image.width
                metadata["image_height"] = image.height

                # Placeholder until vision model integration
                text = (
                    f"Image extracted from {file_path.name}, "
                    f"page {page_number}. "
                    f"Saved as {image_name}. "
                    f"Visual content not yet analyzed."
                )

            else:

                # Extract text from regular document items
                text = getattr(item, "text", None)

                if not text:
                    continue

            # Create a structured document element
            element = DocumentElement(
                source=file_path.name,
                page_number=page_number,
                content_type=content_type,
                content=text,
                parser="docling",
                metadata=metadata,
            )

            elements.append(element)

        return elements


if __name__ == "__main__":

    parser = DoclingParser()

    # Test with a PDF containing charts
    file_path = Path("sample_documents/charts.pdf")

    elements = parser.parse(file_path)

    print(f"\nTotal elements: {len(elements)}")
    print("=" * 50)

    for element in elements:
        print("Source:", element.source)
        print("Page:", element.page_number)
        print("Type:", element.content_type)
        print("Parser:", element.parser)
        print("Content:")
        print(element.content)

        # Print table-specific information
        if element.content_type == ContentType.TABLE:
            print("\nTable metadata:")
            print("Rows:", element.metadata["num_rows"])
            print("Columns:", element.metadata["num_cols"])
            print("Cells:", len(element.metadata["cells"]))

            print("\nCell details:")
            for cell in element.metadata["cells"]:
                print(
                    f"Text: {cell['text']}, "
                    f"Row span: {cell['row_span']}, "
                    f"Col span: {cell['col_span']}"
                )

        # Print image-specific information
        if element.content_type == ContentType.IMAGE:
            print("\nImage metadata:")
            print("Path:", element.metadata["image_path"])
            print("Width:", element.metadata["image_width"])
            print("Height:", element.metadata["image_height"])

        print("-" * 50)
