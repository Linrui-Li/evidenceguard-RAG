from pathlib import Path
import ollama
import json

class ImageAnalyzer:
    """Analyze document images using a vision-language model."""
    def __init__(self, model: str = "qwen2.5vl:3b"):
        self.model = model
    def analyze(self, image_path: Path) -> str:
        """Identify image type and extract relevant information."""
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        prompt = (
            "Analyze this document image and return valid JSON only. "
            "Use the following keys: "
            "image_type, title, description, units, extracted_values. "
            "For charts, extracted_values should map category names "
            "to numerical values. "
            "For other image types, use an empty object if no numerical "
            "values are present. "
            "Do not invent unclear information."
        )
        response = ollama.chat(
            format="json",
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [str(image_path.resolve())],
                }
            ],
        )
        return json.loads(response["message"]["content"])