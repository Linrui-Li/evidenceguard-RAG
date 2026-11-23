from pathlib import Path

from backend.app.rag.image_analyzer import ImageAnalyzer

analyzer = ImageAnalyzer()

result = analyzer.analyze(
    Path("extracted_images/charts_page1_picture1.png")
)

print("\nImage Type:", result["image_type"])
print("Title:", result["title"])
print("Description:", result["description"])
print("Units:", result["units"])
print("Extracted Values:", result["extracted_values"])