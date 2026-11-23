
from pathlib import Path
import ollama

# Path to the extracted chart image
image_path = Path("extracted_images/charts_page1_picture1.png")

# Check whether the image exists
if not image_path.exists():
    raise FileNotFoundError(f"Image not found: {image_path}")

# Send the chart image to the vision model
response = ollama.chat(
    model="qwen2.5vl:3b",
    messages=[
        {
            "role": "user",
            "content": (
                "Analyze this chart carefully. "
                "Identify the chart title, chart type, "
                "axes, units, categories, and numerical values. "
                "List the values clearly. "
                "Do not invent information that is not visible."
            ),
            "images": [str(image_path.resolve())],
        }
    ],
)

# Print the model's response
print("\nChart Analysis:")
print(response["message"]["content"])
