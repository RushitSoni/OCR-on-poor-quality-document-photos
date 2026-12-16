
import os
import base64
from pathlib import Path
from groq import Groq

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

IMAGE_PATH = BASE_DIR / "data" / "input" / "01_machine_learning.png"

OUTPUT_PATH = BASE_DIR / "data" / "output" / "vlm_output.txt"

MODEL_NAME = "qwen/qwen3.8-27b"


# ==========================================
# 2. CHECK API KEY
# ==========================================

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError(
        "GROQ_API_KEY not found. Set your environment variable first."
    )


# ==========================================
# 3. CHECK IMAGE
# ==========================================

if not IMAGE_PATH.exists():
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

image_size_mb = IMAGE_PATH.stat().st_size / (1024 * 1024)

print("========== VLM TEST ==========")
print(f"Image: {IMAGE_PATH.name}")
print(f"Image size: {image_size_mb:.2f} MB")

if image_size_mb > 20:
    raise ValueError("Image exceeds Groq's 20 MB image URL limit.")


# ==========================================
# 4. ENCODE IMAGE
# ==========================================

with open(IMAGE_PATH, "rb") as image_file:
    image_bytes = image_file.read()

base64_image = base64.b64encode(image_bytes).decode("utf-8")

# Our input image is PNG.
image_data_url = f"data:image/png;base64,{base64_image}"


# ==========================================
# 5. INITIALIZE GROQ CLIENT
# ==========================================

client = Groq(api_key=api_key)


# ==========================================
# 6. SEND IMAGE TO VLM
# ==========================================

prompt = """
You are an OCR system.

Transcribe all visible text from this document image.

Instructions:
1. Preserve the original wording.
2. Preserve headings and paragraph order.
3. Preserve punctuation and numbers.
4. Do not summarize or explain.
5. Do not invent missing or unclear text.
6. Return only the extracted document text.
"""

print("\nSending image to Groq VLM...")

response = client.chat.completions.create(
    model=MODEL_NAME,
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": prompt
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_data_url
                    }
                }
            ]
        }
    ],
    temperature=0,
    max_completion_tokens=4096
)


# ==========================================
# 7. EXTRACT RESPONSE
# ==========================================

vlm_text = response.choices[0].message.content

print("\n========== VLM OUTPUT ==========\n")
print(vlm_text)


# ==========================================
# 8. SAVE OUTPUT
# ==========================================

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as output_file:
    output_file.write(vlm_text)

print("\n========== COMPLETE ==========")
print(f"Saved output to: {OUTPUT_PATH}")

# Usage information, when provided by the API
if response.usage:
    print(f"Prompt tokens: {response.usage.prompt_tokens}")
    print(f"Completion tokens: {response.usage.completion_tokens}")
