import os
import logging
from pathlib import Path
from typing import List
import requests

from llama_parse import LlamaParse
from llama_index.core import Document

# ---------------- Logging ----------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------- LlamaParse Setup ----------------
LLAMAPARSE_API_KEY = "llx-HQmNSc4tnvZWKEadShHVRfr9KcKhwWEbJLouo9hVFs93gy2F"
if not LLAMAPARSE_API_KEY:
    raise ValueError("LLAMAPARSE_API_KEY not set")

parser = LlamaParse(
    api_key=LLAMAPARSE_API_KEY,
    result_type="markdown",
    verbose=True,
    languages=["en", "ml"],  # English + Malayalam OCR
    ocr_mode="auto"
)

def parse_document(file_path: str) -> str:
    logger.info(f"Parsing file: {file_path}")
    docs: List[Document] = parser.load_data(file_path)
    logger.info(f"Parsed {len(docs)} docs")
    
    # Combine all extracted text into a single string
    raw_text = "\n".join(doc.text for doc in docs)
    return raw_text

# ---------------- Groq API Summarization ----------------
API_KEY = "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"
API_URL = "https://api.groq.com/openai/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

def summarize_text(text: str) -> str:
    payload = {
        "model": "openai/gpt-oss-20b",
        "messages": [{"role": "user", "content": f"Summarize this text:\n{text}"}],
        "temperature": 0.7,
        "max_tokens": 1000
    }
    
    response = requests.post(API_URL, headers=headers, json=payload)
    
    if response.status_code == 200:
        return response.json()["choices"][0]["message"]["content"]
    else:
        return f"Error {response.status_code}: {response.text}"

# ---------------- Main Pipeline ----------------
def main(file_path: str):
    if not os.path.exists(file_path):
        raise ValueError(f"File not found: {file_path}")

    print("Parsing document...")
    raw_text = parse_document(file_path)
    
    if not raw_text.strip():
        print("No text extracted. OCR may have failed.")
        return
    
    print("\n=== Raw Extracted Text Preview ===\n")
    print(raw_text[:1000])  # Preview first 1000 characters

    # Optionally save raw text
    with open("parsed_raw_text.txt", "w", encoding="utf-8") as f:
        f.write(raw_text)
    print("\nRaw text saved to 'parsed_raw_text.txt'.")

    # ---------------- Summarization ----------------
    print("\nGenerating summary...")
    summary = summarize_text(raw_text)
    print("\n=== Summary ===\n")
    print(summary)

# ---------------- Run Locally ----------------
if __name__ == "__main__":
    file_path = input("Enter the path to your file (PDF, PNG, JPG, JPEG): ").strip()

    if not file_path.lower().endswith(('.png', '.jpg', '.jpeg', '.pdf')):
        print("Error: Please provide a PNG, JPEG, or PDF file.")
    else:
        main(file_path)
