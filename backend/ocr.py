import os
import logging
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

# ⚠️ Updated to avoid warnings
parser = LlamaParse(
    api_key=LLAMAPARSE_API_KEY,
    result_type="markdown",
    verbose=True,
    language="en"  # change to ["en", "ml"] if multi-language supported
)

# ---------------- Groq API Setup ----------------
API_KEY = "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"
API_URL = "https://api.groq.com/openai/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

# ---------------- Functions ----------------
def parse_document(file_path: str) -> str:
    """
    Extracts text from a file using LlamaParse
    """
    if not os.path.exists(file_path):
        raise ValueError(f"File not found: {file_path}")

    logger.info(f"Parsing file: {file_path}")
    docs: List[Document] = parser.load_data(file_path)
    logger.info(f"Parsed {len(docs)} docs")

    raw_text = "\n".join(doc.text for doc in docs)
    return raw_text

def summarize_text(text: str) -> str:
    """
    Summarizes text using Groq API
    """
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

def process_file(file_path: str) -> dict:
    """
    Main function to be called from app.py
    Returns extracted text and summary
    """
    raw_text = parse_document(file_path)
    summary = summarize_text(raw_text)
    return {
        "text": raw_text,
        "summary": summary
    }
