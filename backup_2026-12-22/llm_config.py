"""Chat and embedding providers, chosen by which API keys are set (or in .env).

Chat:        OPENROUTER_API_KEY, otherwise GEMINI_API_KEY
Embeddings:  COHERE_API_KEY, otherwise GEMINI_API_KEY
"""
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent / ".env")

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


@lru_cache
def _gemini() -> OpenAI:
    return OpenAI(base_url=GEMINI_BASE_URL, api_key=os.environ["GEMINI_API_KEY"])


@lru_cache
def _openrouter() -> OpenAI:
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])


def check_keys() -> None:
    """Stop early, with a clear message, if a needed key is missing."""
    if os.environ.get("GEMINI_API_KEY"):
        return
    missing = [k for k in ("OPENROUTER_API_KEY", "COHERE_API_KEY") if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"Set GEMINI_API_KEY in .env (or set {' and '.join(missing)}).")


def call_llm(prompt: str) -> str:
    if os.environ.get("OPENROUTER_API_KEY"):
        client, model = _openrouter(), "openrouter/free"
    else:
        client, model = _gemini(), os.environ.get("GEMINI_MODEL") or "gemini-3.8-flash"
    response = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}])
    return response.choices[0].message.content or ""


def embedding_provider() -> str:
    return "cohere" if os.environ.get("COHERE_API_KEY") else "gemini"


def embed(texts: list[str], input_type: str) -> list[list[float]]:
    """Embed texts. input_type is "search_document" or "search_query" (used by Cohere)."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), 90):  # Cohere accepts at most 96 texts per call
        batch = texts[start:start + 90]
        if embedding_provider() == "cohere":
            import cohere
            client = cohere.Client(os.environ["COHERE_API_KEY"])
            vectors += client.embed(texts=batch, model="embed-english-v3.0", input_type=input_type).embeddings
        else:
            response = _gemini().embeddings.create(model="gemini-embedding-001", input=batch)
            vectors += [item.embedding for item in response.data]
    return vectors
