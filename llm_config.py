"""Chat model and embeddings, chosen by which API keys are set (or in .env).

Chat:        the first key found of GROQ_API_KEY, OPENROUTER_API_KEY, GEMINI_API_KEY
Embeddings:  COHERE_API_KEY if set, otherwise a small model that runs on this computer
"""
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent / ".env")

# key variable, OpenAI-compatible base URL, model variable, default model
CHAT_PROVIDERS = [
    ("GROQ_API_KEY", "https://api.groq.com/openai/v1", "GROQ_MODEL", "openai/gpt-oss-120b"),
    ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1", "OPENROUTER_MODEL", "openrouter/free"),
    ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/",
     "GEMINI_MODEL", "gemini-3.8-flash"),
]


@lru_cache
def chat_client() -> tuple[OpenAI, str]:
    """Return the client and model name for the first provider that has a key."""
    for key, base_url, model_variable, default_model in CHAT_PROVIDERS:
        if os.environ.get(key):
            # Free plans have low per-minute limits; the client waits and retries when it hits one.
            client = OpenAI(base_url=base_url, api_key=os.environ[key], max_retries=6)
            return client, os.environ.get(model_variable) or default_model
    raise SystemExit("No chat API key found. Add GROQ_API_KEY=your_key to the .env file.")


def call_llm(prompt: str) -> str:
    client, model = chat_client()
    response = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}])
    return response.choices[0].message.content or ""


def embedding_provider() -> str:
    return "cohere" if os.environ.get("COHERE_API_KEY") else "local"


@lru_cache
def _local_model():
    # all-MiniLM-L6-v2, bundled with ChromaDB. Downloads about 80 MB on first use.
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    return DefaultEmbeddingFunction()


def embed(texts: list[str], input_type: str) -> list[list[float]]:
    """Embed texts. input_type is "search_document" or "search_query" (used by Cohere)."""
    if embedding_provider() == "local":
        return [vector.tolist() for vector in _local_model()(texts)]

    import cohere
    client = cohere.Client(os.environ["COHERE_API_KEY"])
    vectors: list[list[float]] = []
    for start in range(0, len(texts), 90):  # Cohere accepts at most 96 texts per call
        vectors += client.embed(texts=texts[start:start + 90], model="embed-english-v3.0",
                                input_type=input_type).embeddings
    return vectors
