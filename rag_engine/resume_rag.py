"""Resume index: chunks resume text by section and stores embeddings in ChromaDB.

This module never touches resume files. The agent reads them through the
filesystem MCP server and passes the text in.
"""
import re
from functools import lru_cache
from pathlib import Path

import chromadb

from llm_config import embed, embedding_provider

CHROMA_PATH = Path(__file__).resolve().parent.parent / "chroma_db"


@lru_cache
def get_collection():
    # One collection per provider: their vectors have different sizes.
    return chromadb.PersistentClient(path=str(CHROMA_PATH)).get_or_create_collection(
        name=f"resumes_{embedding_provider()}", metadata={"hnsw:space": "cosine"})


SECTION_HEADERS = ["NAME", "CONTACT", "SUMMARY", "SKILLS", "EXPERIENCE", "EDUCATION"]

def chunk_resume(text):
    """
    Splits resume text into a dict like:
    {"NAME": "...", "CONTACT": "...", "SUMMARY": "...", ...}
    """
    chunks = {}
    current_section = "NAME"  # some resumes start with the name and no NAME header
    current_lines = []

    for line in text.split("\n"):
        stripped = line.strip()
        if stripped in SECTION_HEADERS:
            # save the previous section before starting a new one
            if any(l.strip() for l in current_lines):
                chunks[current_section] = "\n".join(current_lines).strip()
            current_section = stripped
            current_lines = []
        else:
            current_lines.append(line)

    # save the last section after the loop ends
    if any(l.strip() for l in current_lines):
        chunks[current_section] = "\n".join(current_lines).strip()

    return chunks

def extract_years_experience(chunks):
    """
    Looks for a pattern like '3 years' or 'Fresh graduate' in the SUMMARY section.
    Returns an integer (0 if fresh graduate / not found).
    """
    full_text_to_search = chunks.get("SUMMARY", "")

    match = re.search(r"(\d+)\+?\s+years?", full_text_to_search, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return 0  # fresh graduate or not mentioned


def extract_metadata(chunks):
    """
    Builds a clean metadata dict from chunked sections.
    """
    return {
        "name": chunks.get("NAME", "Unknown").strip().split("\n")[0],
        "skills": chunks.get("SKILLS", "").strip(),
        "years_experience": extract_years_experience(chunks),
        "education": chunks.get("EDUCATION", "").strip(),
    }


def is_resume(chunks):
    """Job descriptions share the folder with resumes; only resumes have these sections."""
    return "SKILLS" in chunks and "EXPERIENCE" in chunks


def indexed_files():
    """Return {filepath: modified_time} for every resume already in the index."""
    metadatas = get_collection().get(include=["metadatas"])["metadatas"]
    return {m["filepath"]: m["modified_time"] for m in metadatas}


def remove_resumes(filepaths):
    for filepath in filepaths:
        get_collection().delete(where={"filepath": filepath})


def index_resumes(documents):
    """
    Embeds and stores resumes, replacing any older version of the same file.
    documents: [{"filepath":..., "content":..., "modified_time":...}, ...]
    Returns the filepaths that were recognised as resumes.
    """
    ids, texts, metadatas = [], [], []
    indexed = []

    for doc in documents:
        chunks = chunk_resume(doc["content"])
        if not is_resume(chunks):
            continue
        indexed.append(doc["filepath"])
        metadata = {**extract_metadata(chunks), "filepath": doc["filepath"],
                    "modified_time": doc["modified_time"]}
        for section_name, section_text in chunks.items():
            ids.append(f"{doc['filepath']}::{section_name}")
            texts.append(section_text)
            metadatas.append({**metadata, "section": section_name})

    if texts:
        embeddings = embed(texts, "search_document")  # before deleting, in case it fails
        remove_resumes(indexed)
        get_collection().add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    return indexed
