"""
Embeddings utility: wraps HuggingFace sentence-transformers for ChromaDB.
Model: all-MiniLM-L6-v2 (fully offline)
"""
from __future__ import annotations
import os
from typing import List
from langchain_community.embeddings import HuggingFaceEmbeddings


def get_embedding_function() -> HuggingFaceEmbeddings:
    """Return a LangChain-compatible HuggingFace embedding function."""
    model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a list of strings and return raw float vectors."""
    ef = get_embedding_function()
    return ef.embed_documents(texts)
