"""Load, chunk, and index medical knowledge documents into ChromaDB."""
from __future__ import annotations
import os
from pathlib import Path

# Must be first — patches SSL for corporate proxy before any HF download
import hospital_triage.ssl_patch  # noqa: F401

import chromadb
from chromadb.config import Settings
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from hospital_triage.config import settings as cfg
from hospital_triage.rag.chunker import chunk_documents

KNOWLEDGE_DIR = Path(__file__).parent.parent / "data" / "medical_knowledge"

_embeddings: HuggingFaceEmbeddings | None = None
_client: chromadb.PersistentClient | None = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=cfg.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def get_chroma_client() -> chromadb.PersistentClient:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=cfg.chroma_persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
    return _client


def _load_markdown_files() -> list[Document]:
    """Load all markdown files from the medical knowledge directory."""
    docs: list[Document] = []
    for md_file in KNOWLEDGE_DIR.glob("*.md"):
        text = md_file.read_text(encoding="utf-8")
        docs.append(
            Document(
                page_content=text,
                metadata={"source": md_file.name, "category": "medical_knowledge"},
            )
        )
    return docs


def initialize_knowledge_base(force_reload: bool = False) -> chromadb.Collection:
    """
    Initialize ChromaDB with medical knowledge documents.
    Skips loading if collection already contains data (idempotent).
    """
    client = get_chroma_client()
    embeddings = get_embeddings()

    collection = client.get_or_create_collection(
        name=cfg.chroma_medical_collection,
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() > 0 and not force_reload:
        return collection

    if force_reload and collection.count() > 0:
        client.delete_collection(cfg.chroma_medical_collection)
        collection = client.create_collection(
            name=cfg.chroma_medical_collection,
            metadata={"hnsw:space": "cosine"},
        )

    raw_docs = _load_markdown_files()
    if not raw_docs:
        raise FileNotFoundError(f"No markdown files found in {KNOWLEDGE_DIR}")

    chunks = chunk_documents(raw_docs)

    batch_size = 50
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        texts = [c.page_content for c in batch]
        batch_embeddings = embeddings.embed_documents(texts)
        ids = [f"med_chunk_{i + j}" for j in range(len(batch))]
        metadatas = [c.metadata for c in batch]

        collection.add(
            ids=ids,
            embeddings=batch_embeddings,
            documents=texts,
            metadatas=metadatas,
        )

    return collection


def get_medical_collection() -> chromadb.Collection:
    """Return the medical knowledge collection, initializing if needed."""
    return initialize_knowledge_base()
