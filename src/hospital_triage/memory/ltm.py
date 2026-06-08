"""Long-Term Memory (LTM) — ChromaDB-backed persistent memory for patient history."""
from __future__ import annotations
import json
from datetime import datetime
from typing import Optional

# Must be first — patches SSL for corporate proxy before any HF download
import hospital_triage.ssl_patch  # noqa: F401

import chromadb
from chromadb.config import Settings
from langchain_huggingface import HuggingFaceEmbeddings

from hospital_triage.config import settings as cfg


_embedding_fn: Optional[HuggingFaceEmbeddings] = None
_chroma_client: Optional[chromadb.PersistentClient] = None


def _get_embeddings() -> HuggingFaceEmbeddings:
    global _embedding_fn
    if _embedding_fn is None:
        _embedding_fn = HuggingFaceEmbeddings(
            model_name=cfg.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embedding_fn


def _get_client() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(
            path=cfg.chroma_persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
    return _chroma_client


def store_patient_visit(
    patient_id: str,
    symptoms: str,
    patient_history: dict,
    lab_values: dict,
    triage_priority: str,
    triage_reasoning: str,
    recommendations: list[str],
    session_id: str,
) -> None:
    """Persist a completed triage visit to ChromaDB for future reference."""
    client = _get_client()
    embeddings = _get_embeddings()

    collection = client.get_or_create_collection(
        name=cfg.chroma_patient_collection,
        metadata={"hnsw:space": "cosine"},
    )

    doc_text = (
        f"Patient ID: {patient_id}\n"
        f"Symptoms: {symptoms}\n"
        f"Priority: {triage_priority}\n"
        f"Reasoning: {triage_reasoning}\n"
        f"Conditions: {patient_history.get('conditions', [])}\n"
        f"Medications: {patient_history.get('medications', [])}\n"
        f"Allergies: {patient_history.get('allergies', [])}\n"
        f"Lab Values: {json.dumps(lab_values)}\n"
        f"Recommendations: {'; '.join(recommendations)}"
    )

    doc_embedding = embeddings.embed_query(doc_text)

    collection.add(
        ids=[session_id],
        embeddings=[doc_embedding],
        documents=[doc_text],
        metadatas=[
            {
                "patient_id": patient_id,
                "triage_priority": triage_priority,
                "visit_date": datetime.utcnow().isoformat(),
                "session_id": session_id,
            }
        ],
    )


def retrieve_patient_history(patient_id: str, query: str, top_k: int = 3) -> list[str]:
    """Retrieve past visits for a given patient from LTM."""
    client = _get_client()
    embeddings = _get_embeddings()

    try:
        collection = client.get_collection(name=cfg.chroma_patient_collection)
    except Exception:
        return []

    query_embedding = embeddings.embed_query(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        where={"patient_id": patient_id},
        include=["documents", "metadatas", "distances"],
    )

    docs = []
    if results["documents"]:
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            visit_date = meta.get("visit_date", "unknown")[:10]
            priority = meta.get("triage_priority", "unknown")
            docs.append(f"[Past Visit {visit_date} | {priority}]\n{doc}")

    return docs
