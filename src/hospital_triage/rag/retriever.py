"""RAG retriever — semantic search over the medical knowledge base."""
from __future__ import annotations

from hospital_triage.config import settings as cfg
from hospital_triage.rag.knowledge_base import get_embeddings, get_medical_collection


def retrieve_medical_context(query: str, top_k: int | None = None) -> list[str]:
    """
    Retrieve the most relevant medical knowledge chunks for a given query.

    Returns a list of text snippets ranked by cosine similarity.
    """
    if top_k is None:
        top_k = cfg.rag_top_k

    collection = get_medical_collection()
    embeddings = get_embeddings()

    query_embedding = embeddings.embed_query(query)

    n = min(top_k, collection.count())
    if n == 0:
        return []

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n,
        include=["documents", "metadatas", "distances"],
    )

    snippets = []
    if results["documents"]:
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            source = meta.get("source", "unknown")
            similarity = round(1 - dist, 3)          # cosine distance → similarity
            snippets.append(f"[Source: {source} | Relevance: {similarity}]\n{doc}")

    return snippets


def format_context(snippets: list[str], max_tokens: int = 3000) -> str:
    """Join snippets into a single context string, truncating if needed."""
    context = "\n\n---\n\n".join(snippets)
    # Rough token estimate: 1 token ≈ 4 characters
    if len(context) > max_tokens * 4:
        context = context[: max_tokens * 4] + "\n...[truncated]"
    return context
