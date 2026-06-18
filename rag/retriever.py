from __future__ import annotations

import re

from rag.vectorstore import VectorStore
from rag.embeddings import EmbeddingEngine
from utils.config import settings

_STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in",
    "on", "for", "and", "or", "with", "that", "this", "it", "as", "at",
    "by", "from", "what", "which", "who", "when", "where", "why", "how",
    "can", "could", "should", "would",
}


def _extract_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9_]{3,}", text.lower())
    return {t for t in tokens if t not in _STOP_WORDS}


def _rerank(query: str, results: list[dict]) -> list[dict]:
    query_keywords = _extract_keywords(query)
    if not query_keywords:
        return results

    def score(item: dict) -> float:
        vector_score = item["similarity"]
        chunk_keywords = _extract_keywords(item["chunk_text"])
        if not chunk_keywords:
            return vector_score
        overlap = len(query_keywords & chunk_keywords) / max(1, len(query_keywords))
        return (vector_score * 0.85) + (overlap * 0.15)

    return sorted(results, key=score, reverse=True)


def _diversify(results: list[dict], *, limit: int, max_per_source: int = 10) -> list[dict]:
    """Use ONLY the best matching document to avoid mixing information."""
    if not results:
        return []
    
    # Group by source
    source_chunks: dict[str, list[dict]] = {}
    
    for item in results:
        source = item["source"]
        if source not in source_chunks:
            source_chunks[source] = []
        source_chunks[source].append(item)
    
    # Calculate average score per document
    source_scores: dict[str, float] = {}
    for source, chunks in source_chunks.items():
        avg_score = sum(chunk["similarity"] for chunk in chunks) / len(chunks)
        source_scores[source] = avg_score
    
    # Find the best document
    best_source = max(source_scores.keys(), key=lambda x: source_scores[x])
    
    # Return ONLY chunks from the best document
    selected = source_chunks[best_source][:limit]
    return selected


def _build_context(results: list[dict], *, max_chars: int) -> tuple[str, list[dict]]:
    parts: list[str] = []
    sources_used: list[dict] = []
    total = 0

    for item in results:
        snippet = f"[Source: {item['source']}]\n{item['chunk_text']}"
        if parts and (total + len(snippet) + 6) > max_chars:
            break
        parts.append(snippet)
        sources_used.append({
            "chunk_id": item["chunk_id"],
            "source": item["source"],
            "score": item["similarity"],
        })
        total += len(snippet) + 6

    return "\n\n---\n\n".join(parts).strip(), sources_used


def _bm25_score(query: str, chunk_text: str) -> float:
    """Simple BM25-like keyword matching score."""
    query_keywords = _extract_keywords(query.lower())
    chunk_keywords = _extract_keywords(chunk_text.lower())
    
    if not query_keywords:
        return 0.0
    
    # Calculate keyword overlap
    overlap = len(query_keywords & chunk_keywords)
    
    # Score based on overlap and coverage
    score = overlap / len(query_keywords)
    return score


def retrieve_context(
    *,
    store: VectorStore,
    embedding_engine: EmbeddingEngine,
    query: str,
    top_k: int | None = None,
    min_score: float = 0.05,
) -> tuple[str, list[dict]]:
    # Simple FAQ-style retrieval: Find document by title keywords, return all chunks
    
    query_lower = query.lower()
    query_keywords = _extract_keywords(query_lower)
    
    all_docs = store.list_documents()
    
    # Find document with highest keyword match in title
    best_doc = None
    best_score = 0
    
    for doc in all_docs:
        title_lower = doc.get("title", "").lower()
        file_name_lower = doc.get("file_name", "").lower()
        
        # Check keywords in title and filename
        title_keywords = _extract_keywords(title_lower + " " + file_name_lower)
        
        # Calculate match score
        match_count = len(query_keywords & title_keywords)
        match_score = match_count / len(query_keywords) if query_keywords else 0
        
        if match_score > best_score:
            best_score = match_score
            best_doc = doc
    
    # If found a matching document, get ALL its chunks
    if best_doc and best_score > 0:
        doc_chunks = store.get_chunks_by_document(best_doc["file_name"])
        
        if doc_chunks:
            # Return ALL chunks (no limit) for complete answer
            return _build_context(doc_chunks, max_chars=settings.MAX_CONTEXT_CHARS)
    
    return "", []
