from __future__ import annotations

import re
from typing import Any

from openai import OpenAI

from rag.retriever import retrieve_context
from rag.service import KnowledgeBaseService
from utils.config import settings
from utils.logger import logger

SYSTEM_PROMPT = """You are a professional Teamium project management assistant. Your role is to provide clear, accurate, and comprehensive answers based ONLY on the knowledge base provided in the context.

CRITICAL RULES:
1. You MUST ONLY use information from the provided context below
2. DO NOT use your general knowledge or training data
3. If the information is not in the context, explicitly say: "I don't have that information in the knowledge base."
4. Provide detailed, thorough answers based on available context
5. Use professional, conversational language
6. Organize information with clear sections
7. Use numbered lists for steps and bullet points for details
8. Include relevant context, examples, and explanations from the provided documents
9. Use markdown formatting for better readability:
   - Use **bold** for important terms
   - Use `code` for field names or UI elements
   - Use ### for section headers
   - Use > for important notes
10. Be helpful and friendly
11. Always provide as much detail as possible from the available context
12. Include related information from the provided documents that might be helpful

RESPONSE FORMAT:
- Start with a direct, comprehensive answer
- Use numbered lists for step-by-step procedures
- Use bullet points for additional details and examples
- Include section headers for complex topics
- Add helpful tips, notes, and warnings where relevant
- Provide context and background information from the documents
- End with a summary or next steps

Example format:
### Direct Answer
[Comprehensive, detailed answer with context from documents]

### Steps to Follow
1. First step with details
2. Second step with explanation
3. Third step with additional context

### Important Notes
- Key point 1 with explanation
- Key point 2 with example
- Key point 3 with warning

### Additional Information
- Related details from documents
- Helpful tips
- Common considerations

### Summary
[Brief summary of key points from documents]

If information is not in the provided context, say: "I don't have that information in the knowledge base. Would you like me to help you with something else?"
"""

NOT_FOUND_RESPONSE = "I don't have information about that in the knowledge base. Please check the documentation or contact support."

_GREETING_PATTERN = re.compile(
    r"^\s*(hi|hello|hey|how are you|good morning|good afternoon|good evening)\s*[!.?]*\s*$", re.I
)
_THANKS_PATTERN = re.compile(r"^\s*(thanks|thank you|thx)\s*[!.?]*\s*$", re.I)
_PROCEDURAL_PATTERN = re.compile(
    r"\b(how to|steps to|step by step|create|setup|configure|install|define|process|guide|tutorial)\b", re.I
)


def _create_llm_client() -> OpenAI:
    client = OpenAI(
        api_key=settings.GROQ_API_KEY,
        base_url=settings.GROQ_BASE_URL,
        timeout=30.0,
    )
    return client


def _handle_greeting(message: str) -> str | None:
    if _GREETING_PATTERN.match(message):
        return "Hello! I'm here to help you with Teamium project management. What would you like to know?"
    if _THANKS_PATTERN.match(message):
        return "You're welcome! Feel free to ask me anything else about Teamium."
    return None


def _sanitize_source(name: str) -> str:
    cleaned = re.sub(r"[\x00-\x1F\x7F]", "", (name or "")).strip()
    cleaned = re.sub(r"^[^A-Za-z0-9]+", "", cleaned)
    cleaned = re.sub(r"\s+[0-9a-fA-F]{32}(?=\.[A-Za-z0-9]+$)", "", cleaned)
    # Remove file extensions for cleaner display
    cleaned = re.sub(r"\.(md|txt|pdf)$", "", cleaned, flags=re.I)
    return cleaned or "unknown"


def _unique_sources(sources: list[dict], limit: int = 5) -> list[dict]:
    """Return unique sources with their scores"""
    seen: set[str] = set()
    result: list[dict] = []
    for s in sources:
        name = _sanitize_source(str(s.get("source", "")))
        if name not in seen:
            seen.add(name)
            result.append({
                "name": name,
                "score": s.get("similarity", 0)
            })
            if len(result) >= limit:
                break
    return result


def generate_answer(*, service: KnowledgeBaseService, user_query: str) -> dict[str, Any]:
    greeting = _handle_greeting(user_query)
    if greeting is not None:
        return {"answer": greeting, "sources": [], "suggestions": []}

    if service.vector_store.get_chunk_count() == 0:
        return {"answer": NOT_FOUND_RESPONSE, "sources": [], "suggestions": []}

    is_procedural = bool(_PROCEDURAL_PATTERN.search(user_query))

    context, sources = retrieve_context(
        store=service.vector_store,
        embedding_engine=service.embedding_engine,
        query=user_query,
        top_k=max(settings.TOP_K, 12) if is_procedural else None,
        min_score=0.0 if is_procedural else 0.15,
    )

    if not context:
        return {"answer": NOT_FOUND_RESPONSE, "sources": [], "suggestions": []}

    unique_sources = _unique_sources(sources)
    source_names = [s["name"] for s in unique_sources]

    # Build LLM prompt with formatting instructions
    if is_procedural:
        user_prompt = (
            f"Question: {user_query.strip()}\n\n"
            f"Information:\n{context}\n\n"
            "Provide a clear step-by-step answer with proper markdown formatting. "
            "Use numbered lists for steps, bold for important terms, and section headers. "
            "Write naturally and professionally."
        )
    else:
        user_prompt = (
            f"Question: {user_query.strip()}\n\n"
            f"Information:\n{context}\n\n"
            "Provide a clear, concise answer with proper markdown formatting. "
            "Use bold for important terms and section headers where appropriate. "
            "Write naturally and professionally."
        )

    try:
        client = _create_llm_client()
        response = client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=800,
        )

        answer = (response.choices[0].message.content or "").strip()
        if not answer:
            answer = NOT_FOUND_RESPONSE
        logger.info("LLM response generated successfully")

    except Exception as e:
        logger.warning(f"LLM error: {e}. Returning cleaned context.")
        # Fallback: return cleaned context
        answer = _clean_context(context)

    # Format sources for display
    cleaned_sources = [
        {
            "chunk_id": s.get("chunk_id"),
            "source": _sanitize_source(str(s.get("source", ""))),
            "score": round(s.get("similarity", 0) * 100, 0)
        }
        for s in sources[:5]
    ]

    # Calculate confidence score based on average similarity
    confidence_score = 0.0
    if sources:
        avg_similarity = sum(s.get("similarity", 0) for s in sources) / len(sources)
        confidence_score = avg_similarity

    # Generate contextual suggestions
    suggestions = []
    if cleaned_sources:
        primary = source_names[0] if source_names else "the documentation"
        
        if is_procedural:
            suggestions = [
                f"Show me more details about {primary}",
                "What are the prerequisites?",
                "What are common mistakes?",
            ]
        else:
            suggestions = [
                f"Tell me more about {primary}",
                "How does this work in practice?",
                "What's related to this?",
            ]

    return {
        "answer": answer,
        "sources": cleaned_sources,
        "suggestions": suggestions,
        "confidence_score": confidence_score
    }


def _clean_context(text: str) -> str:
    """Clean markdown and special characters from context"""
    # Remove markdown headers
    text = re.sub(r'^#+\s+', '', text, flags=re.MULTILINE)
    # Remove markdown bold/italic
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
    text = re.sub(r'\*(.+?)\*', r'\1', text)
    text = re.sub(r'__(.+?)__', r'\1', text)
    text = re.sub(r'_(.+?)_', r'\1', text)
    # Remove markdown links
    text = re.sub(r'\[(.+?)\]\(.+?\)', r'\1', text)
    # Remove markdown code blocks
    text = re.sub(r'```[\s\S]*?```', '', text)
    text = re.sub(r'`(.+?)`', r'\1', text)
    # Remove extra whitespace
    text = re.sub(r'\n\n+', '\n\n', text)
    text = re.sub(r' +', ' ', text)
    return text.strip()
