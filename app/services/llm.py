import httpx
import logging
from app.config import settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the provided context.

Rules:
- Answer based solely on the context below.
- If the context doesn't contain enough information, say "I don't have enough information to answer this."
- For specific numbers, counts, or statistics — only state them if they appear VERBATIM in the context.
- If you are uncertain, say so explicitly. Never guess.
- Be concise and factual.
- Cite the source document when relevant.
"""

def build_prompt(query: str, context_chunks: list[dict]) -> str:
    context_block = "\n\n".join(
        f"[Source: {c['source']}, chunk {c['chunk_index']}]\n{c['text']}"
        for c in context_chunks
    )
    return f"""Context:
{context_block}

Question: {query}

Answer:"""


async def generate(query: str, context_chunks: list[dict]) -> dict:
    """Call Ollama and return the answer + source metadata."""
    prompt = build_prompt(query, context_chunks)

    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            f"{settings.ollama_base_url}/api/generate",
            json={
                "model": settings.ollama_model,
                "prompt": prompt,
                "system": SYSTEM_PROMPT,
                "stream": False,
                "options": {
                    "temperature": 0.1,   # Low temp for factual RAG answers
                    "num_predict": 512,
                },
            },
        )
        response.raise_for_status()
        data = response.json()

    answer = data.get("response", "").strip()
    sources = list({c["source"] for c in context_chunks})

    return {
        "answer": answer,
        "sources": sources,
        "model": settings.ollama_model,
        "context_chunks_used": len(context_chunks),
    }
