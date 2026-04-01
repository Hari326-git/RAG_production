from fastapi import APIRouter
from app.services.vector_store import collection_stats, ensure_collection
from app.config import settings
import httpx

router = APIRouter()

@router.get("/health")
async def health():
    # Check Qdrant
    try:
        ensure_collection()
        stats = collection_stats()
        qdrant_status = "ok"
    except Exception as e:
        qdrant_status = f"error: {e}"
        stats = {}

    # Check Ollama
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            r = await client.get(f"{settings.ollama_base_url}/api/tags")
            models = [m["name"] for m in r.json().get("models", [])]
            ollama_status = "ok"
    except Exception as e:
        ollama_status = f"error: {e}"
        models = []

    return {
        "status": "ok",
        "qdrant": qdrant_status,
        "qdrant_stats": stats,
        "ollama": ollama_status,
        "ollama_available_models": models,
        "configured_model": settings.ollama_model,
    }
