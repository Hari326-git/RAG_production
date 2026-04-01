from functools import lru_cache
from sentence_transformers import SentenceTransformer
from app.config import settings
import logging

logger = logging.getLogger(__name__)

@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load model once and cache it (singleton)."""
    logger.info(f"Loading embedding model: {settings.embedding_model}")
    return SentenceTransformer(settings.embedding_model)

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of strings. Returns list of vectors."""
    model = get_embedding_model()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()

def embed_query(query: str) -> list[float]:
    """Embed a single query string."""
    return embed_texts([query])[0]
