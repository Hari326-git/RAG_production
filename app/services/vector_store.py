from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter,
    FieldCondition, MatchValue
)
from functools import lru_cache
from app.config import settings
import logging
import uuid

logger = logging.getLogger(__name__)

@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    return QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)

def ensure_collection():
    """Create collection if it doesn't exist."""
    client = get_qdrant_client()
    existing = [c.name for c in client.get_collections().collections]
    if settings.qdrant_collection not in existing:
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(
                size=settings.embedding_dim,
                distance=Distance.COSINE,
            ),
        )
        logger.info(f"Created collection: {settings.qdrant_collection}")

def upsert_chunks(chunks: list[dict], vectors: list[list[float]]):
    """
    Store chunks + their vectors in Qdrant.
    Each chunk dict must have: text, source, chunk_index
    """
    ensure_collection()
    client = get_qdrant_client()

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "text": chunk["text"],
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"],
            },
        )
        for chunk, vector in zip(chunks, vectors)
    ]

    client.upsert(collection_name=settings.qdrant_collection, points=points)
    logger.info(f"Upserted {len(points)} chunks into Qdrant")

def search(query_vector: list[float], top_k: int = None) -> list[dict]:
    """Return top-k most similar chunks."""
    client = get_qdrant_client()
    results = client.search(
        collection_name=settings.qdrant_collection,
        query_vector=query_vector,
        limit=top_k or settings.top_k,
        with_payload=True,
    )
    return [
        {
            "text": r.payload["text"],
            "source": r.payload["source"],
            "chunk_index": r.payload["chunk_index"],
            "score": r.score,
        }
        for r in results
    ]

def delete_by_source(source: str):
    """Remove all chunks from a given source document."""
    client = get_qdrant_client()
    client.delete(
        collection_name=settings.qdrant_collection,
        points_selector=Filter(
            must=[FieldCondition(key="source", match=MatchValue(value=source))]
        ),
    )
    logger.info(f"Deleted all chunks for source: {source}")

def collection_stats() -> dict:
    client = get_qdrant_client()
    info = client.get_collection(settings.qdrant_collection)
    return {
        "points_count": info.points_count,
        "collection": settings.qdrant_collection,
        "status": info.status,
    }
