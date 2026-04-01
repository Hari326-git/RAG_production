from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.services.embedder import embed_query
from app.services.vector_store import search
from app.services.llm import generate
from app.config import settings

router = APIRouter()


class QueryRequest(BaseModel):
    query: str
    top_k: int = settings.top_k
    min_score: float = 0.3   # Discard very irrelevant chunks


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    model: str
    context_chunks_used: int
    retrieved_chunks: list[dict]   # For transparency / debugging


@router.post("/", response_model=QueryResponse)
async def query_rag(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # 1. Embed the query
    query_vector = embed_query(req.query)

    # 2. Retrieve similar chunks from Qdrant
    chunks = search(query_vector, top_k=req.top_k)

    # 3. Filter by minimum relevance score
    chunks = [c for c in chunks if c["score"] >= req.min_score]

    if not chunks:
        return QueryResponse(
            answer="I couldn't find any relevant information for your query in the knowledge base.",
            sources=[],
            model=settings.ollama_model,
            context_chunks_used=0,
            retrieved_chunks=[],
        )

    # 4. Generate answer with LLM
    result = await generate(req.query, chunks)

    return QueryResponse(
        **result,
        retrieved_chunks=chunks,
    )
