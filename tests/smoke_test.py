"""
Quick smoke test — run after starting the API.
Usage: python tests/smoke_test.py
"""
import httpx
import json

BASE = "http://localhost:8000"

def test_health():
    r = httpx.get(f"{BASE}/health")
    print("HEALTH:", json.dumps(r.json(), indent=2))
    assert r.status_code == 200

def test_ingest_text():
    r = httpx.post(f"{BASE}/ingest/text", json={
        "text": """
        RAG stands for Retrieval-Augmented Generation.
        It combines information retrieval with language model generation.
        First, documents are chunked and embedded into vectors.
        Then, at query time, relevant chunks are retrieved and passed to the LLM.
        This grounds the LLM's response in real documents.
        """,
        "source": "rag-overview.txt"
    })
    print("INGEST:", r.json())
    assert r.status_code == 200

def test_query():
    r = httpx.post(f"{BASE}/query/", json={
        "query": "What is RAG and how does it work?",
        "top_k": 3,
    }, timeout=120.0)
    data = r.json()
    print("\nQUERY RESULT:")
    print("Answer:", data["answer"])
    print("Sources:", data["sources"])
    print("Chunks used:", data["context_chunks_used"])
    assert r.status_code == 200

if __name__ == "__main__":
    print("=== RAG Smoke Test ===\n")
    test_health()
    test_ingest_text()
    test_query()
    print("\n✓ All tests passed!")
