# Production RAG System

Local RAG pipeline using **FastAPI + Qdrant + Ollama + Sentence Transformers**.  
No cloud, no API keys, fully private.

---

## Architecture

```
User Query
    │
    ▼
FastAPI (/query)
    │
    ├── Embed query (sentence-transformers, local)
    │
    ├── Search Qdrant (vector similarity)
    │
    ├── Retrieve top-k chunks
    │
    └── Send [query + context] → Ollama (llama3)
                                      │
                                      ▼
                                  Final Answer
```

---

## Prerequisites

| Tool | Install |
|------|---------|
| Docker | https://docs.docker.com/get-docker/ |
| Python 3.10+ | https://python.org |
| Ollama | https://ollama.com |

---

## Setup

### 1. Clone / copy this project

```bash
cd rag-system
```

### 2. Start Qdrant (vector database)

```bash
docker compose up -d
```

Verify at: http://localhost:6333/dashboard

### 3. Pull your LLM with Ollama

```bash
# Recommended models (pick one based on your RAM):
ollama pull llama3          # 8B, needs ~8GB RAM
ollama pull mistral         # 7B, needs ~6GB RAM
ollama pull phi3            # 3.8B, needs ~4GB RAM
ollama pull gemma2          # 9B, good quality
```

### 4. Install Python dependencies

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

The embedding model (`all-MiniLM-L6-v2`) downloads automatically on first run (~90MB).

### 5. Configure environment

```bash
cp .env.example .env
# Edit .env if needed (e.g. change OLLAMA_MODEL to mistral)
```

### 6. Start the API

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

API docs: http://localhost:8000/docs

---

## Usage

### Ingest a document

```bash
# Upload a file (PDF, TXT, MD, DOCX)
curl -X POST http://localhost:8000/ingest/file \
  -F "file=@/path/to/your/document.pdf"

# Or ingest raw text
curl -X POST http://localhost:8000/ingest/text \
  -H "Content-Type: application/json" \
  -d '{"text": "Your content here...", "source": "my-doc"}'
```

### Query

```bash
curl -X POST http://localhost:8000/query/ \
  -H "Content-Type: application/json" \
  -d '{"query": "What does the document say about X?"}'
```

### Delete a source

```bash
curl -X DELETE http://localhost:8000/ingest/source/my-doc
```

### Check system health

```bash
curl http://localhost:8000/health
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Check Qdrant + Ollama status |
| POST | `/ingest/file` | Upload & index a document |
| POST | `/ingest/text` | Index raw text |
| DELETE | `/ingest/source/{name}` | Remove a source |
| POST | `/query/` | Ask a question |

### Query request body

```json
{
  "query": "Your question here",
  "top_k": 5,
  "min_score": 0.3
}
```

### Query response

```json
{
  "answer": "Based on the documents...",
  "sources": ["report.pdf"],
  "model": "llama3",
  "context_chunks_used": 3,
  "retrieved_chunks": [
    {
      "text": "...",
      "source": "report.pdf",
      "chunk_index": 2,
      "score": 0.87
    }
  ]
}
```

---

## Run smoke test

```bash
python tests/smoke_test.py
```

---

## Tuning Guide

| Setting | File | What it does |
|---------|------|--------------|
| `CHUNK_SIZE` | `.env` | Larger = more context per chunk, less precision |
| `CHUNK_OVERLAP` | `.env` | Higher = better continuity across chunk boundaries |
| `TOP_K` | `.env` | More chunks = more context for LLM (but slower) |
| `MIN_SCORE` | query body | Higher = stricter relevance filtering |
| `temperature` | `app/services/llm.py` | Lower = more factual, less creative |
| `OLLAMA_MODEL` | `.env` | Swap models without changing code |

---

## Supported File Types

- `.pdf` — via pdfplumber
- `.txt` — plain text
- `.md` — markdown
- `.docx` — Word documents

---

## Project Structure

```
rag-system/
├── app/
│   ├── main.py              # FastAPI app
│   ├── config.py            # Settings (env vars)
│   ├── services/
│   │   ├── embedder.py      # Sentence-transformers
│   │   ├── vector_store.py  # Qdrant operations
│   │   ├── chunker.py       # Text splitting + file parsing
│   │   └── llm.py           # Ollama integration
│   └── routers/
│       ├── health.py
│       ├── ingest.py
│       └── query.py
├── tests/
│   └── smoke_test.py
├── docker-compose.yml       # Qdrant
├── requirements.txt
├── .env.example
└── README.md
```
