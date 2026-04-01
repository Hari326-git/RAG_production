from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from pathlib import Path
import shutil
import tempfile
import logging

from app.services.chunker import extract_text, chunk_text
from app.services.embedder import embed_texts
from app.services.vector_store import upsert_chunks, delete_by_source

router = APIRouter()
logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


def _process_file(tmp_path: Path, filename: str):
    """Blocking work: extract → chunk → embed → store."""
    logger.info(f"Processing: {filename}")
    text = extract_text(tmp_path)

    if not text.strip():
        raise ValueError(f"No text extracted from {filename}")

    chunks = chunk_text(text, source=filename)
    vectors = embed_texts([c["text"] for c in chunks])
    upsert_chunks(chunks, vectors)
    logger.info(f"Done indexing {filename}: {len(chunks)} chunks")
    return len(chunks)


@router.post("/file")
async def ingest_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """Upload a single file and index it into Qdrant."""
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {ALLOWED_EXTENSIONS}",
        )

    # Save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = Path(tmp.name)

    try:
        n_chunks = _process_file(tmp_path, file.filename)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        tmp_path.unlink(missing_ok=True)

    return {
        "status": "indexed",
        "filename": file.filename,
        "chunks_stored": n_chunks,
    }


@router.post("/text")
async def ingest_text(payload: dict):
    """
    Ingest raw text directly.
    Body: { "text": "...", "source": "my-doc" }
    """
    text = payload.get("text", "").strip()
    source = payload.get("source", "manual-input")

    if not text:
        raise HTTPException(status_code=400, detail="'text' field is required")

    chunks = chunk_text(text, source=source)
    vectors = embed_texts([c["text"] for c in chunks])
    upsert_chunks(chunks, vectors)

    return {
        "status": "indexed",
        "source": source,
        "chunks_stored": len(chunks),
    }


@router.delete("/source/{source_name}")
async def delete_source(source_name: str):
    """Remove all indexed chunks for a given source."""
    delete_by_source(source_name)
    return {"status": "deleted", "source": source_name}
