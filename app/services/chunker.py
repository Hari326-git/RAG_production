import re
from pathlib import Path
from app.config import settings
import logging

logger = logging.getLogger(__name__)

def chunk_text(text: str, source: str) -> list[dict]:
    """
    Split text into overlapping chunks.
    Returns list of dicts with keys: text, source, chunk_index
    """
    size = settings.chunk_size
    overlap = settings.chunk_overlap

    # Clean up whitespace
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    # Split into sentences first (soft boundaries)
    sentences = re.split(r"(?<=[.!?])\s+", text)

    chunks = []
    current = []
    current_len = 0
    chunk_index = 0

    for sentence in sentences:
        sentence_len = len(sentence.split())
        if current_len + sentence_len > size and current:
            chunk_text = " ".join(current)
            chunks.append({
                "text": chunk_text,
                "source": source,
                "chunk_index": chunk_index,
            })
            chunk_index += 1
            # Keep overlap
            overlap_words = " ".join(current).split()[-overlap:]
            current = overlap_words
            current_len = len(overlap_words)

        current.append(sentence)
        current_len += sentence_len

    # Remaining text
    if current:
        chunks.append({
            "text": " ".join(current),
            "source": source,
            "chunk_index": chunk_index,
        })

    logger.info(f"Chunked '{source}' into {len(chunks)} chunks")
    return chunks


def extract_text(file_path: Path) -> str:
    """Extract raw text from PDF, TXT, or MD files."""
    suffix = file_path.suffix.lower()

    if suffix == ".txt" or suffix == ".md":
        return file_path.read_text(encoding="utf-8", errors="ignore")

    elif suffix == ".pdf":
        try:
            import pdfplumber
            text_parts = []
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    t = page.extract_text()
                    if t:
                        text_parts.append(t)
            return "\n\n".join(text_parts)
        except ImportError:
            raise RuntimeError("Install pdfplumber: pip install pdfplumber")

    elif suffix in (".docx",):
        try:
            from docx import Document
            doc = Document(file_path)
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except ImportError:
            raise RuntimeError("Install python-docx: pip install python-docx")

    else:
        raise ValueError(f"Unsupported file type: {suffix}")
