"""
PDF Ingestion Pipeline
----------------------
Reads PDFs from a local folder, extracts text, chunks it,
generates embeddings with a local multilingual model and
persists a FAISS index + metadata to disk.

Usage:
    python ingest.py --pdf-folder ./pdfs
"""

import argparse
import json
import re
import sys
from pathlib import Path

import faiss
import numpy as np
from tqdm import tqdm
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer

# ── Constants ────────────────────────────────────────────────────────────────

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_SIZE = 400          # target number of words per chunk
CHUNK_OVERLAP = 50        # words of overlap between consecutive chunks
STORAGE_DIR = Path("storage")
INDEX_FILE = STORAGE_DIR / "index.faiss"
METADATA_FILE = STORAGE_DIR / "metadata.json"


# ── Text helpers ─────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Light cleanup: collapse whitespace, remove null bytes."""
    text = text.replace("\x00", "")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping word-based chunks.

    Word-level splitting is a pragmatic choice: it keeps chunks
    semantically coherent without requiring a sentence tokenizer,
    and produces stable sizes regardless of sentence length.
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += chunk_size - overlap

    return chunks


# ── PDF extraction ────────────────────────────────────────────────────────────

def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """
    Return a list of (page_number, text) tuples for a given PDF.
    Page numbers are 1-indexed to match human-readable references.

    PyMuPDF (fitz) is used because it handles complex layouts and
    multi-column text better than pdfminer for most real-world PDFs.
    """
    pages = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            raw = page.get_text("text")
            cleaned = clean_text(raw)
            if cleaned:
                pages.append((i, cleaned))
    return pages


# ── Main pipeline ─────────────────────────────────────────────────────────────

def ingest(pdf_folder: Path) -> None:
    pdf_files = sorted(pdf_folder.glob("*.pdf"))
    if not pdf_files:
        print(f"[ERROR] No PDF files found in {pdf_folder}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(pdf_files)} PDF(s). Loading embedding model…")
    model = SentenceTransformer(MODEL_NAME)
    embedding_dim = model.get_sentence_embedding_dimension()

    index = faiss.IndexFlatIP(embedding_dim)  # Inner-product (cosine after normalisation)
    metadata: list[dict] = []
    chunk_id = 0

    for pdf_path in tqdm(pdf_files, desc="Ingesting PDFs"):
        pages = extract_pages(pdf_path)
        doc_name = pdf_path.name

        for page_num, page_text in pages:
            chunks = chunk_text(page_text)
            for local_idx, chunk in enumerate(chunks):
                metadata.append({
                    "chunk_id": chunk_id,
                    "document_name": doc_name,
                    "page_number": page_num,
                    "chunk_index": local_idx,
                    "text": chunk,
                })
                chunk_id += 1

    if not metadata:
        print("[ERROR] No text could be extracted from the provided PDFs.", file=sys.stderr)
        sys.exit(1)

    print(f"Encoding {len(metadata)} chunks…")
    texts = [m["text"] for m in metadata]

    # Encode in batches; normalise vectors so dot-product == cosine similarity
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    index.add(embeddings.astype(np.float32))

    STORAGE_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_FILE))
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\n Index saved to {INDEX_FILE} ({index.ntotal} vectors)")
    print(f" Metadata saved to {METADATA_FILE}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDFs into a FAISS vector index.")
    parser.add_argument(
        "--pdf-folder",
        type=Path,
        required=True,
        help="Path to the folder containing PDF files to ingest.",
    )
    args = parser.parse_args()

    if not args.pdf_folder.is_dir():
        print(f"[ERROR] {args.pdf_folder} is not a valid directory.", file=sys.stderr)
        sys.exit(1)

    ingest(args.pdf_folder)


if __name__ == "__main__":
    main()
