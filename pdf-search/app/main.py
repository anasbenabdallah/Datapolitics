"""
PDF Search API
--------------
FastAPI application that loads a FAISS index + metadata produced by
ingest.py and exposes a /search endpoint for semantic similarity search.
"""

import json
from contextlib import asynccontextmanager
from pathlib import Path

import faiss
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

# ── Config ────────────────────────────────────────────────────────────────────

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
STORAGE_DIR = Path("storage")
INDEX_FILE = STORAGE_DIR / "index.faiss"
METADATA_FILE = STORAGE_DIR / "metadata.json"

MAX_TOP_K = 50  # hard ceiling to prevent abusive requests


# ── App state ─────────────────────────────────────────────────────────────────

class AppState:
    model: SentenceTransformer
    index: faiss.Index
    metadata: list[dict]


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and index once at startup."""
    if not INDEX_FILE.exists() or not METADATA_FILE.exists():
        raise RuntimeError(
            "Vector index not found. Run ingest.py before starting the API."
        )

    print("Loading embedding model…")
    state.model = SentenceTransformer(MODEL_NAME)

    print("Loading FAISS index…")
    state.index = faiss.read_index(str(INDEX_FILE))

    print("Loading metadata…")
    with open(METADATA_FILE, encoding="utf-8") as f:
        state.metadata = json.load(f)

    print(f"✓ Ready — {state.index.ntotal} vectors indexed.")
    yield


# ── FastAPI app 

app = FastAPI(
    title="PDF Search API",
    description="Semantic search over ingested PDF documents.",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Schemas 

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Search query")
    top_k: int = Field(5, ge=1, le=MAX_TOP_K, description="Number of results to return")


class SearchResult(BaseModel):
    document_name: str
    page_number: int
    chunk_index: int
    score: float
    text: str


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]


# ── Routes 

@app.get("/health")
def health() -> dict:
    """Liveness check."""
    return {"status": "ok", "indexed_chunks": state.index.ntotal}


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    """
    Perform semantic similarity search over the indexed document chunks.

    The query is embedded with the same model used during ingestion.
    Cosine similarity is used (vectors are L2-normalised at ingestion time,
    so inner-product == cosine similarity).
    """
    if not hasattr(state, "model"):
        raise HTTPException(status_code=503, detail="Index not loaded yet.")

    query_embedding = state.model.encode(
        [request.query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    scores, indices = state.index.search(query_embedding, request.top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue  # FAISS returns -1 when fewer results exist than top_k
        meta = state.metadata[idx]
        results.append(
            SearchResult(
                document_name=meta["document_name"],
                page_number=meta["page_number"],
                chunk_index=meta["chunk_index"],
                score=round(float(score), 4),
                text=meta["text"],
            )
        )

    return SearchResponse(query=request.query, results=results)
