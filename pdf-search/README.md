# PDF Search API

Semantic search over a collection of PDF documents, built with:

- **PyMuPDF** — PDF text extraction
- **sentence-transformers** (`paraphrase-multilingual-MiniLM-L12-v2`) — local multilingual embeddings
- **FAISS** — local vector index
- **FastAPI** — REST API

---

## Architecture overview

```
pdfs/              ← your local PDF files (mounted read-only)
ingest.py          ← CLI: extracts → chunks → embeds → writes FAISS index + metadata
storage/           ← shared volume: index.faiss + metadata.json
app/main.py        ← FastAPI: loads index at startup, serves /search
```

The ingestion step and the API server share a single Docker volume (`index_storage`). The embedding model is baked into the Docker image at build time so no network call is needed at runtime.

---

## Quick start

### 1. Build the Docker image

```bash
docker build -t pdf-search .
```

> The build downloads the embedding model (~470 MB). This only happens once.

---

### 2. Place your PDF files locally

```bash
mkdir -p pdfs
# copy your PDF files into ./pdfs/
```

---

### 3. Run ingestion

```bash
# With plain Docker
docker run --rm \
  -v $(pwd)/pdfs:/pdfs:ro \
  -v pdf-search-storage:/app/storage \
  pdf-search \
  python ingest.py --pdf-folder /pdfs

# With Docker Compose
PDF_FOLDER=./pdfs docker compose --profile ingest run --rm ingest
```

---

### 4. Verify the index was created

```bash
docker run --rm \
  -v pdf-search-storage:/app/storage \
  pdf-search \
  ls -lh storage/
```

You should see `index.faiss` and `metadata.json`.

---

### 5. Start the API server

```bash
# With plain Docker
docker run -d --name pdf-search-api \
  -v pdf-search-storage:/app/storage \
  -p 8000:8000 \
  pdf-search

# With Docker Compose (starts the api service)
docker compose up api
```

The API is available at http://localhost:8000.  
Interactive docs: http://localhost:8000/docs

---

### 6. Call the /search endpoint

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Quelle est la position du document sur les politiques publiques ?",
    "top_k": 5
  }'
```

Example response:

```json
{
  "query": "Quelle est la position du document sur les politiques publiques ?",
  "results": [
    {
      "document_name": "example.pdf",
      "page_number": 3,
      "chunk_index": 2,
      "score": 0.82,
      "text": "Contenu du passage correspondant..."
    }
  ]
}
```

---

### 7. Rebuild the index after adding new PDFs

Stop the API, re-run ingestion, then restart the API:

```bash
docker stop pdf-search-api
docker run --rm \
  -v $(pwd)/pdfs:/pdfs:ro \
  -v pdf-search-storage:/app/storage \
  pdf-search \
  python ingest.py --pdf-folder /pdfs
docker start pdf-search-api
```

---

## Additional endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Returns status + total number of indexed chunks |
| POST | `/search` | Semantic search — see above |
| GET | `/docs` | Interactive Swagger UI |

---

## Solution review

### Main limitations

- **Single-process in-memory index** — FAISS is loaded entirely into RAM. For large document collections (thousands of PDFs) this becomes a bottleneck; a dedicated vector database (Qdrant, Weaviate, pgvector) would be more appropriate.
- **No incremental ingestion** — running `ingest.py` always rebuilds the index from scratch. Adding a single document re-processes everything.
- **No LLM answer generation** — the API returns raw chunks. For a production RAG system you would pass the top-k chunks to an LLM to synthesise a final answer.
- **Basic chunking strategy** — fixed-size word windows work well enough but don't respect sentence or paragraph boundaries. A sentence-aware splitter would produce more coherent chunks.

### Situations where search quality may be poor

- **Very short queries** — one or two words produce a noisy embedding that matches many unrelated chunks.
- **Technical jargon or acronyms** — the multilingual MiniLM model is a general-purpose model; domain-specific terminology (legal, financial, parliamentary) may not be well represented in its embedding space.
- **Scanned PDFs** — PyMuPDF extracts text from the PDF content stream. Scanned images embedded as pages produce empty text; an OCR step (e.g. Tesseract) would be needed.
- **Fragmented chunks at page boundaries** — a sentence split across two pages ends up in two separate chunks, potentially hurting retrieval for queries targeting that sentence.

### Assumptions

- PDFs are digitally generated (not scanned), so PyMuPDF can extract text directly.
- Documents are primarily in French; the multilingual MiniLM model handles French well.
- The collection fits comfortably in RAM (a few hundred documents at most).
- A single ingestion produces a complete, static index that does not need to be updated in real time.

### What I would improve with more time

- **Sentence-aware chunking** — use a sentence tokeniser (spaCy `fr_core_news_sm`) to avoid cutting mid-sentence.
- **Hybrid search** — combine dense vector search with a BM25 keyword index (e.g. via `rank_bm25`) and use reciprocal rank fusion to merge results. This significantly improves recall for exact term matches.
- **Incremental ingestion** — track which documents have already been processed (via a hash of the file) to avoid full re-indexing on every run.
- **Metadata filtering** — allow filtering results by document name or page range directly in the search request.
- **Proper logging** — replace `print` statements with structured logging (Python `logging` module or `structlog`).
- **Unit and integration tests** — at minimum, test the chunking function and the `/search` route with a fixture index.

### Production architecture considerations

- Replace FAISS with **Qdrant** or **pgvector** (PostgreSQL extension) for persistent, scalable, filterable vector storage.
- Add a **reranker** (e.g. a cross-encoder model) as a second pass after the initial ANN retrieval to improve precision.
- Introduce an **LLM answer generation step** to turn retrieved chunks into a coherent answer (RAG pattern).
- Deploy the API behind a **reverse proxy** (nginx/Traefik) with HTTPS, rate limiting and authentication.
- Add **observability**: structured logs, Prometheus metrics (query latency, index size), and distributed tracing.
- Use an **async task queue** (Celery + Redis, or Dramatiq) to handle ingestion jobs without blocking the API.
- Store embeddings and metadata in a **relational database** alongside the vector index to allow richer metadata queries (filter by document, date range, source, etc.).
