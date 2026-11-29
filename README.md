# Universal RAG API

A local-first retrieval-augmented generation service: ingest PDFs and images, retrieve with vector search, generate with a local Ollama model or any OpenAI-compatible API — and get **source citations with page numbers** back with every answer.

[![CI](https://github.com/Marcelhod/rag-api/actions/workflows/ci.yml/badge.svg)](https://github.com/Marcelhod/rag-api/actions/workflows/ci.yml)

![RAG API answering a question about a CV, with a page-level citation](docs/ui.png)

## Why this exists

Most "chat with your documents" demos answer questions but cannot tell you *where* the answer came from, silently duplicate chunks when you re-upload a file, and jam the event loop while OCR runs. This one is built around those three failure modes:

- **Citations first** — every answer carries the source document, page, chunk id, and similarity score.
- **Idempotent ingestion** — re-uploading a document replaces its previous chunks instead of doubling them.
- **Non-blocking endpoints** — parsing, OCR and generation run in FastAPI's threadpool.

## Architecture

```
                 ┌──────────────┐
  PDF / image ──▶│  PyMuPDF     │──▶ text ──▶ RecursiveCharacterTextSplitter
  (or OCR)       │  + Tesseract │             (1000 chars, 100 overlap)
                 └──────────────┘                        │
                                                         ▼
                                          ┌──────────────────────────┐
                                          │ all-MiniLM-L6-v2 (384-d) │
                                          └────────────┬─────────────┘
                                                       ▼
                                              ┌─────────────────┐
                                              │ LanceDB (local) │  chunks + source
                                              └────────┬────────┘  page + chunk_id
                                                       │ top-k
   question ──▶ embed ──▶ vector search ────────────────┘
                              │
                              ▼
                 prompt with numbered context blocks
                              │
              ┌───────────────┴────────────────┐
              ▼                                ▼
      Ollama (local)                  OpenAI-compatible API
              └───────────────┬────────────────┘
                              ▼
                 answer + citations[]  (source, page, score)
```

## Features

- **Multi-modal ingestion** — PDF text, scanned-page OCR fallback, standalone images (PNG/JPG), optional Instagram post scraping.
- **Hybrid model routing** — local Ollama by default; any OpenAI-compatible endpoint by request.
- **Source citations** — the response includes `citations[]` with `source`, `page`, `chunk_id`, `score`, `snippet`.
- **Prompt optimizer** — rewrites verbose questions to save tokens, and reports the original when the rewrite would be longer.
- **Bounded, validated uploads** — 25 MB cap, extension allow-list, UUID filenames, no path traversal.
- **Web UI** — a single-page dark-mode client served from `/`.
- **Tests** — API tests with a deterministic fake embedder and a stubbed LLM; no network or model download.

## Quickstart

### Docker (recommended)

```bash
cp .env.example .env          # point OLLAMA_BASE_URL at your Ollama
docker compose up --build
```

The container reaches a host-installed Ollama through `host.docker.internal:11434` (already configured).

### Local

```bash
uv sync
ollama serve                  # in another terminal
ollama pull qwen3.5:4b
uv run uvicorn app.main:app --reload
```

Open http://localhost:8000.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/rag/upload` | Ingest a PDF or image (multipart `file`) |
| `POST` | `/api/rag/ingest_url` | Ingest an Instagram post (optional extra) |
| `POST` | `/api/rag/chat` | Ask a question over ingested documents |
| `POST` | `/api/rag/optimize_prompt` | Token-efficient rewrite of a question |
| `GET` | `/api/models` | Models available on the Ollama server |
| `GET` | `/api/health` | Liveness probe |

```bash
# ingest
curl -F "file=@handbook.pdf" http://localhost:8000/api/rag/upload
# {"message":"Ingested 7 chunks from 3 page(s).","source":"handbook.pdf","pages":3,"chunks":7,"replaced":false}

# ask
curl -X POST http://localhost:8000/api/rag/chat \
  -H 'Content-Type: application/json' \
  -d '{"question":"How many vacation days do I accrue each month?","top_k":4}'
```

```json
{
  "answer": "You accrue 1.67 vacation days per month [1].",
  "citations": [
    {
      "source": "handbook.pdf",
      "page": 1,
      "chunk_id": "9f2c1a7b3d4e5061",
      "score": 0.4123,
      "snippet": "Full-time employees accrue 1.67 vacation days per month..."
    }
  ],
  "model": "qwen3.5:4b",
  "route": "ollama"
}
```

## Evaluation

Retrieval quality is measured independently of the generator, so it runs on any machine:

```bash
uv run python scripts/eval.py                 # retrieval only (synthetic handbook)
uv run python scripts/eval.py --llm           # + answer accuracy via Ollama
uv run python scripts/eval.py --pdf my.pdf --json results.json
```

Five questions over a three-page document, one unambiguous fact per page:

<!-- RESULTS:START -->
Measured on a 3-page synthetic handbook, 5 questions, one fact per page
(Windows, CPU-only embeddings, `qwen3.5-4b` via Ollama, `top_k=3`):

| Metric | Value |
|---|---|
| recall@3 | **1.00** (5/5) |
| page hit rate (correct page in top-3) | **1.00** (5/5) |
| answer accuracy | **1.00** (5/5) |
| retrieval p50 / p95 | **31 ms / 39 ms** |
| answer p50 latency | 6.3 s (4B model, no streaming) |
| cold ingest (3 pages → 3 chunks) | ~8 s (includes model load) |

Caveat: five questions is a smoke test, not a benchmark. It shows the pipeline
retrieves the right page and grounds the answer; it does not establish
generalization.
<!-- RESULTS:END -->

## Design decisions

- **Citations are structural, not prompting.** `source` and `page` are stored with each chunk, so the API can report them even if the model ignores the instruction to cite.
- **Re-ingesting replaces rows.** `source` is the unit of identity; a second upload of the same filename deletes the old chunks inside one table, keeping retrieval clean.
- **Sync `def` endpoints.** FastAPI runs them in a threadpool; `async def` with blocking PDF/OCR/HTTP work would stall every concurrent request.
- **Client API keys are opt-in.** `ALLOW_CLIENT_API_KEYS=0` by default, because accepting keys from the browser turns the service into an open proxy.
- **Lazy heavy imports.** `lancedb`, `sentence-transformers`, `pymupdf` and `pytesseract` load on first use, so tests and cold starts stay fast.

## Limitations

- **Single-tenant, no auth.** Anyone who can reach the port can ingest and query. Put it behind a proxy with authentication before exposing it.
- **`all-MiniLM-L6-v2` is small.** It is fast and runs on CPU, but it loses on domain vocabulary; a stronger embedder or a reranker would raise recall.
- **No streaming.** Answers arrive as one JSON response.
- **Instagram ingestion needs the optional extra** (`uv sync --extra instagram`), and breaks whenever Instagram changes its markup.
- **LanceDB is local.** Multiple replicas would need a shared store.

## Roadmap

- [ ] Cross-encoder reranking of the top-20
- [ ] Streaming responses (SSE)
- [ ] Per-document collection management and deletion endpoint
- [ ] Helm chart + k3s deployment with Prometheus metrics

## License

MIT
