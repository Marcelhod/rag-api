"""Retrieval-augmented generation engine.

Pipeline: parse (PDF / image / OCR) -> chunk -> embed -> LanceDB -> retrieve -> generate.

Design notes:
- Chunks carry `source`, `page` and a content-addressed `chunk_id`, so answers
  can cite pages and re-ingesting a document is idempotent.
- Heavy imports (lancedb, sentence-transformers, pymupdf, pytesseract) live
  inside functions so the module imports quickly and tests can stub them.
- Generation goes either to a local Ollama instance or to any
  OpenAI-compatible endpoint. Client-supplied credentials are refused unless
  ALLOW_CLIENT_API_KEYS=1.
"""

from __future__ import annotations

import hashlib
import io
import os
from dataclasses import dataclass, field
from typing import Any, Iterable

# --- CONFIG -----------------------------------------------------------------
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
DEFAULT_FALLBACK = "qwen3.5:4b"
TESSERACT_PATH = os.getenv("TESSERACT_CMD", "")
DB_DIR = os.getenv("RAG_DB_DIR", "./data/lancedb")
TABLE_NAME = os.getenv("RAG_TABLE_NAME", "rag_table")
# Columns a usable table must have; anything older is rebuilt on next ingest.
REQUIRED_COLUMNS = ("source", "page", "chunk_id")
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "100"))
TOP_K = int(os.getenv("RAG_TOP_K", "4"))
ALLOW_CLIENT_API_KEYS = os.getenv("ALLOW_CLIENT_API_KEYS", "0") == "1"
# Optional server-side cloud model. Set these to offer a "cloud" route without
# ever accepting a key from the browser.
LLM_API_URL = os.getenv("LLM_API_URL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
MAX_INSTRUCTION_CHARS = 4000

_embeddings: Any = None
if TESSERACT_PATH and os.path.exists(TESSERACT_PATH):
    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


class RagError(Exception):
    """Raised for user-facing failures; the router maps it to HTTP status."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class Citation:
    source: str
    page: int | None
    chunk_id: str
    score: float
    snippet: str


@dataclass
class IngestResult:
    source: str
    pages: int
    chunks: int
    replaced: bool = False


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    model: str = ""
    route: str = ""


# --- LAZY SINGLETONS --------------------------------------------------------
class MiniLMEmbeddings:
    """Thin wrapper over sentence-transformers.

    Deliberately not LangChain's HuggingFaceEmbeddings: that class is
    deprecated and pulls in the whole langchain-community dependency tree.
    """

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode([text], normalize_embeddings=True, convert_to_numpy=True)
        return vector[0].tolist()


def get_embeddings() -> Any:
    global _embeddings
    if _embeddings is None:
        _embeddings = MiniLMEmbeddings(EMBEDDING_MODEL)
    return _embeddings


def set_embeddings(embeddings: Any) -> None:
    """Test seam: inject a fake embedding model."""
    global _embeddings
    _embeddings = embeddings


def _connect():
    import lancedb

    return lancedb.connect(DB_DIR)


def _table_names(db: Any) -> list[str]:
    try:
        return list(db.list_tables().tables)
    except Exception:
        return list(db.table_names())


def _table(db: Any):
    if TABLE_NAME in _table_names(db):
        return db.open_table(TABLE_NAME)
    return None


# --- HELPERS ----------------------------------------------------------------
def get_best_model(requested_model: str | None = None) -> str:
    if requested_model and requested_model.lower() not in {"string", "none", ""}:
        return requested_model
    env_model = os.getenv("OLLAMA_MODEL")
    if env_model:
        return env_model
    try:
        import requests

        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        if response.status_code == 200:
            models = response.json().get("models", [])
            if models:
                return models[0]["name"]
    except Exception:
        pass
    return DEFAULT_FALLBACK


def _chunk_id(source: str, page: int | None, index: int, text: str) -> str:
    raw = f"{source}|{page}|{index}|{text}".encode("utf-8", "ignore")
    return hashlib.sha256(raw).hexdigest()[:16]


def split_text(text: str) -> list[dict[str, Any]]:
    """Split text into chunks, dropping exact duplicates within the document."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    seen: set[str] = set()
    chunks: list[dict[str, Any]] = []
    for piece in splitter.split_text(text):
        normalized = " ".join(piece.split())
        if len(normalized) < 20 or normalized in seen:
            continue
        seen.add(normalized)
        chunks.append({"text": piece, "text_key": normalized})
    return chunks


# --- INGESTION --------------------------------------------------------------
def _ingest_pages(pages: Iterable[tuple[int, str]], source: str) -> IngestResult:
    rows: list[dict[str, Any]] = []
    page_count = 0
    global_index = 0

    for page_number, page_text in pages:
        page_count += 1
        if not page_text.strip():
            continue
        for chunk in split_text(page_text):
            rows.append(
                {
                    "text": chunk["text"],
                    "text_key": chunk["text_key"],
                    "source": source,
                    "page": page_number,
                    "chunk_index": global_index,
                    "chunk_id": _chunk_id(source, page_number, global_index, chunk["text"]),
                }
            )
            global_index += 1

    if not rows:
        raise RagError("No extractable text found in the document.", 422)

    vectors = get_embeddings().embed_documents([row["text"] for row in rows])
    for row, vector in zip(rows, vectors):
        row["vector"] = vector

    db = _connect()
    if TABLE_NAME not in _table_names(db):
        db.create_table(TABLE_NAME, data=rows)
        return IngestResult(source=source, pages=page_count, chunks=len(rows))

    # Re-ingesting a document replaces its previous rows, so uploads are
    # idempotent instead of duplicating every chunk.
    table = db.open_table(TABLE_NAME)
    if set(REQUIRED_COLUMNS) - set(table.schema.names):
        # A table written by an older version lacks the metadata columns
        # (source/page/chunk_id). It cannot be migrated in place, and the index
        # is a rebuildable cache, so replace it.
        db.drop_table(TABLE_NAME)
        db.create_table(TABLE_NAME, data=rows)
        return IngestResult(source=source, pages=page_count, chunks=len(rows), replaced=True)

    escaped = source.replace("'", "''")
    before = table.count_rows()
    table.delete(f"source = '{escaped}'")
    replaced = table.count_rows() < before
    table.add(rows)
    return IngestResult(source=source, pages=page_count, chunks=len(rows), replaced=replaced)


def ingest_pdf_bytes(data: bytes, source: str) -> IngestResult:
    import pymupdf
    from PIL import Image

    def pages() -> Iterable[tuple[int, str]]:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            for number, page in enumerate(doc, start=1):
                text = page.get_text()
                if not text.strip():
                    # Scanned page: fall back to OCR.
                    import pytesseract

                    pix = page.get_pixmap()
                    image = Image.open(io.BytesIO(pix.tobytes("png")))
                    text = pytesseract.image_to_string(image)
                yield number, text

    return _ingest_pages(pages(), source)


def ingest_image_bytes(data: bytes, source: str) -> IngestResult:
    import pytesseract
    from PIL import Image

    text = pytesseract.image_to_string(Image.open(io.BytesIO(data)))
    return _ingest_pages([(1, text)], source)


def _ocr_bytes(data: bytes) -> str:
    import pytesseract
    from PIL import Image

    return pytesseract.image_to_string(Image.open(io.BytesIO(data)))


def ingest_instagram(url: str) -> IngestResult:
    try:
        import instaloader
    except ImportError as exc:  # optional dependency
        raise RagError(
            "Instagram ingestion requires the optional dependency: "
            "uv sync --extra instagram",
            501,
        ) from exc

    import requests

    loader = instaloader.Instaloader()
    if "/p/" in url:
        shortcode = url.split("/p/")[1].split("/")[0]
    elif "/reel/" in url:
        shortcode = url.split("/reel/")[1].split("/")[0]
    else:
        raise RagError("Invalid Instagram URL format.")

    post = instaloader.Post.from_shortcode(loader.context, shortcode)
    text = ""
    if post.is_sidecar:
        for node in post.get_sidecar_nodes():
            if not node.is_video:
                text += _ocr_bytes(requests.get(node.display_url, timeout=30).content) + "\n"
    elif not post.is_video:
        text += _ocr_bytes(requests.get(post.url, timeout=30).content) + "\n"

    if not text.strip():
        raise RagError("No text could be extracted from the Instagram post.", 422)
    return _ingest_pages([(1, text)], f"instagram:{shortcode}")


# --- QUERY ------------------------------------------------------------------
def _build_prompt(question: str, hits: list[dict[str, Any]]) -> str:
    blocks = []
    for index, hit in enumerate(hits, start=1):
        location = f"{hit['source']}"
        if hit.get("page"):
            location += f" p.{hit['page']}"
        blocks.append(f"[{index}] ({location})\n{hit['text']}")
    context = "\n\n".join(blocks)
    return (
        "Answer the question using ONLY the context below. "
        "Cite sources as [1], [2] matching the numbered blocks. "
        "If the context does not contain the answer, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


def _call_ollama(prompt: str, model: str) -> str:
    import requests

    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False, "think": False},
        timeout=120,
    )
    if response.status_code != 200:
        raise RagError(f"Ollama error: {response.text[:300]}", 502)
    return response.json().get("response", "")


def _call_cloud(prompt: str, model: str, api_key: str, api_url: str) -> str:
    import requests

    response = requests.post(
        api_url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
        },
        timeout=120,
    )
    if response.status_code != 200:
        raise RagError(f"Cloud API error: {response.text[:300]}", 502)
    return response.json()["choices"][0]["message"]["content"]


def retrieve(question: str, top_k: int = TOP_K) -> tuple[list[dict[str, Any]], list[Citation]]:
    """Return raw hits plus citations for a question, without generating."""
    if not question.strip():
        raise RagError("Question must not be empty.")

    db = _connect()
    table = _table(db)
    if table is None:
        raise RagError("No documents ingested yet. Upload a file first.", 409)

    query_vector = get_embeddings().embed_query(question)
    hits = table.search(query_vector).limit(top_k).to_list()
    citations = [
        Citation(
            source=hit.get("source", "unknown"),
            page=hit.get("page"),
            chunk_id=hit.get("chunk_id", ""),
            score=round(float(hit.get("_distance", 0.0)), 4),
            snippet=hit.get("text", "")[:240],
        )
        for hit in hits
    ]
    return hits, citations


def query_rag(
    question: str,
    model: str | None = None,
    api_key: str | None = None,
    api_url: str | None = None,
    top_k: int = TOP_K,
) -> Answer:
    hits, citations = retrieve(question, top_k)
    prompt = _build_prompt(question, hits)

    if api_url:
        if not api_key:
            raise RagError("An API key is required for a cloud model.")
        if not ALLOW_CLIENT_API_KEYS:
            raise RagError(
                "Client-supplied API keys are disabled on this deployment. "
                "Set ALLOW_CLIENT_API_KEYS=1 to allow them, or configure "
                "LLM_API_URL/LLM_API_KEY on the server.",
                403,
            )
        text = _call_cloud(prompt, model or "", api_key, api_url)
        return Answer(text=text, citations=citations, model=model or "", route="cloud")

    if LLM_API_URL and LLM_API_KEY:
        selected = model or LLM_MODEL
        text = _call_cloud(prompt, selected, LLM_API_KEY, LLM_API_URL)
        return Answer(text=text, citations=citations, model=selected, route="cloud")

    selected = get_best_model(model)
    return Answer(
        text=_call_ollama(prompt, selected),
        citations=citations,
        model=selected,
        route="ollama",
    )


# --- PROMPT OPTIMIZER -------------------------------------------------------
def optimize_prompt(user_question: str) -> dict[str, Any]:
    """Rewrite a question to be more token-efficient, reporting both versions.

    Never reports a saving it did not achieve: if the rewrite is longer, the
    original is returned instead.
    """
    if not user_question.strip():
        raise RagError("Question must not be empty.")
    if len(user_question) > MAX_INSTRUCTION_CHARS:
        raise RagError(f"Question exceeds {MAX_INSTRUCTION_CHARS} characters.")

    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")

        def count(value: str) -> int:
            return len(encoding.encode(value))

    except Exception:

        def count(value: str) -> int:
            return max(1, len(value) // 4)

    original_tokens = count(user_question)
    rewrite_prompt = (
        "Rewrite the user question to be as concise and clear as possible.\n"
        "Preserve every name, number, date and negation exactly. "
        "Do not answer it. Output only the rewritten question.\n\n"
        f"User Question: {user_question}\nRewritten:"
    )

    try:
        optimized = _call_ollama(rewrite_prompt, get_best_model()).strip()
    except RagError:
        optimized = ""

    optimized_tokens = count(optimized) if optimized else original_tokens
    if not optimized or optimized_tokens >= original_tokens:
        optimized, optimized_tokens = user_question, original_tokens

    return {
        "original_prompt": user_question,
        "original_tokens": original_tokens,
        "optimized_prompt": optimized,
        "optimized_tokens": optimized_tokens,
        "savings_percentage": (
            round(((original_tokens - optimized_tokens) / original_tokens) * 100, 2)
            if original_tokens
            else 0.0
        ),
    }
