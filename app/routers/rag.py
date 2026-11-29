"""HTTP surface for the RAG engine.

Endpoints are plain `def` so FastAPI runs them in its threadpool: parsing a PDF,
running OCR, and calling an LLM are blocking operations, and doing them inside
`async def` would freeze the event loop for every other request.
"""

from __future__ import annotations

import os
import uuid

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.rag_engine import (
    RagError,
    ingest_image_bytes,
    ingest_instagram,
    ingest_pdf_bytes,
    optimize_prompt,
    query_rag,
)

router = APIRouter()

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(25 * 1024 * 1024)))
ALLOWED_EXTENSIONS = {".pdf": "pdf", ".png": "image", ".jpg": "image", ".jpeg": "image"}


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    model: str | None = None
    api_key: str | None = None
    api_url: str | None = None
    top_k: int = Field(default=4, ge=1, le=20)


class URLRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)


class OptimizeRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class CitationOut(BaseModel):
    source: str
    page: int | None
    chunk_id: str
    score: float
    snippet: str


class AnswerOut(BaseModel):
    answer: str
    citations: list[CitationOut]
    model: str
    route: str


class IngestOut(BaseModel):
    message: str
    source: str
    pages: int
    chunks: int
    replaced: bool


def _safe_source(filename: str) -> tuple[str, str]:
    """Validate an upload filename and return (source, kind).

    Only the basename is used, separators and traversal are rejected outright,
    and the stored source keeps the original name for readable citations while
    the file on disk gets a random name.
    """
    name = (filename or "").strip()
    if not name or "/" in name or "\\" in name or ".." in name:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    kind = ALLOWED_EXTENSIONS.get(os.path.splitext(name)[1].lower())
    if not kind:
        raise HTTPException(
            status_code=400,
            detail="Only PDFs and images (PNG/JPG) are supported.",
        )
    return name, kind


def _store_upload(file: UploadFile, data: bytes) -> str:
    """Persist the upload under a random name; return the temporary path."""
    os.makedirs("temp", exist_ok=True)
    path = os.path.join("temp", f"{uuid.uuid4().hex}{os.path.splitext(file.filename or '')[1]}")
    with open(path, "wb") as buffer:
        buffer.write(data)
    return path


@router.post("/upload", response_model=IngestOut)
def upload_file(file: UploadFile = File(...)) -> IngestOut:
    source, kind = _safe_source(file.filename or "")

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")

    try:
        if kind == "pdf":
            result = ingest_pdf_bytes(data, source)
        else:
            result = ingest_image_bytes(data, source)
    except RagError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except Exception as exc:
        message = str(exc)
        if "tesseract" in message.lower():
            raise HTTPException(
                status_code=503,
                detail=(
                    "This file has no text layer, so OCR is required, but Tesseract "
                    "is not installed. Install it and set TESSERACT_CMD, or run the "
                    "Docker image which includes it."
                ),
            ) from exc
        raise HTTPException(status_code=422, detail=f"Ingestion failed: {message}") from exc

    return IngestOut(
        message=f"Ingested {result.chunks} chunks from {result.pages} page(s).",
        source=result.source,
        pages=result.pages,
        chunks=result.chunks,
        replaced=result.replaced,
    )


@router.post("/ingest_url", response_model=IngestOut)
def ingest_url(request: URLRequest) -> IngestOut:
    if "instagram.com" not in request.url:
        raise HTTPException(
            status_code=400, detail="Only Instagram URLs are supported currently."
        )
    try:
        result = ingest_instagram(request.url)
    except RagError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    return IngestOut(
        message=f"Ingested {result.chunks} chunks.",
        source=result.source,
        pages=result.pages,
        chunks=result.chunks,
        replaced=result.replaced,
    )


@router.post("/chat", response_model=AnswerOut)
def chat(request: QueryRequest) -> AnswerOut:
    try:
        answer = query_rag(
            question=request.question,
            model=request.model,
            api_key=request.api_key,
            api_url=request.api_url,
            top_k=request.top_k,
        )
    except RagError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    return AnswerOut(
        answer=answer.text,
        citations=[
            CitationOut(
                source=cite.source,
                page=cite.page,
                chunk_id=cite.chunk_id,
                score=cite.score,
                snippet=cite.snippet,
            )
            for cite in answer.citations
        ],
        model=answer.model,
        route=answer.route,
    )


@router.post("/optimize_prompt")
def optimize(request: OptimizeRequest) -> dict:
    try:
        return optimize_prompt(request.question)
    except RagError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
