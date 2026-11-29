from __future__ import annotations

import os

import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from app.rag_engine import OLLAMA_URL
from app.routers import rag

app = FastAPI(
    title="Universal RAG API",
    description="Local-first retrieval-augmented generation with source citations.",
    version="0.2.0",
)

# Default to same-origin only. Set ALLOWED_ORIGINS="*" for a local demo, or a
# comma-separated list such as "https://app.example.com".
_origins = [origin.strip() for origin in os.getenv("ALLOWED_ORIGINS", "").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

app.include_router(rag.router, prefix="/api/rag", tags=["RAG"])


@app.get("/api/models")
def list_models() -> dict:
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        if response.status_code == 200:
            return {"models": [m["name"] for m in response.json().get("models", [])]}
    except Exception:
        pass
    return {"models": []}


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def read_root() -> str:
    with open(os.path.join("static", "index.html"), "r", encoding="utf-8") as handle:
        return handle.read()
