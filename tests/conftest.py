"""Shared test fixtures.

Tests never download a model or touch the network: a deterministic fake
embedding model is injected, and the LLM call is stubbed.
"""

from __future__ import annotations

import hashlib
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import rag_engine  # noqa: E402

DIM = 32


class FakeEmbeddings:
    """Deterministic bag-of-hashes embedding; similar text -> similar vector."""

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * DIM
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode()).digest()
            for index in range(DIM):
                vector[index] += (digest[index % len(digest)] / 255.0) - 0.5
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


@pytest.fixture(autouse=True)
def isolated_engine(tmp_path, monkeypatch):
    """Point the engine at a throwaway database and stub the LLM."""
    monkeypatch.setattr(rag_engine, "DB_DIR", str(tmp_path / "lancedb"))
    monkeypatch.setattr(rag_engine, "TABLE_NAME", "test_table")
    rag_engine.set_embeddings(FakeEmbeddings())

    def fake_ollama(prompt: str, model: str) -> str:
        return f"STUB ANSWER from {model} [1]"

    monkeypatch.setattr(rag_engine, "_call_ollama", fake_ollama)
    yield
    rag_engine.set_embeddings(None)


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    return TestClient(app)


@pytest.fixture
def sample_pdf():
    """Build a small in-memory PDF with distinguishable page text."""
    import pymupdf

    doc = pymupdf.open()
    page_one = doc.new_page()
    page_one.insert_text(
        (72, 100),
        "Employee handbook section one. Vacation days accrue monthly at 1.67 days "
        "per month for full time employees.",
    )
    page_two = doc.new_page()
    page_two.insert_text(
        (72, 100),
        "Expense policy section two. Reimbursements require receipts submitted "
        "within thirty days of purchase.",
    )
    data = doc.tobytes()
    doc.close()
    return data
