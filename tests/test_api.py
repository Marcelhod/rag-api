from __future__ import annotations


def _upload(client, data: bytes, name: str = "handbook.pdf", mime: str = "application/pdf"):
    return client.post(
        "/api/rag/upload",
        files={"file": (name, data, mime)},
    )


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_upload_ingests_pdf(client, sample_pdf):
    response = _upload(client, sample_pdf)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["chunks"] > 0
    assert body["pages"] == 2
    assert body["source"] == "handbook.pdf"
    assert body["replaced"] is False


def test_reupload_replaces_instead_of_duplicating(client, sample_pdf):
    first = _upload(client, sample_pdf).json()
    second = _upload(client, sample_pdf).json()
    assert second["replaced"] is True
    assert second["chunks"] == first["chunks"]


def test_path_traversal_filename_is_rejected(client, sample_pdf):
    response = _upload(client, sample_pdf, name="../../etc/passwd.pdf")
    assert response.status_code == 400


def test_unsupported_extension_is_rejected(client):
    response = _upload(client, b"hello", name="notes.txt", mime="text/plain")
    assert response.status_code == 400


def test_empty_upload_is_rejected(client):
    response = _upload(client, b"", name="empty.pdf")
    assert response.status_code == 400


def test_chat_returns_answer_with_citations(client, sample_pdf):
    _upload(client, sample_pdf)
    response = client.post("/api/rag/chat", json={"question": "How many vacation days accrue?"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"].startswith("STUB ANSWER")
    assert body["route"] == "ollama"
    assert body["citations"], "citations must not be empty"
    citation = body["citations"][0]
    assert citation["source"] == "handbook.pdf"
    assert citation["page"] in (1, 2)
    assert citation["chunk_id"]
    assert 0 <= citation["score"] < 10


def test_chat_before_ingest_returns_conflict(client):
    response = client.post("/api/rag/chat", json={"question": "anything?"})
    assert response.status_code == 409


def test_empty_question_is_rejected(client, sample_pdf):
    _upload(client, sample_pdf)
    response = client.post("/api/rag/chat", json={"question": ""})
    assert response.status_code == 422


def test_client_supplied_api_key_is_refused_by_default(client, sample_pdf):
    _upload(client, sample_pdf)
    response = client.post(
        "/api/rag/chat",
        json={
            "question": "vacation?",
            "api_url": "https://api.example.com/v1/chat/completions",
            "api_key": "sk-test",
        },
    )
    assert response.status_code == 403


def test_top_k_is_bounded(client, sample_pdf):
    _upload(client, sample_pdf)
    response = client.post("/api/rag/chat", json={"question": "vacation?", "top_k": 99})
    assert response.status_code == 422


def test_server_side_cloud_route_needs_no_client_key(client, sample_pdf, monkeypatch):
    from app import rag_engine

    monkeypatch.setattr(rag_engine, "LLM_API_URL", "https://api.example.com/v1/chat/completions")
    monkeypatch.setattr(rag_engine, "LLM_API_KEY", "server-key")
    monkeypatch.setattr(rag_engine, "LLM_MODEL", "some-cloud-model")
    monkeypatch.setattr(
        rag_engine, "_call_cloud", lambda prompt, model, key, url: f"CLOUD ANSWER via {model} [1]"
    )

    _upload(client, sample_pdf)
    response = client.post("/api/rag/chat", json={"question": "How much vacation?"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["route"] == "cloud"
    assert body["model"] == "some-cloud-model"
    assert body["answer"].startswith("CLOUD ANSWER")


def test_optimizer_falls_back_to_original_when_rewrite_is_longer(client, monkeypatch):
    from app import rag_engine

    monkeypatch.setattr(
        rag_engine,
        "_call_ollama",
        lambda prompt, model: "a rewrite that is considerably longer than the input question",
    )
    result = rag_engine.optimize_prompt("short question")
    assert result["optimized_prompt"] == "short question"
    assert result["savings_percentage"] <= 0


def test_optimizer_reports_a_real_saving(client, monkeypatch):
    from app import rag_engine

    monkeypatch.setattr(rag_engine, "_call_ollama", lambda prompt, model: "vacation days?")
    result = rag_engine.optimize_prompt("could you please tell me how many vacation days accrue")
    assert result["optimized_tokens"] < result["original_tokens"]
    assert result["savings_percentage"] > 0


def test_legacy_table_without_metadata_is_rebuilt(client, sample_pdf):
    """A table written by an older version (text+vector only) must not break ingest."""
    import lancedb

    from app import rag_engine

    db = lancedb.connect(rag_engine.DB_DIR)
    db.create_table(
        rag_engine.TABLE_NAME,
        data=[{"text": "chunk from an older schema", "vector": [0.1] * 32}],
    )

    response = _upload(client, sample_pdf)
    assert response.status_code == 200, response.text
    assert response.json()["replaced"] is True
    assert response.json()["chunks"] > 0
