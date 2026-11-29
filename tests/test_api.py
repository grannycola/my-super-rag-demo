"""Tests for FastAPI endpoints."""

import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api.app import create_app


def test_health_endpoint():
    client = TestClient(create_app())
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "vector_store" in data
    assert "retrieval_hit_rate" in data


def test_health_includes_retrieval_hit_rate(tmp_path, monkeypatch):
    report_path = tmp_path / "retrieval_eval.json"
    report_path.write_text(json.dumps({"hit_rate": 0.4}), encoding="utf-8")
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path))

    client = TestClient(create_app())
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["retrieval_hit_rate"] == 0.4


def test_ingest_requires_admin_key(monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", "test-admin-key")
    client = TestClient(create_app())

    response = client.post("/ingest", json={"source": "langchain"})
    assert response.status_code == 401

    response = client.post(
        "/ingest",
        json={"source": "langchain"},
        headers={"X-Admin-Key": "wrong-key"},
    )
    assert response.status_code == 401


def test_incremental_ingest_embeds_only_requested_urls(monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", "test-admin-key")
    client = TestClient(create_app())
    requested_url = "https://docs.example/new.md"
    chunks = [
        {"chunk_id": "old", "source_url": "https://docs.example/old.md"},
        {"chunk_id": "new-1", "source_url": requested_url},
        {"chunk_id": "new-2", "source_url": requested_url},
    ]

    with (
        patch("src.api.app.ingest.ingest", return_value=[Path("new.md")]),
        patch("src.api.app.chunk.chunk_documents", return_value=chunks),
        patch("src.api.app.embed.embed_and_store", return_value=2) as embed_mock,
    ):
        response = client.post(
            "/ingest",
            json={"source": "langchain", "urls": [requested_url]},
            headers={"X-Admin-Key": "test-admin-key"},
        )

    assert response.status_code == 200
    assert response.json()["chunks_indexed"] == 2
    embed_mock.assert_called_once_with(chunks[1:])


def test_evaluate_requires_admin_key(monkeypatch):
    monkeypatch.setenv("ADMIN_API_KEY", "test-admin-key")
    client = TestClient(create_app())

    response = client.post("/evaluate")
    assert response.status_code == 401

    response = client.post("/evaluate", headers={"X-Admin-Key": "wrong-key"})
    assert response.status_code == 401


def test_admin_endpoints_disabled_without_key(monkeypatch):
    monkeypatch.delenv("ADMIN_API_KEY", raising=False)
    client = TestClient(create_app())

    response = client.post("/ingest", json={"source": "langchain"}, headers={"X-Admin-Key": "any"})
    assert response.status_code == 503

    response = client.post("/evaluate", headers={"X-Admin-Key": "any"})
    assert response.status_code == 503


def _chunk(text: str = "chunk text") -> dict:
    return {
        "rank": 1,
        "chunk_id": "c1",
        "title": "Title",
        "source_url": "https://docs.example/a.md",
        "section": "",
        "snippet": text[:20],
        "text": text,
    }


def test_retrieve_rejects_oversized_question_and_top_k():
    from src.api.schemas import MAX_QUESTION_CHARS, MAX_TOP_K

    client = TestClient(create_app())
    with patch("src.retrieve.retrieve") as mock_retrieve:
        too_long = client.post("/retrieve", json={"question": "x" * (MAX_QUESTION_CHARS + 1)})
        empty = client.post("/retrieve", json={"question": ""})
        big_k = client.post("/retrieve", json={"question": "ok", "top_k": MAX_TOP_K + 1})

    assert too_long.status_code == 422
    assert empty.status_code == 422
    assert big_k.status_code == 422
    mock_retrieve.assert_not_called()


def test_generate_limits_chunk_count_and_truncates_chunk_text():
    from src.api.schemas import MAX_CHUNK_CHARS, MAX_CHUNKS

    client = TestClient(create_app())
    response = client.post(
        "/generate",
        json={"question": "q", "chunks": [_chunk()] * (MAX_CHUNKS + 1)},
    )
    assert response.status_code == 422

    result = {"answer": "a", "citations": [], "refused": False, "context_chunks": []}
    with patch("src.api.app.generate.generate_answer", return_value=result) as mock_generate:
        response = client.post(
            "/generate",
            json={"question": "q", "chunks": [_chunk("y" * (MAX_CHUNK_CHARS + 500))]},
        )

    assert response.status_code == 200
    sent_chunks = mock_generate.call_args.args[1]
    assert len(sent_chunks[0]["text"]) == MAX_CHUNK_CHARS
