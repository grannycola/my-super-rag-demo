"""Tests for safe incremental ingestion."""

import json
from dataclasses import replace
from pathlib import Path

from src.config import get_config
from src.ingest import save_chunks
from src.loaders.base import LoadedDocument
from src.loaders.url_manifest import load_manifest, save_manifest


def test_save_chunks_merges_existing_corpus(tmp_path: Path):
    path = tmp_path / "chunks.jsonl"
    save_chunks(
        [{"chunk_id": "old", "text": "old content"}],
        path,
    )

    save_chunks(
        [
            {"chunk_id": "old", "text": "updated content"},
            {"chunk_id": "new", "text": "new content"},
        ],
        path,
        merge_existing=True,
    )

    chunks = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert chunks == [
        {"chunk_id": "old", "text": "updated content"},
        {"chunk_id": "new", "text": "new content"},
    ]


def test_save_manifest_preserves_existing_entries(tmp_path: Path):
    config = replace(get_config(), raw_data_dir=tmp_path / "raw")
    raw_dir = config.raw_data_dir / "langchain"
    first_path = raw_dir / "first.md"
    second_path = raw_dir / "second.md"

    save_manifest(
        [
            LoadedDocument(
                source_url="https://docs.example/first.md",
                title="First",
                content="first",
                doc_type="markdown",
                raw_path=first_path,
            )
        ],
        config,
    )
    save_manifest(
        [
            LoadedDocument(
                source_url="https://docs.example/second.md",
                title="Second",
                content="second",
                doc_type="markdown",
                raw_path=second_path,
            )
        ],
        config,
    )

    assert load_manifest(config) == {
        "first.md": "https://docs.example/first.md",
        "second.md": "https://docs.example/second.md",
    }
