"""Ingest pipeline: loader → parser → cleaner → chunker → metadata enricher."""

from __future__ import annotations

from pathlib import Path

from src.chunking.hierarchical import HierarchicalChunker
from src.config import Config, get_config
from src.loaders.langchain_docs import LangChainDocsLoader
from src.loaders.sitemap import SitemapLoader
from src.loaders.url_manifest import save_manifest
from src.preprocessing.cleaner import DocumentCleaner
from src.preprocessing.normalizer import DocumentNormalizer


def save_chunks(
    chunks: list,
    path: Path,
    merge_existing: bool = False,
) -> None:
    """Persist chunks, optionally merging them into the existing corpus by ID."""
    import json

    by_id: dict[str, dict] = {}
    if merge_existing and path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                chunk = json.loads(line)
                by_id[chunk["chunk_id"]] = chunk

    for chunk in chunks:
        serialized = chunk.to_dict() if hasattr(chunk, "to_dict") else chunk
        by_id[serialized["chunk_id"]] = serialized

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for chunk in by_id.values():
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def ingest(
    urls: list[str] | None = None,
    source: str = "langchain",
    config: Config | None = None,
) -> list[Path]:
    """
    Full ingestion pipeline:
    docs source → crawler/loader → parser → cleaner → chunker → metadata enricher
    """
    config = config or get_config()

    if source == "langchain":
        loader = LangChainDocsLoader(config)
        documents = loader.load(urls)
    elif urls:
        loader = SitemapLoader(config)
        documents = loader.load(urls)
    else:
        sources_file = config.raw_data_dir / "langchain" / "sources.txt"
        if sources_file.exists():
            loader = SitemapLoader(config)
            documents = loader.load_from_file(sources_file)
        else:
            loader = LangChainDocsLoader(config)
            documents = loader.load()

    cleaner = DocumentCleaner()
    normalizer = DocumentNormalizer()
    documents = normalizer.normalize(cleaner.clean(documents))

    save_manifest(documents, config)

    chunker = HierarchicalChunker()
    chunks = chunker.chunk(documents)

    processed_dir = config.processed_data_dir / "chunks"
    chunks_path = processed_dir / "chunks.jsonl"
    save_chunks(chunks, chunks_path, merge_existing=bool(urls))

    return [doc.raw_path for doc in documents if doc.raw_path]
