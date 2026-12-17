"""Index artefacts on local disk. S3 upload and download arrive in M8."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from ragpat.patterns.graph import KnowledgeGraph

CHUNKS, VECTORS, GRAPH = "chunks.jsonl", "vectors.json", "graph.json"


def save_local_artefacts(
    folder: str | Path, chunks: list[Document], vectors: list[list[float]], kg: KnowledgeGraph
) -> None:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    with (out / CHUNKS).open("w") as f:
        for c in chunks:
            f.write(json.dumps({"text": c.page_content, "metadata": c.metadata}) + "\n")
    (out / VECTORS).write_text(json.dumps(vectors))
    kg.save(out / GRAPH)


def load_local_artefacts(folder: str | Path) -> dict[str, Any] | None:
    """Returns chunks, vectors and kg if all three files exist, else None (build from scratch)."""
    base = Path(folder)
    if not all((base / name).exists() for name in (CHUNKS, VECTORS, GRAPH)):
        return None
    chunks = [
        Document(page_content=row["text"], metadata=row["metadata"])
        for row in map(json.loads, (base / CHUNKS).read_text().splitlines())
    ]
    return {
        "chunks": chunks,
        "vectors": json.loads((base / VECTORS).read_text()),
        "kg": KnowledgeGraph.load(base / GRAPH),
    }


ARTEFACTS = (CHUNKS, VECTORS, GRAPH)


def build_index(settings: Any, llm: Any, embeddings: Any, folder: str | Path) -> Path:
    """Chunk the corpus, embed every chunk once and extract the graph, then save all three as JSON."""
    from ragpat.corpus import load_documents, split_documents
    from ragpat.patterns.graph import build_graph
    from ragpat.retrieval import embed_chunks

    chunks = split_documents(load_documents(settings.corpus_dir))
    vectors = embed_chunks(chunks, embeddings)
    kg = build_graph(chunks, llm)
    save_local_artefacts(folder, chunks, vectors, kg)
    return Path(folder)


def upload_artefacts(s3: Any, bucket: str, prefix: str, folder: str | Path) -> list[str]:
    keys = []
    for name in ARTEFACTS:
        key = f"{prefix.rstrip('/')}/{name}"
        s3.upload_file(str(Path(folder) / name), bucket, key)
        keys.append(key)
    return keys


def download_artefacts(s3: Any, bucket: str, prefix: str, folder: str | Path) -> Path:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    for name in ARTEFACTS:
        s3.download_file(bucket, f"{prefix.rstrip('/')}/{name}", str(out / name))
    return out
