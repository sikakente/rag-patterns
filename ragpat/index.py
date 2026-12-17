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
