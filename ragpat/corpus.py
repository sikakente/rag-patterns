"""Load markdown documents and split them into overlapping chunks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    text: str


def load_documents(folder: str | Path) -> list[Document]:
    """Each .md file is one document; its id is the file stem and its title the first heading."""
    docs = []
    for path in sorted(Path(folder).glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        first = text.splitlines()[0] if text else ""
        title = first.lstrip("# ").strip() if first.startswith("#") else path.stem
        docs.append(Document(id=path.stem, title=title, text=text))
    if not docs:
        raise FileNotFoundError(f"no .md documents in {folder}")
    return docs


def chunk_document(doc: Document, max_chars: int = 800, overlap_paragraphs: int = 1) -> list[Chunk]:
    """Pack whole paragraphs into chunks of at most max_chars, repeating the last
    paragraph(s) of each chunk at the start of the next so facts that span a
    boundary stay retrievable. A paragraph longer than max_chars becomes its own chunk."""
    paragraphs = [p.strip() for p in doc.text.split("\n\n") if p.strip()]
    chunks: list[list[str]] = []
    current: list[str] = []
    for para in paragraphs:
        if current and len("\n\n".join([*current, para])) > max_chars:
            chunks.append(current)
            current = current[-overlap_paragraphs:] if overlap_paragraphs else []
            if current and len("\n\n".join([*current, para])) > max_chars:
                current = []
        current.append(para)
    if current:
        chunks.append(current)
    return [
        Chunk(id=f"{doc.id}#{i}", doc_id=doc.id, title=doc.title, text="\n\n".join(parts))
        for i, parts in enumerate(chunks)
    ]


def chunk_corpus(docs: list[Document], max_chars: int = 800) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, max_chars=max_chars)]
