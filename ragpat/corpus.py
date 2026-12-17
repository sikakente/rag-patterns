"""Load markdown files as LangChain documents and split them into chunks."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_documents(folder: str | Path) -> list[Document]:
    """One document per .md file. metadata: doc_id (file stem) and title (first heading)."""
    docs = []
    for path in sorted(Path(folder).glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        first = text.splitlines()[0] if text else ""
        title = first.lstrip("# ").strip() if first.startswith("#") else path.stem
        docs.append(Document(page_content=text, metadata={"doc_id": path.stem, "title": title}))
    if not docs:
        raise FileNotFoundError(f"no .md documents in {folder}")
    return docs


def split_documents(docs: list[Document], chunk_size: int = 800, chunk_overlap: int = 120) -> list[Document]:
    """Split on paragraphs first, then sentences. Each chunk keeps its document's metadata
    plus a stable chunk_id like 'people#2'."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=["\n\n", "\n", ". ", " "]
    )
    chunks: list[Document] = []
    for doc in docs:
        for i, piece in enumerate(splitter.split_text(doc.page_content)):
            meta = {**doc.metadata, "chunk_id": f"{doc.metadata['doc_id']}#{i}"}
            chunks.append(Document(page_content=piece, metadata=meta))
    return chunks
