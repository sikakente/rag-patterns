"""What every pattern returns, so the eval harness can score them the same way."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig


@dataclass
class RAGAnswer:
    answer: str
    sources: list[str] = field(default_factory=list)
    chunk_ids: list[str] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)


class Pattern(Protocol):
    name: str

    def answer(self, question: str, config: RunnableConfig | None = None) -> RAGAnswer: ...


def format_context(docs: list[Document]) -> str:
    """Render chunks for a prompt, each tagged with its document id so the model can cite it."""
    return "\n\n".join(f"[{d.metadata.get('doc_id', '?')}] {d.page_content}" for d in docs)


def unique(items: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for item in items:
        seen.setdefault(item, None)
    return list(seen)


ANSWER_RULES = (
    "Answer the question using only the context provided. "
    "If the context does not contain the answer, reply exactly: I don't know. "
    "Be concise: give the answer first, in one or two sentences. "
    "Cite the documents you used by their ids in square brackets, for example [vendors]."
)
