"""Assemble the three patterns from a corpus, a chat model and embeddings."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever

from ragpat.config import Settings
from ragpat.corpus import load_documents, split_documents
from ragpat.patterns.agentic import AgenticRAG
from ragpat.patterns.base import Pattern
from ragpat.patterns.graph import GraphRAG, KnowledgeGraph, build_graph
from ragpat.patterns.simple import SimpleRAG
from ragpat.retrieval import build_faiss, faiss_from_vectors, make_hybrid

PATTERNS = ("simple", "graph", "agentic")


@dataclass
class Components:
    chunks: list[Document]
    retriever: BaseRetriever
    kg: KnowledgeGraph
    llm: BaseChatModel


def build_components(
    settings: Settings,
    llm: BaseChatModel,
    embeddings: Embeddings,
    vectors: list[list[float]] | None = None,
    kg: KnowledgeGraph | None = None,
    chunks: list[Document] | None = None,
) -> Components:
    """Use prebuilt artefacts (chunks, vectors, graph) when given; otherwise build them now."""
    chunks = chunks or split_documents(load_documents(settings.corpus_dir))
    store = faiss_from_vectors(chunks, vectors, embeddings) if vectors else build_faiss(chunks, embeddings)
    retriever = make_hybrid(chunks, store, k=settings.retrieval_k)
    kg = kg if kg is not None else build_graph(chunks, llm)
    return Components(chunks=chunks, retriever=retriever, kg=kg, llm=llm)


def make_pattern(name: str, c: Components, settings: Settings) -> Pattern:
    if name == "simple":
        return SimpleRAG(c.retriever, c.llm)
    if name == "graph":
        return GraphRAG(c.kg, c.chunks, c.llm, hops=settings.graph_hops, max_passages=settings.retrieval_k)
    if name == "agentic":
        return AgenticRAG(c.retriever, c.llm, c.chunks, kg=c.kg, max_steps=settings.agent_max_steps)
    raise ValueError(f"unknown pattern {name!r}; choose from {', '.join(PATTERNS)}")
