"""Retrievers: BM25 (lexical), FAISS (semantic) and a hybrid of both.

BM25 is implemented here rather than with rank_bm25, whose IDF goes to zero for
terms that appear in half the documents, which breaks small corpora like this one.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field, PrivateAttr

STOPWORDS = frozenset(
    "a an and are as at be by did do does for from has have he her his how in is it its of on or she that the "
    "their them they this to was were what when where which who whom whose why will with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25Retriever(BaseRetriever):
    """Okapi BM25 over chunk text and title. Strong on names, ids and exact terms."""

    docs: list[Document]
    k: int = 5
    k1: float = 1.5
    b: float = 0.75
    _tf: list[Counter] = PrivateAttr()
    _len: list[int] = PrivateAttr()
    _avg: float = PrivateAttr()
    _idf: dict[str, float] = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        if not self.docs:
            raise ValueError("no documents to index")
        self._tf = [Counter(tokenize(f"{d.metadata.get('title', '')} {d.page_content}")) for d in self.docs]
        self._len = [sum(c.values()) for c in self._tf]
        self._avg = sum(self._len) / len(self._len)
        df: Counter[str] = Counter()
        for c in self._tf:
            df.update(c.keys())
        n = len(self.docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        terms = tokenize(query)
        scores = []
        for i, tf in enumerate(self._tf):
            s = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    s += (
                        self._idf[t]
                        * f
                        * (self.k1 + 1)
                        / (f + self.k1 * (1 - self.b + self.b * self._len[i] / self._avg))
                    )
            scores.append(s)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.docs[i] for i in order[: self.k] if scores[i] > 0]


def embed_chunks(docs: list[Document], embeddings: Embeddings) -> list[list[float]]:
    """Embed chunk text once, at index-build time. The vectors are saved as JSON
    so the service can rebuild the index without calling the embedding model."""
    return embeddings.embed_documents([d.page_content for d in docs])


def faiss_from_vectors(docs: list[Document], vectors: list[list[float]], embeddings: Embeddings) -> FAISS:
    """Rebuild a FAISS index from stored vectors. Deliberately avoids FAISS.load_local,
    which unpickles its docstore: artefacts come from S3, and unpickling a tampered
    file would run arbitrary code. Plain JSON vectors carry no such risk."""
    if len(docs) != len(vectors):
        raise ValueError("docs and vectors differ in length")
    pairs = [(d.page_content, v) for d, v in zip(docs, vectors, strict=True)]
    return FAISS.from_embeddings(pairs, embeddings, metadatas=[d.metadata for d in docs])


def build_faiss(docs: list[Document], embeddings: Embeddings) -> FAISS:
    return faiss_from_vectors(docs, embed_chunks(docs, embeddings), embeddings)


class HybridRetriever(BaseRetriever):
    """Reciprocal rank fusion of several retrievers: score = sum of 1 / (c + rank).
    Combines BM25's precision on names with embeddings' recall on paraphrases."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    retrievers: list[BaseRetriever]
    k: int = 5
    c: int = Field(default=60, description="RRF constant; 60 is the value from the original paper")

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        scores: dict[str, float] = {}
        by_id: dict[str, Document] = {}
        for retriever in self.retrievers:
            for rank, doc in enumerate(retriever.invoke(query, config={"callbacks": run_manager.get_child()})):
                key = doc.metadata.get("chunk_id") or doc.page_content
                by_id.setdefault(key, doc)
                scores[key] = scores.get(key, 0.0) + 1.0 / (self.c + rank + 1)
        ranked = sorted(scores, key=scores.get, reverse=True)
        return [by_id[key] for key in ranked[: self.k]]


def make_hybrid(docs: list[Document], vectorstore: FAISS, k: int = 5) -> HybridRetriever:
    return HybridRetriever(
        retrievers=[BM25Retriever(docs=docs, k=k), vectorstore.as_retriever(search_kwargs={"k": k})], k=k
    )
