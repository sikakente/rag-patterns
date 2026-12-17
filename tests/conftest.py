import pytest

from ragpat.corpus import load_documents, split_documents
from ragpat.retrieval import BM25Retriever, build_faiss, make_hybrid
from ragpat.testing import fake_embeddings


@pytest.fixture(scope="session")
def chunks():
    return split_documents(load_documents("data/corpus"))


@pytest.fixture(scope="session")
def bm25(chunks):
    return BM25Retriever(docs=chunks, k=4)


@pytest.fixture(scope="session")
def hybrid(chunks):
    return make_hybrid(chunks, build_faiss(chunks, fake_embeddings()), k=4)
