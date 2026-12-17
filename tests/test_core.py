import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from ragpat.config import Settings
from ragpat.corpus import load_documents, split_documents
from ragpat.models import Usage, UsageTracker
from ragpat.retrieval import (
    BM25Retriever,
    HybridRetriever,
    build_faiss,
    embed_chunks,
    faiss_from_vectors,
    make_hybrid,
    tokenize,
)
from ragpat.testing import FakeChatModel, fake_embeddings


def chunk(text: str, cid: str) -> Document:
    return Document(page_content=text, metadata={"doc_id": cid.split("#")[0], "chunk_id": cid, "title": ""})


CHUNKS = [
    chunk("Mira Osei leads the Atlas project.", "a#0"),
    chunk("The canteen serves lunch at noon.", "b#0"),
    chunk("Atlas ships in March.", "c#0"),
]


def test_load_and_split(tmp_path):
    (tmp_path / "alpha.md").write_text("# Alpha Team\n\n" + "\n\n".join(f"Fact {i}. " + "x" * 300 for i in range(5)))
    (tmp_path / "beta.md").write_text("No heading here.")
    docs = load_documents(tmp_path)
    assert [(d.metadata["doc_id"], d.metadata["title"]) for d in docs] == [("alpha", "Alpha Team"), ("beta", "beta")]
    chunks = split_documents(docs, chunk_size=400, chunk_overlap=50)
    alpha = [c for c in chunks if c.metadata["doc_id"] == "alpha"]
    assert len(alpha) > 1
    assert alpha[1].metadata["chunk_id"] == "alpha#1" and alpha[1].metadata["title"] == "Alpha Team"
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "missing")


def test_tokenize_drops_stopwords():
    assert tokenize("Who is the CEO of Halden?") == ["ceo", "halden"]


def test_bm25_ranks_exact_matches_and_skips_zero_scores():
    hits = BM25Retriever(docs=CHUNKS, k=3).invoke("Who leads Atlas?")
    assert hits[0].metadata["chunk_id"] == "a#0"
    assert {h.metadata["chunk_id"] for h in hits} == {"a#0", "c#0"}


def test_bm25_rejects_empty_corpus():
    with pytest.raises(ValueError):
        BM25Retriever(docs=[])


def test_hybrid_fuses_and_dedupes():
    bm25 = BM25Retriever(docs=CHUNKS, k=2)
    hybrid = HybridRetriever(retrievers=[bm25, bm25], k=5)
    hits = hybrid.invoke("Atlas")
    assert len({h.metadata["chunk_id"] for h in hits}) == len(hits) == 2


def test_make_hybrid_with_faiss():
    store = build_faiss(CHUNKS, fake_embeddings())
    hits = make_hybrid(CHUNKS, store, k=2).invoke("Who leads Atlas?")
    assert hits and hits[0].metadata["chunk_id"] in {"a#0", "c#0"}


def test_usage_tracker_counts_tokens_and_calls():
    model = FakeChatModel(rules=[(lambda m: True, lambda m: AIMessage(content="ok"))])
    tracker = UsageTracker()
    model.invoke("one two three", config={"callbacks": [tracker]})
    model.invoke("four", config={"callbacks": [tracker]})
    assert tracker.usage.model_calls == 2
    assert tracker.usage.input_tokens == 4 and tracker.usage.output_tokens == 2


def test_usage_cost():
    assert Usage(input_tokens=1_000_000, output_tokens=500_000).cost_usd(0.8, 4.0) == pytest.approx(2.8)


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("BEDROCK_CHAT_MODEL", "my-model")
    monkeypatch.setenv("RETRIEVAL_K", "7")
    s = Settings.from_env()
    assert s.chat_model == "my-model" and s.retrieval_k == 7


def test_faiss_rebuilds_from_stored_vectors_without_reembedding():
    emb = fake_embeddings()
    vectors = embed_chunks(CHUNKS, emb)
    store = faiss_from_vectors(CHUNKS, vectors, emb)
    assert store.similarity_search("Atlas ships in March.", k=1)[0].metadata["chunk_id"] == "c#0"
    with pytest.raises(ValueError):
        faiss_from_vectors(CHUNKS, vectors[:1], emb)
