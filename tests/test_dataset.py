from pathlib import Path

from ragpat.corpus import load_documents
from ragpat.dataset import contains_all, load_golden, normalise

DOCS = {d.metadata["doc_id"]: d.page_content for d in load_documents("data/corpus")}
GOLDEN = load_golden("data/golden.jsonl")


def test_golden_set_shape():
    assert len(GOLDEN) >= 20
    assert len({q.id for q in GOLDEN}) == len(GOLDEN)
    assert {q.type for q in GOLDEN} == {"single_hop", "multi_hop", "aggregation"}
    for q in GOLDEN:
        assert q.accept and all(q.accept), q.id
        if q.type == "multi_hop":
            assert len(q.supporting_docs) >= 2, f"{q.id} is multi-hop but cites one document"


def test_supporting_documents_exist():
    for q in GOLDEN:
        missing = [d for d in q.supporting_docs if d not in DOCS]
        assert not missing, f"{q.id} cites missing documents {missing}"


def test_every_answer_is_stated_in_its_supporting_documents():
    for q in GOLDEN:
        if q.computed:
            continue
        evidence = "\n".join(DOCS[d] for d in q.supporting_docs)
        assert any(contains_all(evidence, alt) for alt in q.accept), f"{q.id}: answer not found in supporting docs"


def test_reference_answers_satisfy_their_own_accept_rules():
    for q in GOLDEN:
        assert any(contains_all(q.answer, alt) for alt in q.accept), q.id


def test_corpus_is_marked_fictional():
    assert "fictional" in DOCS["company"].lower()
    assert Path("data/corpus").is_dir()


def test_normalise_and_contains_all():
    assert normalise("30 June, 2025!") == "30 june 2025"
    assert normalise("£1.2 million.") == "£1.2 million"
    assert contains_all("It was Sofia Marchetti at Cartolabs.", ["cartolabs", "sofia marchetti"])
    assert not contains_all("Cartolabs only", ["cartolabs", "marchetti"])
    assert not contains_all("3100 trucks", ["310"])
