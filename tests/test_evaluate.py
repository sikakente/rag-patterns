import json

import pytest

from ragpat.config import Settings
from ragpat.dataset import Question, load_golden
from ragpat.evaluate import evaluate, is_correct, recall, result_document, summarise
from ragpat.index import load_local_artefacts, save_local_artefacts
from ragpat.patterns.base import RAGAnswer
from ragpat.patterns.graph import KnowledgeGraph
from ragpat.pipeline import build_components, make_pattern
from ragpat.report import load_results, render, replace_section
from ragpat.testing import FakeChatModel, fake_embeddings

Q = Question(
    id="m01",
    type="multi_hop",
    question="?",
    answer="Cartolabs; Sofia Marchetti",
    accept=[["cartolabs", "sofia marchetti"]],
    supporting_docs=["incident-2024-07", "vendors"],
)


class Canned:
    name = "canned"

    def __init__(self, answer, sources, fail=False):
        self._a, self._s, self._fail = answer, sources, fail

    def answer(self, question, config=None):
        if self._fail:
            raise RuntimeError("boom")
        return RAGAnswer(answer=self._a, sources=self._s)


def test_is_correct_needs_all_keywords_and_rejects_abstentions():
    assert is_correct("Cartolabs, owned by Sofia Marchetti.", Q)
    assert not is_correct("Cartolabs.", Q)
    assert not is_correct("I don't know. Maybe Cartolabs and Sofia Marchetti?", Q)


def test_recall_against_supporting_docs():
    assert recall(["vendors"], Q) == 0.5
    assert recall(["vendors", "incident-2024-07", "people"], Q) == 1.0


def test_evaluate_and_summarise_including_errors():
    rows = evaluate(Canned("Cartolabs; Sofia Marchetti", ["vendors"]), [Q, Q])
    rows += evaluate(Canned("", [], fail=True), [Q])
    s = summarise(rows)
    assert s["questions"] == 3 and s["accuracy"] == pytest.approx(0.667, abs=1e-3)
    assert s["accuracy_by_type"] == {"multi_hop": pytest.approx(0.667, abs=1e-3)}
    assert s["errors"] == 1 and rows[-1].error.startswith("RuntimeError")


def test_report_renders_and_refuses_fake_results(tmp_path):
    rows = evaluate(Canned("Cartolabs; Sofia Marchetti", ["vendors"]), [Q])
    (tmp_path / "simple.json").write_text(json.dumps(result_document("simple", "m", rows, False, {})))
    body = render(load_results(tmp_path))
    assert "| simple | 100% |" in body
    (tmp_path / "graph.json").write_text(json.dumps(result_document("graph", "m", rows, True, {})))
    with pytest.raises(ValueError, match="fake"):
        load_results(tmp_path)
    assert replace_section("a<!-- RESULTS:START -->x<!-- RESULTS:END -->b", "y") == (
        "a<!-- RESULTS:START -->\ny\n<!-- RESULTS:END -->b"
    )


def test_end_to_end_all_patterns_with_fakes_and_artefact_round_trip(tmp_path):
    settings = Settings(corpus_dir="data/corpus", agent_max_steps=2)
    c = build_components(settings, FakeChatModel(), fake_embeddings())
    vectors = fake_embeddings().embed_documents([d.page_content for d in c.chunks])
    save_local_artefacts(tmp_path, c.chunks, vectors, c.kg)
    loaded = load_local_artefacts(tmp_path)
    assert loaded and len(loaded["chunks"]) == len(c.chunks) and isinstance(loaded["kg"], KnowledgeGraph)
    c2 = build_components(settings, FakeChatModel(), fake_embeddings(), **loaded)
    golden = load_golden()[:3]
    for name in ("simple", "graph", "agentic"):
        rows = evaluate(make_pattern(name, c2, settings), golden)
        assert len(rows) == 3 and all(r.error is None for r in rows), name
    assert load_local_artefacts(tmp_path / "missing") is None
