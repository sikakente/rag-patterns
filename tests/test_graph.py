import json

from langchain_core.messages import AIMessage

from ragpat.models import UsageTracker
from ragpat.patterns.graph import GraphRAG, KnowledgeGraph, build_graph, parse_json
from ragpat.testing import FakeChatModel, last_human, text_of

# Hand-written extractions standing in for the model, keyed on passage content.
EXTRACTIONS = {
    "Heron uses map and traffic data": [
        {"subject": "Project Heron", "relation": "uses vendor", "object": "Cartolabs"},
        {"subject": "Sofia Marchetti", "relation": "lead engineer of", "object": "Project Heron"},
    ],
    "Cartolabs contract is due for renewal": [
        {"subject": "Cartolabs", "relation": "contract renewal", "object": "30 June 2025"},
        {"subject": "Cartolabs", "relation": "based in", "object": "Lyon"},
    ],
}


def extractor(messages):
    passage = last_human(messages)
    triples = [t for key, ts in EXTRACTIONS.items() if key in passage for t in ts]
    return AIMessage(content="```json\n" + json.dumps({"triples": triples}) + "\n```")


def is_extract(m):
    return "Extract factual relationships" in text_of(m)


def is_link(m):
    return "List the named entities" in text_of(m)


def make_llm():
    return FakeChatModel(
        rules=[
            (is_extract, extractor),
            (is_link, lambda m: AIMessage(content='{"entities": ["Project Heron"]}')),
            (
                lambda m: "30 June 2025" in last_human(m),
                lambda m: AIMessage(content="It renews on 30 June 2025 [vendors]."),
            ),
        ]
    )


def test_build_graph_extracts_triples_with_provenance(chunks):
    kg = build_graph(chunks, make_llm())
    assert kg.g.has_edge("project heron", "cartolabs")
    edge = next(iter(kg.g.get_edge_data("project heron", "cartolabs").values()))
    assert edge["relation"] == "uses vendor" and edge["chunk_id"].startswith("project-heron#")


def test_two_hop_question_joins_two_documents(chunks):
    llm = make_llm()
    kg = build_graph(chunks, llm)
    tracker = UsageTracker()
    out = GraphRAG(kg, chunks, llm, hops=2).answer(
        "When is the contract renewal for the map data vendor used by Project Heron?", {"callbacks": [tracker]}
    )
    assert "30 June 2025" in out.answer
    assert {"project-heron", "vendors"} <= set(out.sources)
    assert out.trace[0]["nodes"][0] == "project heron"
    assert tracker.usage.model_calls == 2  # link + answer


def test_one_hop_does_not_reach_the_renewal_date(chunks):
    llm = make_llm()
    kg = build_graph(chunks, llm)
    facts = kg.neighbourhood(["project heron"], hops=1)
    assert ("Project Heron", "uses vendor", "Cartolabs") in [f[:3] for f in facts]
    assert not any(f[2] == "30 June 2025" for f in facts)


def test_graph_round_trips_through_json(chunks, tmp_path):
    kg = build_graph(chunks, make_llm())
    path = tmp_path / "graph.json"
    kg.save(path)
    again = KnowledgeGraph.load(path)
    assert set(again.g.edges()) == set(kg.g.edges())


def test_malformed_extraction_is_skipped(chunks):
    llm = FakeChatModel(rules=[(is_extract, lambda m: AIMessage(content="not json at all"))])
    assert build_graph(chunks[:3], llm).g.number_of_edges() == 0


def test_parse_json_variants():
    assert parse_json('Sure! {"a": 1} hope that helps') == {"a": 1}
    assert parse_json("[1, 2]") == {}
    assert parse_json("{broken") == {}


def test_no_linked_entities_still_answers(chunks):
    llm = FakeChatModel(rules=[(is_link, lambda m: AIMessage(content='{"entities": []}'))])
    out = GraphRAG(KnowledgeGraph(), chunks, llm).answer("What is the weather?")
    assert out.answer == "I don't know." and out.sources == []
