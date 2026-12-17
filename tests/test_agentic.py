from itertools import count

from langchain_core.messages import AIMessage, ToolMessage

from ragpat.models import UsageTracker
from ragpat.patterns.agentic import STEP_LIMIT_NOTE, AgenticRAG
from ragpat.patterns.graph import KnowledgeGraph
from ragpat.testing import FakeChatModel, text_of

ids = count()


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{next(ids)}"}])


def tool_results(messages):
    return [m.content for m in messages if isinstance(m, ToolMessage)]


def two_step_policy(messages):
    """Search for Heron's vendor, read the result, then search that vendor's renewal date."""
    results = tool_results(messages)
    if not results:
        return call("search_documents", query="Project Heron map data vendor")
    if len(results) == 1 and "Cartolabs" in results[0]:
        return call("search_documents", query="Cartolabs contract renewal")
    if any("30 June 2025" in r for r in results):
        return AIMessage(content="The Cartolabs contract renews on 30 June 2025 [vendors].")
    return AIMessage(content="I don't know.")


def test_agent_chains_two_searches(bm25, chunks):
    llm = FakeChatModel(rules=[(lambda m: True, two_step_policy)])
    tracker = UsageTracker()
    out = AgenticRAG(bm25, llm, chunks).answer(
        "When is the contract renewal for the map data vendor used by Project Heron?", {"callbacks": [tracker]}
    )
    assert "30 June 2025" in out.answer
    assert [t["args"]["query"] for t in out.trace if t["step"] == "tool_call"] == [
        "Project Heron map data vendor",
        "Cartolabs contract renewal",
    ]
    assert {"project-heron", "vendors"} <= set(out.sources)
    assert tracker.usage.model_calls == 3


def test_step_limit_forces_an_answer(bm25, chunks):
    def stubborn(messages):
        if STEP_LIMIT_NOTE in text_of(messages):
            return AIMessage(content="Best guess: I don't know.")
        return call("search_documents", query="anything")

    llm = FakeChatModel(rules=[(lambda m: True, stubborn)])
    out = AgenticRAG(bm25, llm, chunks, max_steps=3).answer("Unanswerable?")
    assert out.answer == "Best guess: I don't know."
    assert sum(1 for t in out.trace if t["step"] == "tool_call") == 3
    assert out.trace[-1]["agent_steps"] == 4


def test_graph_tool_is_offered_only_with_a_graph(bm25, chunks):
    assert [t.name for t in AgenticRAG(bm25, FakeChatModel(), chunks).tools] == ["search_documents"]
    kg = KnowledgeGraph()
    kg.add_triple("Project Heron", "uses vendor", "Cartolabs", "project-heron#0")
    agent = AgenticRAG(bm25, FakeChatModel(), chunks, kg=kg)
    assert [t.name for t in agent.tools] == ["search_documents", "graph_neighbours"]
    result = agent.tools[1].invoke(
        {"name": "graph_neighbours", "args": {"entity": "Heron"}, "id": "1", "type": "tool_call"}
    )
    assert "Cartolabs" in result.content and result.artifact[0].metadata["doc_id"] == "project-heron"
