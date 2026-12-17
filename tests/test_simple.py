from langchain_core.messages import AIMessage

from ragpat.models import UsageTracker
from ragpat.patterns.simple import SimpleRAG
from ragpat.testing import FakeChatModel, last_human


def echo_if_in_context(messages):
    """Fake model: answers 310 only if the retrieved context actually contains the fleet size."""
    text = last_human(messages)
    return AIMessage(content="The fleet has 310 trucks [road-division]." if "310 trucks" in text else "I don't know.")


def test_simple_rag_retrieves_then_answers(bm25):
    llm = FakeChatModel(rules=[(lambda m: True, echo_if_in_context)])
    tracker = UsageTracker()
    out = SimpleRAG(bm25, llm).answer("How many trucks are in the Road division's fleet?", {"callbacks": [tracker]})
    assert "310" in out.answer
    assert "road-division" in out.sources
    assert tracker.usage.model_calls == 1
    assert out.trace[0]["step"] == "retrieve"


def test_prompt_contains_rules_question_and_cited_context(bm25):
    llm = FakeChatModel()
    SimpleRAG(bm25, llm).answer("Who leads the Platform engineering team?")
    system, human = llm.seen[0]
    assert "only the context" in system.content
    assert "Question: Who leads the Platform engineering team?" in human.content
    assert "[platform-team]" in human.content


def test_simple_rag_with_hybrid_retriever(hybrid):
    out = SimpleRAG(hybrid, FakeChatModel()).answer("In which city is Cartolabs based?")
    assert "vendors" in out.sources
    assert out.answer == "I don't know."
