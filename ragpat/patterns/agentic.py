"""Agentic RAG: a LangGraph agent that decides what to look up, one step at a time.

The model gets two tools: search the document chunks, and list a graph entity's
neighbours. It can search, read what came back, refine the query, follow a
relationship, and only answer once it has what it needs. That loop is what lets
it handle questions whose second lookup depends on the first answer. The cost is
more model calls per question, so a hard step limit keeps it bounded.

Graph:  START -> agent --(tool calls?)--> tools -> agent ... -> END
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from ragpat.patterns.base import ANSWER_RULES, RAGAnswer, format_context, unique
from ragpat.patterns.graph import KnowledgeGraph

AGENT_SYSTEM = (
    "You answer questions about a company's internal documents. Use the tools to find evidence before answering. "
    "Questions may need several lookups: use what one search returns to decide the next search. "
    "Use graph_neighbours to follow relationships between people, teams, projects, vendors and offices. "
    "When you have enough evidence, stop calling tools and give the final answer. " + ANSWER_RULES
)
STEP_LIMIT_NOTE = "You have reached the step limit. Give your best final answer now from the evidence above."


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    steps: int


def make_tools(retriever: BaseRetriever, kg: KnowledgeGraph | None, chunks: list[Document]) -> list[BaseTool]:
    by_chunk = {c.metadata["chunk_id"]: c for c in chunks}

    @tool(response_format="content_and_artifact")
    def search_documents(query: str) -> tuple[str, list[Document]]:
        """Search the company documents. Returns the most relevant passages, each tagged with its document id."""
        docs = retriever.invoke(query)
        return format_context(docs) or "No matching passages.", docs

    tools: list[BaseTool] = [search_documents]

    if kg is not None:

        @tool(response_format="content_and_artifact")
        def graph_neighbours(entity: str) -> tuple[str, list[Document]]:
            """List known relationships of a named entity (person, team, project, vendor, office), one hop out."""
            seeds = kg.link([entity], entity)
            facts = kg.neighbourhood(seeds, hops=1) if seeds else []
            if not facts:
                return f"No relationships found for {entity!r}.", []
            lines = [f"- {s} --{r}--> {o}" for s, r, o, _ in facts]
            docs = [by_chunk[c] for c in unique([c for *_, c in facts]) if c in by_chunk]
            return "\n".join(lines), docs

        tools.append(graph_neighbours)
    return tools


class AgenticRAG:
    name = "agentic"

    def __init__(
        self,
        retriever: BaseRetriever,
        llm: BaseChatModel,
        chunks: list[Document],
        kg: KnowledgeGraph | None = None,
        max_steps: int = 6,
    ) -> None:
        self.tools = make_tools(retriever, kg, chunks)
        self.llm = llm
        self.llm_with_tools = llm.bind_tools(self.tools)
        self.max_steps = max_steps
        self.graph = self._build()

    def _build(self) -> Any:
        def agent(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
            if state["steps"] >= self.max_steps:
                reply = self.llm.invoke([*state["messages"], HumanMessage(STEP_LIMIT_NOTE)], config=config)
                reply = AIMessage(content=reply.content, usage_metadata=reply.usage_metadata)  # drop tool calls
            else:
                reply = self.llm_with_tools.invoke(state["messages"], config=config)
            return {"messages": [reply], "steps": state["steps"] + 1}

        def route(state: AgentState) -> str:
            last = state["messages"][-1]
            return "tools" if isinstance(last, AIMessage) and last.tool_calls else END

        builder = StateGraph(AgentState)
        builder.add_node("agent", agent)
        builder.add_node("tools", ToolNode(self.tools))
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", route, {"tools": "tools", END: END})
        builder.add_edge("tools", "agent")
        return builder.compile()

    def answer(self, question: str, config: RunnableConfig | None = None) -> RAGAnswer:
        config = {**(config or {}), "recursion_limit": 2 * self.max_steps + 5}
        state = self.graph.invoke(
            {"messages": [SystemMessage(AGENT_SYSTEM), HumanMessage(question)], "steps": 0}, config=config
        )
        messages = state["messages"]
        docs: list[Document] = []
        trace: list[dict[str, Any]] = []
        for m in messages:
            if isinstance(m, AIMessage) and m.tool_calls:
                trace.extend({"step": "tool_call", "tool": c["name"], "args": c["args"]} for c in m.tool_calls)
            if isinstance(m, ToolMessage) and isinstance(m.artifact, list):
                docs.extend(d for d in m.artifact if isinstance(d, Document))
        trace.append({"step": "generate", "agent_steps": state["steps"]})
        final = messages[-1].content if messages else ""
        return RAGAnswer(
            answer=str(final).strip(),
            sources=unique([d.metadata["doc_id"] for d in docs]),
            chunk_ids=unique([d.metadata.get("chunk_id", "") for d in docs]),
            trace=trace,
        )
