"""GraphRAG: answer from an entity graph built from the documents.

Build time: the model reads each chunk and extracts (subject, relation, object)
triples. They go into a networkx graph where every edge remembers the chunk it
came from. Query time: find the entities the question mentions, walk their
neighbourhood up to `hops` steps, and answer from those facts plus the source
passages behind them.

This follows the "local search" idea from GraphRAG: following relationships lets
one question join facts that live in different documents, which is where plain
similarity search tends to fail.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import networkx as nx
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from ragpat.patterns.base import ANSWER_RULES, RAGAnswer, format_context, unique

EXTRACT_SYSTEM = (
    "Extract factual relationships from the passage as JSON. "
    'Return {"triples": [{"subject": ..., "relation": ..., "object": ...}]}. '
    "Use full proper names for people, teams, projects, companies, places and dates. "
    "Keep relations short, for example 'leads', 'reports to', 'uses vendor', 'based in', 'contract renewal'. "
    "Return only JSON."
)
LINK_SYSTEM = (
    "List the named entities (people, teams, projects, companies, divisions, offices, places) that the question "
    'mentions or clearly refers to. Return JSON: {"entities": [...]}. Return only JSON.'
)


def entity_key(name: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9£ ]+", " ", name.lower()).split())


def parse_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating ``` fences and surrounding prose."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


class KnowledgeGraph:
    def __init__(self) -> None:
        self.g = nx.MultiDiGraph()

    def add_triple(self, subject: str, relation: str, obj: str, chunk_id: str) -> None:
        s, o = entity_key(subject), entity_key(obj)
        if not s or not o or not relation.strip():
            return
        self.g.add_node(s, name=subject.strip())
        self.g.add_node(o, name=obj.strip())
        self.g.add_edge(s, o, relation=relation.strip(), chunk_id=chunk_id)

    def link(self, mentions: list[str], question: str) -> list[str]:
        """Match mentioned names to nodes: exact key, then containment either way.
        Also catches node names that appear verbatim in the question."""
        found: list[str] = []
        q = f" {entity_key(question)} "
        for node in self.g.nodes:
            if len(node) > 3 and f" {node} " in q:
                found.append(node)
        for mention in mentions:
            key = entity_key(mention)
            if not key:
                continue
            if key in self.g:
                found.append(key)
                continue
            found.extend(n for n in self.g.nodes if len(key) > 3 and (key in n or n in key))
        return unique(found)

    def neighbourhood(self, seeds: list[str], hops: int, max_edges: int = 40) -> list[tuple[str, str, str, str]]:
        """Edges within `hops` of the seeds, ignoring direction, nearest first."""
        undirected = self.g.to_undirected(as_view=True)
        dist: dict[str, int] = {}
        for seed in seeds:
            for node, d in nx.single_source_shortest_path_length(undirected, seed, cutoff=hops).items():
                dist[node] = min(d, dist.get(node, d))
        edges = []
        for s, o, data in self.g.edges(data=True):
            if s in dist and o in dist and min(dist[s], dist[o]) < hops:
                edges.append((min(dist[s], dist[o]), s, data["relation"], o, data["chunk_id"]))
        edges.sort(key=lambda e: e[0])
        return [(self.g.nodes[s]["name"], r, self.g.nodes[o]["name"], c) for _, s, r, o, c in edges[:max_edges]]

    def to_json(self) -> dict[str, Any]:
        return nx.node_link_data(self.g, edges="edges")

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> KnowledgeGraph:
        kg = cls()
        kg.g = nx.node_link_graph(data, directed=True, multigraph=True, edges="edges")
        return kg

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json()))

    @classmethod
    def load(cls, path: str | Path) -> KnowledgeGraph:
        return cls.from_json(json.loads(Path(path).read_text()))


def build_graph(chunks: list[Document], llm: BaseChatModel, config: RunnableConfig | None = None) -> KnowledgeGraph:
    """One extraction call per chunk. Malformed output for a chunk is skipped, not fatal."""
    kg = KnowledgeGraph()
    for chunk in chunks:
        reply = llm.invoke([SystemMessage(EXTRACT_SYSTEM), HumanMessage(chunk.page_content)], config=config).content
        for t in parse_json(str(reply)).get("triples", []):
            if isinstance(t, dict) and {"subject", "relation", "object"} <= t.keys():
                kg.add_triple(str(t["subject"]), str(t["relation"]), str(t["object"]), chunk.metadata["chunk_id"])
    return kg


class GraphRAG:
    name = "graph"

    def __init__(
        self, kg: KnowledgeGraph, chunks: list[Document], llm: BaseChatModel, hops: int = 2, max_passages: int = 5
    ) -> None:
        self.kg = kg
        self.by_chunk = {c.metadata["chunk_id"]: c for c in chunks}
        self.llm = llm
        self.hops = hops
        self.max_passages = max_passages

    def answer(self, question: str, config: RunnableConfig | None = None) -> RAGAnswer:
        reply = self.llm.invoke([SystemMessage(LINK_SYSTEM), HumanMessage(question)], config=config).content
        mentions = [str(e) for e in parse_json(str(reply)).get("entities", [])]
        seeds = self.kg.link(mentions, question)
        facts = self.kg.neighbourhood(seeds, self.hops) if seeds else []

        # Passages behind the facts, most-cited first.
        counts = Counter(c for *_, c in facts if c in self.by_chunk)
        passages = [self.by_chunk[c] for c, _ in counts.most_common(self.max_passages)]

        fact_lines = "\n".join(
            f"- {s} --{r}--> {o} [{self.by_chunk[c].metadata['doc_id'] if c in self.by_chunk else '?'}]"
            for s, r, o, c in facts
        )
        prompt = (
            f"Facts from the knowledge graph:\n{fact_lines or '(none found)'}\n\n"
            f"Source passages:\n{format_context(passages) or '(none)'}\n\nQuestion: {question}"
        )
        out = self.llm.invoke([SystemMessage(ANSWER_RULES), HumanMessage(prompt)], config=config).content
        return RAGAnswer(
            answer=str(out).strip(),
            sources=unique([p.metadata["doc_id"] for p in passages]),
            chunk_ids=[p.metadata["chunk_id"] for p in passages],
            trace=[
                {"step": "link_entities", "mentions": mentions, "nodes": seeds},
                {"step": "expand", "hops": self.hops, "facts": len(facts)},
                {"step": "generate"},
            ],
        )
