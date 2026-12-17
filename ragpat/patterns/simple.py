"""Simple RAG: retrieve the top-k chunks, put them in the prompt, answer.

One retrieval, one model call. Cheap and fast, and good when the answer sits in
one or two chunks that share words or meaning with the question.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig, RunnableLambda, RunnableParallel, RunnablePassthrough

from ragpat.patterns.base import ANSWER_RULES, RAGAnswer, format_context, unique

PROMPT = ChatPromptTemplate.from_messages(
    [("system", ANSWER_RULES), ("human", "Context:\n{context}\n\nQuestion: {question}")]
)


class SimpleRAG:
    name = "simple"

    def __init__(self, retriever: BaseRetriever, llm: BaseChatModel) -> None:
        self.retriever = retriever
        self.llm = llm
        # Retrieve once, then both keep the documents (for scoring) and generate from them.
        self.chain = RunnableParallel(docs=retriever, question=RunnablePassthrough()) | RunnableParallel(
            docs=RunnableLambda(lambda x: x["docs"]),
            answer=(
                RunnableLambda(lambda x: {"context": format_context(x["docs"]), "question": x["question"]})
                | PROMPT
                | llm
                | StrOutputParser()
            ),
        )

    def answer(self, question: str, config: RunnableConfig | None = None) -> RAGAnswer:
        out = self.chain.invoke(question, config=config)
        docs = out["docs"]
        return RAGAnswer(
            answer=out["answer"].strip(),
            sources=unique([d.metadata["doc_id"] for d in docs]),
            chunk_ids=[d.metadata.get("chunk_id", "") for d in docs],
            trace=[{"step": "retrieve", "chunks": [d.metadata.get("chunk_id") for d in docs]}, {"step": "generate"}],
        )
