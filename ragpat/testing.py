"""Offline stand-ins for Bedrock, used by the tests and by `--fake` runs.

FakeChatModel answers from a list of rules: the first rule whose predicate
matches the conversation builds the reply. Unlike LangChain's
GenericFakeChatModel it supports bind_tools, so LangGraph agents can run on it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

Rule = tuple[Callable[[list[BaseMessage]], bool], Callable[[list[BaseMessage]], AIMessage]]


def text_of(messages: list[BaseMessage]) -> str:
    return "\n".join(m.content if isinstance(m.content, str) else str(m.content) for m in messages)


def last_human(messages: list[BaseMessage]) -> str:
    for m in reversed(messages):
        if m.type == "human":
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


class FakeChatModel(BaseChatModel):
    rules: list[Rule] = Field(default_factory=list)
    default: str = "I don't know."
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-rules"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen.append(list(messages))
        reply = next((build(messages) for match, build in self.rules if match(messages)), None)
        if reply is None:
            reply = AIMessage(content=self.default)
        if reply.usage_metadata is None:
            inp = len(text_of(messages).split())
            out = len(str(reply.content).split())
            reply.usage_metadata = {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out}
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> FakeChatModel:
        return self


def fake_embeddings() -> Embeddings:
    return DeterministicFakeEmbedding(size=64)
