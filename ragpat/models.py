"""Bedrock model factories and a callback that meters every model call."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import LLMResult

from ragpat.config import Settings


def bedrock_chat(settings: Settings) -> BaseChatModel:
    from langchain_aws import ChatBedrockConverse

    return ChatBedrockConverse(model=settings.chat_model, region_name=settings.aws_region, temperature=0)


def bedrock_embeddings(settings: Settings) -> Embeddings:
    from langchain_aws import BedrockEmbeddings

    return BedrockEmbeddings(model_id=settings.embed_model, region_name=settings.aws_region)


@dataclass
class Usage:
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    model_seconds: float = 0.0

    def cost_usd(self, input_per_m: float, output_per_m: float) -> float:
        return (self.input_tokens * input_per_m + self.output_tokens * output_per_m) / 1_000_000


@dataclass
class UsageTracker(BaseCallbackHandler):
    """Pass in `config={"callbacks": [tracker]}` to count tokens, calls and model time
    for everything a chain or graph does while answering one question."""

    usage: Usage = field(default_factory=Usage)
    _starts: dict[UUID, float] = field(default_factory=dict)

    def on_chat_model_start(self, serialized: dict[str, Any], messages: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._starts[run_id] = time.perf_counter()

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], *, run_id: UUID, **kwargs: Any) -> None:
        self._starts[run_id] = time.perf_counter()

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        started = self._starts.pop(run_id, None)
        if started is not None:
            self.usage.model_seconds += time.perf_counter() - started
        self.usage.model_calls += 1
        for generations in response.generations:
            for gen in generations:
                meta = getattr(getattr(gen, "message", None), "usage_metadata", None) or {}
                self.usage.input_tokens += meta.get("input_tokens", 0)
                self.usage.output_tokens += meta.get("output_tokens", 0)
