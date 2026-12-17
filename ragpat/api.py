"""HTTP API: POST /ask runs one pattern on one question; GET /health reports readiness.

On Lambda, the first request after a cold start downloads the index artefacts
from S3 into /tmp and builds the patterns; later requests reuse them.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ragpat.config import Settings
from ragpat.models import UsageTracker
from ragpat.patterns.base import Pattern
from ragpat.pipeline import PATTERNS, Components, build_components, make_pattern


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    pattern: Literal["simple", "graph", "agentic"] = "simple"


class AskResponse(BaseModel):
    pattern: str
    answer: str
    sources: list[str]
    trace: list[dict]
    model_calls: int
    input_tokens: int
    output_tokens: int
    latency_s: float


def bedrock_components() -> Components:
    """Production wiring: artefacts from S3 (or a local folder), Bedrock models."""
    import boto3

    from ragpat.index import download_artefacts, load_local_artefacts
    from ragpat.models import bedrock_chat, bedrock_embeddings

    settings = Settings.from_env()
    folder = settings.local_index_dir
    if settings.artefact_bucket:
        folder = "/tmp/index"
        download_artefacts(boto3.client("s3"), settings.artefact_bucket, settings.artefact_prefix, folder)
    artefacts = load_local_artefacts(folder)
    if artefacts is None:
        raise RuntimeError(f"index artefacts not found in {folder}; run `ragpat build-index` first")
    return build_components(settings, bedrock_chat(settings), bedrock_embeddings(settings), **artefacts)


def create_app(components_factory: Callable[[], Components] = bedrock_components) -> FastAPI:
    app = FastAPI(title="rag-patterns", version="0.1.0")
    settings = Settings.from_env()

    @lru_cache(maxsize=1)
    def patterns() -> dict[str, Pattern]:
        c = components_factory()
        return {name: make_pattern(name, c, settings) for name in PATTERNS}

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "patterns": list(PATTERNS), "loaded": patterns.cache_info().currsize > 0}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        tracker = UsageTracker()
        start = time.perf_counter()
        try:
            out = patterns()[req.pattern].answer(req.question, {"callbacks": [tracker]})
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"pattern failed: {type(exc).__name__}") from exc
        return AskResponse(
            pattern=req.pattern,
            answer=out.answer,
            sources=out.sources,
            trace=out.trace,
            model_calls=tracker.usage.model_calls,
            input_tokens=tracker.usage.input_tokens,
            output_tokens=tracker.usage.output_tokens,
            latency_s=round(time.perf_counter() - start, 3),
        )

    return app


_handler = None


def handler(event, context):
    """AWS Lambda entry point. The ASGI adapter is created once per container and reused."""
    global _handler
    if _handler is None:
        from mangum import Mangum

        _handler = Mangum(create_app(), lifespan="off")
    return _handler(event, context)
