"""Settings, read from environment variables so nothing sensitive lives in code.

Model ids differ by account and region: set them to models you have enabled in
Amazon Bedrock (Bedrock console > Model access). Cross-region inference profile
ids such as "eu.anthropic..." also work.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    aws_region: str = "us-east-1"
    chat_model: str = "anthropic.claude-3-5-haiku-20241022-v1:0"
    embed_model: str = "amazon.titan-embed-text-v2:0"
    artefact_bucket: str = ""
    artefact_prefix: str = "rag-patterns/index"
    local_index_dir: str = ".cache/index"
    corpus_dir: str = "data/corpus"
    retrieval_k: int = 5
    graph_hops: int = 2
    agent_max_steps: int = 6

    @classmethod
    def from_env(cls) -> Settings:
        d = cls()
        return cls(
            aws_region=os.environ.get("AWS_REGION", d.aws_region),
            chat_model=os.environ.get("BEDROCK_CHAT_MODEL", d.chat_model),
            embed_model=os.environ.get("BEDROCK_EMBED_MODEL", d.embed_model),
            artefact_bucket=os.environ.get("ARTEFACT_BUCKET", d.artefact_bucket),
            artefact_prefix=os.environ.get("ARTEFACT_PREFIX", d.artefact_prefix),
            local_index_dir=os.environ.get("LOCAL_INDEX_DIR", d.local_index_dir),
            corpus_dir=os.environ.get("CORPUS_DIR", d.corpus_dir),
            retrieval_k=int(os.environ.get("RETRIEVAL_K", d.retrieval_k)),
            graph_hops=int(os.environ.get("GRAPH_HOPS", d.graph_hops)),
            agent_max_steps=int(os.environ.get("AGENT_MAX_STEPS", d.agent_max_steps)),
        )
