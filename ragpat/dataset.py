"""The golden question set and the answer normaliser shared with scoring."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    question: str
    answer: str
    accept: list[list[str]]
    supporting_docs: list[str]
    computed: bool = False


def load_golden(path: str | Path = "data/golden.jsonl") -> list[Question]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [Question(**row) for row in rows]


def normalise(text: str) -> str:
    """Lowercase, turn punctuation into spaces (keeping digits and letters) and collapse whitespace,
    so '30 June, 2025' and '30 june 2025' compare equal."""
    text = text.lower().replace(",", "")
    text = re.sub(r"[^a-z0-9£$%.]+", " ", text)
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)
    return " ".join(text.split())


def contains_all(text: str, keywords: list[str]) -> bool:
    haystack = f" {normalise(text)} "
    return all(f" {normalise(k)} " in haystack for k in keywords)
