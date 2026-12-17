"""Score a pattern on the golden set: correctness, retrieval recall, tokens, cost, latency."""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass
from typing import Any

from ragpat.dataset import Question, contains_all
from ragpat.models import UsageTracker
from ragpat.patterns.base import Pattern

ABSTAIN = "i don't know"


def is_correct(answer: str, q: Question) -> bool:
    """Correct when every keyword of at least one accepted alternative appears in the answer.
    An abstention never counts, even if it happens to echo a keyword."""
    if answer.strip().lower().startswith(ABSTAIN):
        return False
    return any(contains_all(answer, alt) for alt in q.accept)


def recall(sources: list[str], q: Question) -> float:
    gold = set(q.supporting_docs)
    return len(gold & set(sources)) / len(gold) if gold else 1.0


@dataclass
class Row:
    id: str
    type: str
    question: str
    answer: str
    expected: str
    correct: bool
    recall: float
    sources: list[str]
    model_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    error: str | None = None


def evaluate(
    pattern: Pattern, questions: list[Question], input_per_m: float = 0.0, output_per_m: float = 0.0
) -> list[Row]:
    rows = []
    for q in questions:
        tracker = UsageTracker()
        start = time.perf_counter()
        try:
            out = pattern.answer(q.question, {"callbacks": [tracker]})
            answer, sources, error = out.answer, out.sources, None
        except Exception as exc:  # one bad question should not sink the run
            answer, sources, error = "", [], f"{type(exc).__name__}: {exc}"
        u = tracker.usage
        rows.append(
            Row(
                id=q.id,
                type=q.type,
                question=q.question,
                answer=answer,
                expected=q.answer,
                correct=is_correct(answer, q) if error is None else False,
                recall=round(recall(sources, q), 3),
                sources=sources,
                model_calls=u.model_calls,
                input_tokens=u.input_tokens,
                output_tokens=u.output_tokens,
                cost_usd=round(u.cost_usd(input_per_m, output_per_m), 6),
                latency_s=round(time.perf_counter() - start, 3),
                error=error,
            )
        )
    return rows


def summarise(rows: list[Row]) -> dict[str, Any]:
    def acc(rs: list[Row]) -> float | None:
        return round(sum(r.correct for r in rs) / len(rs), 3) if rs else None

    types = sorted({r.type for r in rows})
    lat = sorted(r.latency_s for r in rows)
    return {
        "questions": len(rows),
        "accuracy": acc(rows),
        "accuracy_by_type": {t: acc([r for r in rows if r.type == t]) for t in types},
        "mean_recall": round(statistics.mean(r.recall for r in rows), 3) if rows else None,
        "mean_model_calls": round(statistics.mean(r.model_calls for r in rows), 2) if rows else None,
        "mean_tokens": round(statistics.mean(r.input_tokens + r.output_tokens for r in rows)) if rows else None,
        "cost_per_question_usd": round(statistics.mean(r.cost_usd for r in rows), 6) if rows else None,
        "latency_p50_s": round(statistics.median(lat), 3) if lat else None,
        "latency_max_s": round(lat[-1], 3) if lat else None,
        "errors": sum(r.error is not None for r in rows),
    }


def result_document(pattern: str, model: str, rows: list[Row], fake: bool, prices: dict[str, float]) -> dict:
    return {
        "pattern": pattern,
        "model": model,
        "fake": fake,
        "prices_per_million_tokens": prices,
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "summary": summarise(rows),
        "rows": [asdict(r) for r in rows],
    }
