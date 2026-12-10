"""Step 9 - run the test questions and judge retrieval and grounding."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .config import DEFAULT_MIN_SCORE, DEFAULT_TOP_K
from .llm import LLMClient
from .pipeline import RAGPipeline


@dataclass(frozen=True)
class EvalCase:
    question: str
    type: str
    expected_answer: str
    expected_ids: tuple[str, ...]
    expected_keywords: tuple[str, ...]
    should_refuse: bool


@dataclass(frozen=True)
class CaseResult:
    case: EvalCase
    actual_answer: str
    retrieved_ids: tuple[str, ...]
    top_score: float
    retrieval_hit: bool  # an expected record was in the top-k (n/a for refusals)
    refused: bool
    grounded: bool  # correct answer from the right record, or correct refusal


def load_test_cases(path: str | Path) -> list[EvalCase]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        EvalCase(
            question=item["question"],
            type=item.get("type", "factual"),
            expected_answer=item.get("expected_answer", ""),
            expected_ids=tuple(str(i) for i in item.get("expected_ids", [])),
            expected_keywords=tuple(item.get("expected_keywords", [])),
            should_refuse=bool(item.get("should_refuse", False)),
        )
        for item in raw
    ]


def _base_id(doc_id: str) -> str:
    return doc_id.split("#", 1)[0]


_DASHES = re.compile(r"[‐-―−]")


def normalise_text(text: str) -> str:
    """Fold Unicode look-alikes (non-breaking spaces and hyphens) to plain ASCII forms."""
    folded = unicodedata.normalize("NFKC", text)
    return " ".join(_DASHES.sub("-", folded).lower().split())


def _contains_keywords(answer: str, keywords: Sequence[str]) -> bool:
    normalised = normalise_text(answer)
    return all(normalise_text(keyword) in normalised for keyword in keywords)


def evaluate_case(
    pipeline: RAGPipeline, case: EvalCase, llm: LLMClient | None, top_k: int, min_score: float
) -> CaseResult:
    """With ``llm=None`` only retrieval is evaluated (no answer generated)."""
    if llm is None:
        retrieved = tuple(pipeline.retrieve(case.question, top_k))
        relevant = [r for r in retrieved if r.score >= min_score]
        refused = not relevant
        actual = "(retrieval only - no LLM)" if relevant else "[refused by retrieval gate]"
        answer_ok = True
    else:
        result = pipeline.answer(case.question, llm, top_k=top_k, min_score=min_score)
        retrieved, refused, actual = result.retrieved, result.refused, result.answer
        answer_ok = _contains_keywords(actual, case.expected_keywords)

    retrieved_ids = tuple(_base_id(r.document.doc_id) for r in retrieved)
    sent_ids = {_base_id(r.document.doc_id) for r in retrieved if r.score >= min_score}
    hit = bool(set(case.expected_ids) & sent_ids) if case.expected_ids else True

    if case.should_refuse:
        grounded = refused
    else:
        grounded = (not refused) and hit and answer_ok

    return CaseResult(
        case=case,
        actual_answer=actual,
        retrieved_ids=retrieved_ids,
        top_score=retrieved[0].score if retrieved else 0.0,
        retrieval_hit=hit,
        refused=refused,
        grounded=grounded,
    )


def run_evaluation(
    pipeline: RAGPipeline,
    cases: Sequence[EvalCase],
    llm: LLMClient | None = None,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
) -> list[CaseResult]:
    return [evaluate_case(pipeline, case, llm, top_k, min_score) for case in cases]


def summarise(results: Sequence[CaseResult]) -> dict[str, float]:
    answerable = [r for r in results if not r.case.should_refuse]
    unanswerable = [r for r in results if r.case.should_refuse]
    return {
        "questions": len(results),
        "grounded_rate": _rate(r.grounded for r in results),
        "retrieval_hit_rate": _rate(r.retrieval_hit for r in answerable),
        "correct_refusal_rate": _rate(r.refused for r in unanswerable),
        "false_refusal_rate": _rate(r.refused for r in answerable),
    }


def _rate(flags) -> float:
    values = list(flags)
    return round(sum(values) / len(values), 3) if values else 0.0


def to_markdown(results: Sequence[CaseResult], model_name: str, top_k: int, min_score: float) -> str:
    stats = summarise(results)
    lines = [
        "# Test Report - RAG Dataset Chatbot",
        "",
        f"- **LLM:** {model_name}",
        f"- **Retrieval:** top-k = {top_k}, minimum cosine similarity = {min_score}",
        f"- **Questions:** {stats['questions']}",
        f"- **Correctly grounded:** {stats['grounded_rate']:.0%}",
        f"- **Retrieval hit rate (answerable questions):** {stats['retrieval_hit_rate']:.0%}",
        f"- **Correct refusals (out-of-dataset questions):** {stats['correct_refusal_rate']:.0%}",
        f"- **False refusals (answerable questions refused):** {stats['false_refusal_rate']:.0%}",
        "",
        "| # | Type | Question | Expected answer | Actual answer | Top records (score) | Grounded? |",
        "|---|------|----------|-----------------|---------------|---------------------|-----------|",
    ]
    for number, r in enumerate(results, start=1):
        cells = [
            str(number),
            r.case.type,
            r.case.question,
            r.case.expected_answer,
            r.actual_answer,
            f"{', '.join(r.retrieved_ids)} ({r.top_score:.2f})",
            "✅ Yes" if r.grounded else "❌ No",
        ]
        lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    return "\n".join(lines) + "\n"


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")
