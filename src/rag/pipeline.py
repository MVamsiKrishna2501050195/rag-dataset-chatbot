"""Steps 5-7 wired together: retrieve top-k records, then generate a grounded answer.

User question -> embedding -> FAISS -> top-k records -> grounded prompt -> LLM
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import pandas as pd

from .config import DEFAULT_MIN_SCORE, DEFAULT_TOP_K, NOT_FOUND_MESSAGE
from .data_loader import ID_COLUMN_NAMES, CleaningReport
from .documents import Document, build_documents
from .embeddings import Embedder
from .llm import LLMClient
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .vector_store import FaissVectorStore, SearchResult


@dataclass(frozen=True)
class RAGAnswer:
    question: str
    answer: str
    sources: tuple[SearchResult, ...]  # records sent to the LLM as context
    retrieved: tuple[SearchResult, ...]  # all top-k hits, including low scores
    refused: bool  # True when the answer is the not-found message
    llm_called: bool


class RAGPipeline:
    def __init__(self, embedder: Embedder, documents: Sequence[Document], report: CleaningReport | None = None):
        if not documents:
            raise ValueError("pipeline needs at least one document")
        self.embedder = embedder
        self.documents = tuple(documents)
        self.report = report
        self.store = FaissVectorStore(embedder.encode([d.text for d in self.documents]), self.documents)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, report: CleaningReport, embedder: Embedder) -> "RAGPipeline":
        # Embed every descriptive column (text and numbers such as a year or price),
        # skipping only identifier columns.
        columns = [c for c in df.columns if str(c).lower() not in ID_COLUMN_NAMES]
        return cls(embedder, build_documents(df, columns), report)

    def retrieve(self, question: str, top_k: int = DEFAULT_TOP_K) -> list[SearchResult]:
        """Step 5 - the top-k most similar records, best first."""
        if not question.strip():
            raise ValueError("question is empty")
        query_vector = self.embedder.encode([question.strip()])[0]
        return self.store.search(query_vector, top_k)

    def answer(
        self,
        question: str,
        llm: LLMClient,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> RAGAnswer:
        """Retrieve, filter by similarity, and ask the LLM to answer from context only.

        Two guards against hallucination:
        1. Retrieval gate - if no record reaches ``min_score`` the question is
           refused immediately and the LLM is never called.
        2. Prompt grounding - the LLM only sees the retrieved records and is
           told to reply with the not-found message when they don't answer it.
        """
        retrieved = tuple(self.retrieve(question, top_k))
        relevant = tuple(r for r in retrieved if r.score >= min_score)
        if not relevant:
            return RAGAnswer(question, NOT_FOUND_MESSAGE, (), retrieved, refused=True, llm_called=False)

        text = llm.generate(SYSTEM_PROMPT, build_user_prompt(question, relevant))
        text = text or NOT_FOUND_MESSAGE
        return RAGAnswer(question, text, relevant, retrieved, refused=is_refusal(text), llm_called=True)


def is_refusal(answer: str) -> bool:
    """True when the model answered with the required not-found sentence."""
    normalised = " ".join(answer.lower().split())
    return "could not find this information in the provided dataset" in normalised
