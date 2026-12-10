"""Step 4 - store embeddings in a FAISS index for semantic similarity search."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import faiss
import numpy as np

from .documents import Document


@dataclass(frozen=True)
class SearchResult:
    document: Document
    score: float  # cosine similarity in [-1, 1]; higher is more similar


class FaissVectorStore:
    """Exact inner-product index. With normalised vectors this is cosine search,
    which is plenty fast for datasets of a few thousand records."""

    def __init__(self, embeddings: np.ndarray, documents: Sequence[Document]) -> None:
        if embeddings.ndim != 2 or len(embeddings) != len(documents):
            raise ValueError("need one embedding row per document")
        if len(documents) == 0:
            raise ValueError("cannot build an index with no documents")
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)
        self._documents = tuple(documents)

    @property
    def size(self) -> int:
        return self._index.ntotal

    def search(self, query_vector: np.ndarray, top_k: int) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query = np.ascontiguousarray(query_vector, dtype=np.float32).reshape(1, -1)
        k = min(top_k, self.size)
        scores, indices = self._index.search(query, k)
        return [
            SearchResult(document=self._documents[i], score=float(s))
            for s, i in zip(scores[0], indices[0])
            if i != -1
        ]
