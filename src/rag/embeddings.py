"""Step 3 - generate sentence embeddings with Sentence Transformers."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from .config import EMBEDDING_MODEL_NAME


class Embedder(Protocol):
    """Anything that maps texts to an (n, dim) float32 matrix of unit vectors."""

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Wraps a Sentence Transformers model; vectors are L2-normalised so the
    inner product used by the index equals cosine similarity."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import

        self.model_name = model_name
        try:
            # Use the cached copy without contacting the Hugging Face Hub
            # (online checks add ~40 s per start); download only on first run.
            self._model = SentenceTransformer(model_name, local_files_only=True)
        except (OSError, ValueError):  # not cached yet
            self._model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            raise ValueError("encode() needs at least one text")
        vectors = self._model.encode(
            list(texts),
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)
