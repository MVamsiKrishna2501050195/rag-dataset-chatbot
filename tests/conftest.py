"""Test doubles: a deterministic bag-of-words embedder and a scripted LLM."""

import re
import zlib

import numpy as np
import pandas as pd
import pytest

DIM = 256


class FakeEmbedder:
    """Hashes words into a normalised count vector, so texts sharing words are similar."""

    def encode(self, texts):
        vectors = np.zeros((len(texts), DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % DIM] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)


class FakeLLM:
    name = "fake"

    def __init__(self, reply="Tuition is $38,400 per year [9]."):
        self.reply = reply
        self.calls = []

    def generate(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        return self.reply


@pytest.fixture
def faq_df():
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "category": ["Tuition", "Housing", "Tuition", "Misc", "Misc"],
            "question": ["How much is tuition?", "Is housing guaranteed?", "How much is tuition?", "Shuttle?", None],
            "answer": ["Tuition is $38,400 per year.", "Housing is guaranteed for first-years.",
                       "Tuition is $38,400 per year.", None, "Orphan answer."],
        }
    )


@pytest.fixture
def embedder():
    return FakeEmbedder()
