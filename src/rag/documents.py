"""Step 2 - turn dataset rows into searchable text documents (chunks)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import pandas as pd

from .config import CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    source_row: int
    metadata: Mapping[str, str] = field(default_factory=dict)


def row_to_text(row: Mapping[str, object], columns: Sequence[str]) -> str:
    """Render one record as 'Column: value' lines, skipping empty fields."""
    lines = []
    for column in columns:
        value = row.get(column)
        if value is None or (isinstance(value, float) and pd.isna(value)):
            continue
        text = str(value).strip()
        if text:
            lines.append(f"{str(column).replace('_', ' ').title()}: {text}")
    return "\n".join(lines)


def chunk_words(text: str, size: int = CHUNK_SIZE_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> list[str]:
    """Split text into overlapping word windows; short text stays one chunk."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("chunk size must be positive and larger than overlap")
    words = text.split()
    if len(words) <= size:
        return [text] if text.strip() else []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def build_documents(df: pd.DataFrame, text_columns: Sequence[str]) -> list[Document]:
    """Create one Document per row (more if a row is long enough to chunk).

    Every column is kept as metadata so the UI can show the full source row,
    while only the text columns are embedded.
    """
    documents: list[Document] = []
    for position, row in enumerate(df.to_dict(orient="records")):
        row_id = str(row.get("id", position + 1))
        metadata = {str(k): "" if _is_missing(v) else str(v) for k, v in row.items()}
        for chunk_index, chunk in enumerate(chunk_words(row_to_text(row, text_columns))):
            documents.append(
                Document(
                    doc_id=f"{row_id}" if chunk_index == 0 else f"{row_id}#{chunk_index}",
                    text=chunk,
                    source_row=position,
                    metadata=metadata,
                )
            )
    return documents


def _is_missing(value: object) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value))
