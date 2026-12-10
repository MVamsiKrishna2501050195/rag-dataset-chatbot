"""Step 1 - load a CSV/JSON dataset and clean missing or duplicate records."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Union

import pandas as pd

DataSource = Union[str, Path, BinaryIO]

# Columns that identify a row rather than describe it; ignored for duplicates.
ID_COLUMN_NAMES = frozenset({"id", "_id", "index", "row_id", "record_id"})


class DatasetError(ValueError):
    """Raised when a dataset cannot be loaded or has no usable text."""


@dataclass(frozen=True)
class CleaningReport:
    original_rows: int
    empty_rows_removed: int
    duplicate_rows_removed: int
    final_rows: int
    text_columns: tuple[str, ...]


def read_dataset(source: DataSource, file_name: str | None = None) -> pd.DataFrame:
    """Read a CSV or JSON file (path or uploaded file object) into a DataFrame."""
    name = file_name or (str(source) if isinstance(source, (str, Path)) else "")
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(source)
    if suffix == ".json":
        return _read_json(source)
    raise DatasetError(f"Unsupported file type '{suffix or name}'. Use .csv or .json.")


def _read_json(source: DataSource) -> pd.DataFrame:
    if isinstance(source, (str, Path)):
        raw = Path(source).read_text(encoding="utf-8")
    else:
        raw = source.read()
        raw = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # JSON Lines: one object per line.
        return pd.read_json(io.StringIO(raw), lines=True)
    if isinstance(data, dict):
        # Accept {"records": [...]} style wrappers.
        lists = [value for value in data.values() if isinstance(value, list)]
        if not lists:
            raise DatasetError("JSON object does not contain a list of records.")
        data = lists[0]
    return pd.json_normalize(data)


def detect_text_columns(df: pd.DataFrame) -> tuple[str, ...]:
    """Return the non-ID columns that hold text (object/string dtype)."""
    columns = tuple(
        column
        for column in df.columns
        if str(column).lower() not in ID_COLUMN_NAMES
        and (pd.api.types.is_object_dtype(df[column]) or pd.api.types.is_string_dtype(df[column]))
    )
    if not columns:
        raise DatasetError("Dataset has no text columns to search.")
    return columns


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Trim text, drop rows missing required text, and drop duplicate records.

    For question/answer datasets both fields are required, because a question
    without an answer (or the reverse) cannot ground a response. For other
    datasets a row is kept when at least one text column has content.
    Returns a new DataFrame; the input is not modified.
    """
    if df.empty:
        raise DatasetError("Dataset is empty.")
    text_columns = detect_text_columns(df)
    trimmed = df.assign(
        **{column: df[column].map(_normalise_cell) for column in text_columns}
    )

    required = _required_columns(trimmed, text_columns)
    if required:
        has_text = trimmed[list(required)].notna().all(axis=1)
    else:
        has_text = trimmed[list(text_columns)].notna().any(axis=1)
    non_empty = trimmed[has_text]

    content_columns = [c for c in non_empty.columns if str(c).lower() not in ID_COLUMN_NAMES]
    deduplicated = non_empty.drop_duplicates(subset=content_columns, keep="first")

    cleaned = deduplicated.reset_index(drop=True)
    if cleaned.empty:
        raise DatasetError("No usable rows remain after cleaning.")
    report = CleaningReport(
        original_rows=len(df),
        empty_rows_removed=len(df) - len(non_empty),
        duplicate_rows_removed=len(non_empty) - len(deduplicated),
        final_rows=len(cleaned),
        text_columns=text_columns,
    )
    return cleaned, report


def _required_columns(df: pd.DataFrame, text_columns: tuple[str, ...]) -> tuple[str, ...]:
    lowered = {str(column).lower(): column for column in text_columns}
    if "question" in lowered and "answer" in lowered:
        return (lowered["question"], lowered["answer"])
    return ()


def _normalise_cell(value: object) -> object:
    """Strip whitespace; turn empty strings into missing values."""
    if isinstance(value, str):
        stripped = " ".join(value.split())
        return stripped or None
    return value


def load_dataset(
    source: DataSource, file_name: str | None = None
) -> tuple[pd.DataFrame, CleaningReport]:
    """Read and clean a dataset in one call."""
    return clean_dataset(read_dataset(source, file_name))
