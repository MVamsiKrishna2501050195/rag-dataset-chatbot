import io
import json

import pandas as pd
import pytest

from rag.config import DEFAULT_DATASET_PATH
from rag.data_loader import DatasetError, clean_dataset, load_dataset, read_dataset


def test_clean_removes_incomplete_and_duplicate_rows(faq_df):
    cleaned, report = clean_dataset(faq_df)

    assert report.original_rows == 5
    assert report.empty_rows_removed == 2
    assert report.duplicate_rows_removed == 1
    assert report.final_rows == 2
    assert list(cleaned["id"]) == [1, 2]


def test_clean_does_not_mutate_input(faq_df):
    before = faq_df.copy()
    clean_dataset(faq_df)
    pd.testing.assert_frame_equal(faq_df, before)


def test_clean_collapses_whitespace_and_treats_blank_as_missing():
    df = pd.DataFrame({"question": ["  What   is this?  ", "   "], "answer": ["An answer.", "x"]})
    cleaned, report = clean_dataset(df)
    assert cleaned.loc[0, "question"] == "What is this?"
    assert report.empty_rows_removed == 1


def test_generic_dataset_keeps_rows_with_any_text():
    df = pd.DataFrame({"title": ["Dune", None], "plot": [None, "A plot"], "year": [1965, 1999]})
    cleaned, report = clean_dataset(df)
    assert report.final_rows == 2
    assert report.text_columns == ("title", "plot")


def test_empty_or_textless_dataset_raises():
    with pytest.raises(DatasetError):
        clean_dataset(pd.DataFrame())
    with pytest.raises(DatasetError):
        clean_dataset(pd.DataFrame({"id": [1], "score": [2.5]}))


def test_read_json_list_and_wrapped_object():
    records = [{"question": "Q?", "answer": "A."}]
    assert len(read_dataset(io.BytesIO(json.dumps(records).encode()), "x.json")) == 1
    wrapped = {"faqs": records}
    assert len(read_dataset(io.BytesIO(json.dumps(wrapped).encode()), "x.json")) == 1


def test_unsupported_extension_raises():
    with pytest.raises(DatasetError):
        read_dataset(io.BytesIO(b"x"), "data.xlsx")


def test_bundled_dataset_loads_cleanly():
    cleaned, report = load_dataset(DEFAULT_DATASET_PATH)
    assert report.original_rows == 54
    assert report.duplicate_rows_removed == 2
    assert report.empty_rows_removed == 2
    assert report.final_rows == 50
    assert cleaned["id"].is_unique
