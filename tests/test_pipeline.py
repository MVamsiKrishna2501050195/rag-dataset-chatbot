import numpy as np
import pytest

from rag.config import NOT_FOUND_MESSAGE
from rag.data_loader import clean_dataset
from rag.documents import build_documents, chunk_words, row_to_text
from rag.pipeline import RAGPipeline, is_refusal
from rag.prompts import SYSTEM_PROMPT, build_user_prompt
from rag.vector_store import FaissVectorStore

from conftest import FakeLLM


@pytest.fixture
def pipeline(faq_df, embedder):
    df, report = clean_dataset(faq_df)
    return RAGPipeline.from_dataframe(df, report, embedder)


def test_row_to_text_labels_fields_and_skips_missing():
    text = row_to_text({"question": "Q?", "answer": None, "category": "Fees"}, ["category", "question", "answer"])
    assert text == "Category: Fees\nQuestion: Q?"


def test_chunk_words_splits_long_text_with_overlap():
    words = " ".join(f"w{i}" for i in range(25))
    chunks = chunk_words(words, size=10, overlap=2)
    assert chunks[0].split()[-2:] == chunks[1].split()[:2]
    assert chunks[-1].endswith("w24")
    assert chunk_words("short text", size=10, overlap=2) == ["short text"]


def test_build_documents_keeps_ids_and_metadata(faq_df):
    df, report = clean_dataset(faq_df)
    docs = build_documents(df, report.text_columns)
    assert [d.doc_id for d in docs] == ["1", "2"]
    assert docs[0].metadata["category"] == "Tuition"


def test_vector_store_returns_best_match_first(embedder):
    from rag.documents import Document

    docs = [Document("a", "cats and dogs", 0), Document("b", "tuition fees cost", 1)]
    store = FaissVectorStore(embedder.encode([d.text for d in docs]), docs)
    results = store.search(embedder.encode(["what do tuition fees cost"])[0], top_k=5)
    assert [r.document.doc_id for r in results] == ["b", "a"]
    assert results[0].score > results[1].score


def test_vector_store_rejects_mismatched_input(embedder):
    from rag.documents import Document

    with pytest.raises(ValueError):
        FaissVectorStore(np.zeros((2, 4), dtype=np.float32), [Document("a", "x", 0)])


def test_numeric_columns_are_searchable_but_ids_are_not(embedder):
    import pandas as pd

    df = pd.DataFrame({"id": [7], "title": ["Dune"], "year": [1965]})
    cleaned, report = clean_dataset(df)
    pipe = RAGPipeline.from_dataframe(cleaned, report, embedder)
    assert pipe.documents[0].text == "Title: Dune\nYear: 1965"
    assert pipe.documents[0].doc_id == "7"


def test_retrieve_finds_relevant_record(pipeline):
    results = pipeline.retrieve("how much is tuition", top_k=1)
    assert results[0].document.doc_id == "1"


def test_answer_sends_only_retrieved_context_to_llm(pipeline):
    llm = FakeLLM()
    result = pipeline.answer("How much is tuition?", llm, top_k=1, min_score=0.1)

    assert result.llm_called and not result.refused
    system_prompt, user_prompt = llm.calls[0]
    assert "Answer using only the retrieved context" in system_prompt
    assert "$38,400" in user_prompt and "Housing" not in user_prompt


def test_irrelevant_question_is_refused_without_calling_llm(pipeline):
    llm = FakeLLM()
    result = pipeline.answer("capital of france", llm, top_k=2, min_score=0.3)

    assert result.answer == NOT_FOUND_MESSAGE
    assert result.refused and not result.llm_called
    assert llm.calls == []


def test_llm_refusal_is_detected(pipeline):
    result = pipeline.answer("How much is tuition?", FakeLLM(NOT_FOUND_MESSAGE), min_score=0.1)
    assert result.refused and result.llm_called


def test_empty_question_raises(pipeline):
    with pytest.raises(ValueError):
        pipeline.retrieve("   ")


def test_prompt_contains_required_grounding_rule_and_ids(pipeline):
    assert f'say: "{NOT_FOUND_MESSAGE}" Do not invent facts.' in SYSTEM_PROMPT
    prompt = build_user_prompt("Q?", pipeline.retrieve("tuition", top_k=1))
    assert prompt.startswith("CONTEXT:\n[1]")


def test_strip_reasoning_removes_think_blocks_and_fixes_citations():
    from rag.llm import strip_reasoning

    assert strip_reasoning("<think>hmm\nlet me see</think>\nTuition is $38,400 【9】.") == "Tuition is $38,400 [9]."


def test_is_refusal_ignores_case_and_spacing():
    assert is_refusal("i could NOT find this information in the   provided dataset.")
    assert not is_refusal("Tuition is $38,400.")
