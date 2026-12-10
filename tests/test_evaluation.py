from rag.config import DEFAULT_TEST_CASES_PATH, NOT_FOUND_MESSAGE
from rag.data_loader import clean_dataset
from rag.evaluation import EvalCase, load_test_cases, run_evaluation, summarise, to_markdown
from rag.pipeline import RAGPipeline

from conftest import FakeLLM

ANSWERABLE = EvalCase("How much is tuition?", "factual", "$38,400", ("1",), ("38,400",), False)
UNANSWERABLE = EvalCase("capital of france", "out-of-dataset", "refuse", (), (), True)


def _pipeline(faq_df, embedder):
    df, report = clean_dataset(faq_df)
    return RAGPipeline.from_dataframe(df, report, embedder)


def test_grounded_answer_and_correct_refusal_both_pass(faq_df, embedder):
    results = run_evaluation(_pipeline(faq_df, embedder), [ANSWERABLE, UNANSWERABLE], FakeLLM(), 2, 0.3)
    assert [r.grounded for r in results] == [True, True]
    stats = summarise(results)
    assert stats["grounded_rate"] == 1.0 and stats["false_refusal_rate"] == 0.0


def test_wrong_answer_is_not_grounded(faq_df, embedder):
    [result] = run_evaluation(_pipeline(faq_df, embedder), [ANSWERABLE], FakeLLM("It is free."), 2, 0.3)
    assert not result.grounded


def test_refusing_an_answerable_question_is_not_grounded(faq_df, embedder):
    [result] = run_evaluation(_pipeline(faq_df, embedder), [ANSWERABLE], FakeLLM(NOT_FOUND_MESSAGE), 2, 0.3)
    assert result.refused and not result.grounded


def test_unicode_hyphens_and_spaces_still_match_expected_keywords(faq_df, embedder):
    case = EvalCase("How much is tuition?", "factual", "", ("1",), ("test-optional", "38,400 per"), False)
    reply = "Northbridge is test‑optional; tuition is $38,400 per year [1]."
    [result] = run_evaluation(_pipeline(faq_df, embedder), [case], FakeLLM(reply), 2, 0.3)
    assert result.grounded


def test_retrieval_only_mode_needs_no_llm(faq_df, embedder):
    [result] = run_evaluation(_pipeline(faq_df, embedder), [ANSWERABLE], None, 2, 0.3)
    assert result.retrieval_hit and result.grounded


def test_markdown_report_has_one_row_per_question(faq_df, embedder):
    results = run_evaluation(_pipeline(faq_df, embedder), [ANSWERABLE, UNANSWERABLE], FakeLLM(), 2, 0.3)
    report = to_markdown(results, "fake", 2, 0.3)
    assert report.count("\n| 1 |") == 1 and report.count("\n| 2 |") == 1


def test_bundled_test_set_meets_assignment_minimum():
    cases = load_test_cases(DEFAULT_TEST_CASES_PATH)
    assert len(cases) >= 10
    assert {"factual", "paraphrased", "out-of-dataset"} <= {c.type for c in cases}
