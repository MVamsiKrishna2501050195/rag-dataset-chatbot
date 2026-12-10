"""Evaluation page: run the test questions and compare retrieval and answer quality."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from rag.config import DEFAULT_TEST_CASES_PATH  # noqa: E402
from rag.evaluation import load_test_cases, run_evaluation, summarise  # noqa: E402
from rag.llm import LLMError  # noqa: E402
from rag.ui_state import build_llm, load_pipeline_or_stop, sidebar_settings  # noqa: E402

load_dotenv()
st.set_page_config(page_title="Evaluation", page_icon="📊", layout="wide")
st.title("📊 Retrieval & Answer Evaluation")
st.caption(f"Test set: `{DEFAULT_TEST_CASES_PATH.name}` - factual, paraphrased and out-of-dataset questions.")

settings = sidebar_settings()
pipeline = load_pipeline_or_stop()
cases = load_test_cases(DEFAULT_TEST_CASES_PATH)
use_llm = st.checkbox("Generate answers with the LLM (otherwise retrieval only)", value=True)

if st.button("▶ Run evaluation", type="primary"):
    llm = build_llm(settings) if use_llm else None
    if use_llm and llm is None:
        st.stop()
    try:
        with st.spinner(f"Running {len(cases)} questions…"):
            results = run_evaluation(pipeline, cases, llm, settings.top_k, settings.min_score)
    except LLMError as exc:
        st.error(str(exc))
        st.stop()

    stats = summarise(results)
    cols = st.columns(4)
    cols[0].metric("Correctly grounded", f"{stats['grounded_rate']:.0%}")
    cols[1].metric("Retrieval hit rate", f"{stats['retrieval_hit_rate']:.0%}")
    cols[2].metric("Correct refusals", f"{stats['correct_refusal_rate']:.0%}")
    cols[3].metric("False refusals", f"{stats['false_refusal_rate']:.0%}")

    table = pd.DataFrame(
        {
            "Type": r.case.type,
            "Question": r.case.question,
            "Expected": r.case.expected_answer,
            "Actual": r.actual_answer,
            "Top records": ", ".join(r.retrieved_ids),
            "Top score": round(r.top_score, 3),
            "Grounded": "✅" if r.grounded else "❌",
        }
        for r in results
    )
    st.dataframe(table, use_container_width=True, hide_index=True)
