"""Streamlit chat UI for the RAG dataset chatbot.

Run with:  streamlit run app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from rag.llm import LLMError  # noqa: E402
from rag.ui_state import build_llm, dataset_label, load_pipeline_or_stop, sidebar_settings  # noqa: E402

load_dotenv()
st.set_page_config(page_title="University FAQ RAG Chatbot", page_icon="🎓", layout="wide")


def render_sources(sources, retrieved) -> None:
    """Show the records the answer was based on, with similarity scores."""
    label = f"📚 Sources ({len(sources)} used, {len(retrieved)} retrieved)"
    with st.expander(label):
        used_ids = {s.document.doc_id for s in sources}
        for hit in retrieved:
            used = hit.document.doc_id in used_ids
            st.markdown(
                f"**Record {hit.document.doc_id}** · similarity `{hit.score:.3f}` · "
                + ("✅ sent to LLM" if used else "⛔ below threshold")
            )
            st.caption(hit.document.text.replace("\n", "  \n"))


def main() -> None:
    settings = sidebar_settings()
    pipeline = load_pipeline_or_stop()
    llm = build_llm(settings)

    st.title("🎓 Çukurova CENG FAQ Chatbot")
    report = pipeline.report
    st.caption(
        f"Answers come **only** from `{dataset_label()}` "
        f"({report.final_rows} records after removing {report.empty_rows_removed} incomplete "
        f"and {report.duplicate_rows_removed} duplicate rows). Questions outside it are refused."
    )

    history = st.session_state.setdefault("history", [])
    if st.sidebar.button("🗑️ Clear conversation"):
        history.clear()

    for turn in history:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            st.markdown(turn["answer"])
            if settings.show_sources and turn["retrieved"]:
                render_sources(turn["sources"], turn["retrieved"])

    question = st.chat_input("Ask a question about the dataset…")
    if not question:
        return
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        if llm is None:
            st.error("No LLM available - fix the provider settings in the sidebar.")
            return
        try:
            with st.spinner("Searching the dataset…"):
                result = pipeline.answer(question, llm, settings.top_k, settings.min_score)
        except LLMError as exc:
            st.error(str(exc))
            return
        st.markdown(result.answer)
        if settings.show_sources and result.retrieved:
            render_sources(result.sources, result.retrieved)
    history.append(
        {"question": question, "answer": result.answer, "sources": result.sources, "retrieved": result.retrieved}
    )


main()
