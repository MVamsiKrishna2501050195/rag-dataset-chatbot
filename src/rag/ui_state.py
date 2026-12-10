"""Shared Streamlit helpers: cached model/index loading and sidebar settings."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import streamlit as st

from .config import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    GROQ_MODELS,
    OLLAMA_DEFAULT_MODEL,
)
from .data_loader import DatasetError, load_dataset
from .embeddings import SentenceTransformerEmbedder
from .llm import LLMClient, LLMError, make_client
from .pipeline import RAGPipeline


@dataclass(frozen=True)
class Settings:
    provider: str
    model: str
    top_k: int
    min_score: float
    show_sources: bool


@st.cache_resource(show_spinner="Loading embedding model…")
def get_embedder() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder()


@st.cache_resource(show_spinner="Embedding dataset and building FAISS index…")
def _pipeline_for(file_bytes: bytes, file_name: str, _digest: str) -> RAGPipeline:
    import io

    df, report = load_dataset(io.BytesIO(file_bytes), file_name)
    return RAGPipeline.from_dataframe(df, report, get_embedder())


def get_pipeline() -> RAGPipeline:
    """Pipeline for the uploaded dataset, or the bundled college FAQ."""
    uploaded = st.session_state.get("uploaded_dataset")
    if uploaded is not None:
        data, name = uploaded
    else:
        data, name = DEFAULT_DATASET_PATH.read_bytes(), DEFAULT_DATASET_PATH.name
    return _pipeline_for(data, name, hashlib.sha256(data).hexdigest())


def dataset_label() -> str:
    uploaded = st.session_state.get("uploaded_dataset")
    return uploaded[1] if uploaded else f"{DEFAULT_DATASET_PATH.name} (bundled)"


def sidebar_settings() -> Settings:
    with st.sidebar:
        st.header("⚙️ Settings")
        provider = st.radio("LLM provider", ["Groq", "Ollama"], horizontal=True)
        if provider == "Groq":
            model = st.selectbox("Model", GROQ_MODELS)
        else:
            model = st.text_input("Ollama model", OLLAMA_DEFAULT_MODEL)
        top_k = st.slider("Top-k records to retrieve", 1, 10, DEFAULT_TOP_K)
        min_score = st.slider(
            "Minimum similarity", 0.0, 1.0, DEFAULT_MIN_SCORE, 0.05,
            help="Records below this cosine similarity are ignored. If none pass, "
            "the bot refuses without calling the LLM.",
        )
        show_sources = st.toggle("Show retrieved sources", value=True)

        st.divider()
        st.subheader("📂 Dataset")
        upload = st.file_uploader("Upload your own CSV or JSON", type=["csv", "json"])
        if upload is not None:
            st.session_state["uploaded_dataset"] = (upload.getvalue(), upload.name)
        elif st.session_state.get("uploaded_dataset") and st.button("Use bundled college FAQ"):
            st.session_state.pop("uploaded_dataset")
            st.rerun()
    return Settings(provider, model, top_k, min_score, show_sources)


def build_llm(settings: Settings) -> LLMClient | None:
    try:
        return make_client(settings.provider, settings.model)
    except LLMError as exc:
        st.sidebar.error(str(exc))
        return None


def load_pipeline_or_stop() -> RAGPipeline:
    try:
        return get_pipeline()
    except (DatasetError, ValueError) as exc:
        st.error(f"Could not load dataset: {exc}")
        st.stop()
