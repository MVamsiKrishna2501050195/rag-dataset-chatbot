"""Central configuration constants for the RAG chatbot."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "cukurova_ceng_faq.csv"
DEFAULT_TEST_CASES_PATH = PROJECT_ROOT / "data" / "test_questions.json"

# Exact refusal sentence required by the assignment brief.
NOT_FOUND_MESSAGE = "I could not find this information in the provided dataset."

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_TOP_K = 3
# Cosine similarity below this means "nothing relevant was retrieved"; the
# pipeline then refuses without calling the LLM at all.
DEFAULT_MIN_SCORE = 0.40

# Long text fields are split into overlapping word windows.
CHUNK_SIZE_WORDS = 180
CHUNK_OVERLAP_WORDS = 30

LLM_TEMPERATURE = 0.0
# Reasoning models (GPT-OSS, Qwen3) spend tokens thinking before answering,
# so leave room for that on top of the short final answer.
LLM_MAX_TOKENS = 2048
LLM_TIMEOUT_SECONDS = 60

# Open-weight chat models available on Groq (checked December 2026).
GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"
GROQ_MODELS = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
)
OLLAMA_DEFAULT_MODEL = "llama3.2:3b"
OLLAMA_BASE_URL = "http://localhost:11434"
