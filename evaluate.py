"""Command-line evaluation: writes docs/test_report.md (and a JSON copy).

Examples:
  python evaluate.py --provider groq
  python evaluate.py --provider ollama --model llama3.2:3b
  python evaluate.py --retrieval-only
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

from rag.config import DEFAULT_DATASET_PATH, DEFAULT_MIN_SCORE, DEFAULT_TEST_CASES_PATH, DEFAULT_TOP_K  # noqa: E402
from rag.data_loader import load_dataset  # noqa: E402
from rag.embeddings import SentenceTransformerEmbedder  # noqa: E402
from rag.evaluation import load_test_cases, run_evaluation, summarise, to_markdown  # noqa: E402
from rag.llm import make_client  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=["groq", "ollama"], default="groq")
    parser.add_argument("--model", default=None)
    parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM; test retrieval only")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "test_report.md")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    df, report = load_dataset(DEFAULT_DATASET_PATH)
    print(f"Dataset: {report}")
    pipeline = RAGPipeline.from_dataframe(df, report, SentenceTransformerEmbedder())
    llm = None if args.retrieval_only else make_client(args.provider, args.model)
    model_name = "none (retrieval only)" if llm is None else llm.name

    results = run_evaluation(pipeline, load_test_cases(DEFAULT_TEST_CASES_PATH), llm, args.top_k, args.min_score)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(to_markdown(results, model_name, args.top_k, args.min_score), encoding="utf-8")
    args.out.with_suffix(".json").write_text(
        json.dumps([asdict(r) for r in results], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summarise(results), indent=2))
    print(f"Report written to {args.out}")


if __name__ == "__main__":
    main()
