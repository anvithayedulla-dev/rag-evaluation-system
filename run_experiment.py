"""
CLI to run the full 50-question experiment.

Usage:
    python run_experiment.py \
        --doc-dir data \
        --questions data/test_questions.json \
        --models llama3 mixtral gemini-flash \
        --parsing-modes multimodal basic
"""

import argparse
import logging
import os
import sys

from dotenv import load_dotenv
load_dotenv()

import app.preload  # noqa: F401 — fixes torch/faiss load order on Apple Silicon

from app.db.session import init_db
from app.core.experiment import ExperimentConfig, run_experiment

logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s — %(message)s")

def main():
    parser = argparse.ArgumentParser(description="Run RAG evaluation experiment")
    parser.add_argument("--doc-dir", default="data")
    parser.add_argument("--questions", default="data/test_questions.json")
    parser.add_argument("--index-dir", default="data/indexes")
    parser.add_argument("--models", nargs="+", default=["llama3", "mixtral", "gemini-flash"])
    parser.add_argument("--parsing-modes", nargs="+", default=["multimodal", "basic"])
    args = parser.parse_args()

    groq_key = os.getenv("GROQ_API_KEY", "")
    google_key = os.getenv("GOOGLE_API_KEY", "")
    cohere_key = os.getenv("COHERE_API_KEY", "")

    if not groq_key:
        print("ERROR: GROQ_API_KEY not set in .env")
        sys.exit(1)
    if not google_key:
        print("ERROR: GOOGLE_API_KEY not set in .env")
        sys.exit(1)

    init_db()

    config = ExperimentConfig(
        questions_path=args.questions,
        doc_dir=args.doc_dir,
        index_dir=args.index_dir,
        models=args.models,
        parsing_modes=args.parsing_modes,
        groq_api_key=groq_key,
        google_api_key=google_key,
        cohere_api_key=cohere_key,
    )

    results = run_experiment(config)
    print(f"\n✅ Experiment complete. {len(results)} rows logged to SQLite.")


if __name__ == "__main__":
    main()
