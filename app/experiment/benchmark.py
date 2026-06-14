"""
Benchmark runner — generates questions from indexed documents,
then runs every combination of (model × chunking × embedding).
"""

import logging
import random
from dataclasses import dataclass

from app.experiment.runner import ExperimentConfig, run
from app.experiment.tracker import create_benchmark, finish_benchmark
from app.llm.registry import ALL_MODELS
from app.chunking.registry import ALL_CHUNKING_STRATEGIES

logger = logging.getLogger(__name__)

DEFAULT_STRATEGIES  = ["fixed", "overlap", "recursive", "semantic", "sliding_window", "section_aware"]
DEFAULT_EMBEDDERS   = ["minilm"]   # add "bge-large", "e5-large" when benchmarking embedders
DEFAULT_MODELS      = ALL_MODELS


def generate_questions(index, n: int, groq_api_key: str) -> list[tuple[str, str]]:
    """
    Sample text chunks and prompt Llama to generate one question per chunk.
    Returns list of (question, ground_truth_text).
    """
    from groq import Groq
    client = Groq(api_key=groq_api_key)

    text_chunks = [c for c in index.chunk_store
                   if c.text and len(c.text) > 120]
    if not text_chunks:
        return []

    sampled = random.sample(text_chunks, min(n * 3, len(text_chunks)))
    questions = []

    for chunk in sampled:
        if len(questions) >= n:
            break
        try:
            resp = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{
                    "role": "user",
                    "content": (
                        "Read this passage and write ONE specific factual question "
                        "whose answer is clearly in the text.\n"
                        "Output ONLY the question, nothing else.\n\n"
                        f"PASSAGE:\n{chunk.text[:600]}\n\nQUESTION:"
                    ),
                }],
                max_tokens=80, temperature=0.3,
            )
            q = resp.choices[0].message.content.strip().strip('"')
            if q and "?" in q:
                questions.append((q, chunk.text))
        except Exception as e:
            logger.warning("Question gen failed: %s", e)

    return questions


def run_benchmark(
    doc_type: str,
    parsing_mode: str,
    n_questions: int,
    strategies: list[str],
    models: list[str],
    embedding_model: str,
    settings,
    run_hallucination_check: bool = True,
) -> dict:
    """
    Full benchmark: generates questions, runs all configs, returns summary.
    """
    from app.rag.indexer import RAGIndex

    # Load index to sample questions from
    try:
        idx = RAGIndex.load(strategies[0], f"data/indexes/{parsing_mode}")
    except Exception as e:
        return {"error": f"Index not found: {e}"}

    questions = generate_questions(idx, n_questions, settings.groq_api_key)
    if not questions:
        return {"error": "Could not generate questions — no text chunks in index."}

    bid = create_benchmark(doc_type, len(questions))
    results = []
    total = 0

    for question, ground_truth in questions:
        for strategy in strategies:
            for model_key in models:
                cfg = ExperimentConfig(
                    question=question,
                    ground_truth=ground_truth,
                    doc_type=doc_type,
                    parsing_mode=parsing_mode,
                    chunking_strategy=strategy,
                    embedding_model=embedding_model,
                    model_key=model_key,
                    benchmark_id=bid,
                    run_hallucination_check=run_hallucination_check,
                )
                try:
                    r = run(cfg, settings)
                    results.append(r)
                    total += 1
                    logger.info("Experiment %d: q=%s model=%s strategy=%s → F=%.2f",
                                total, question[:40], model_key, strategy,
                                r.get("faithfulness") or 0)
                except Exception as e:
                    logger.error("Experiment failed: %s", e)

    summary = _summarise(results)
    finish_benchmark(bid, total, summary)

    return {
        "benchmark_id":  bid,
        "questions":     [q for q, _ in questions],
        "n_experiments": total,
        "summary":       summary,
    }


def _summarise(results: list[dict]) -> dict:
    """Aggregate scores per model and per chunking strategy."""
    from collections import defaultdict
    import statistics

    model_scores: dict[str, list] = defaultdict(list)
    strategy_scores: dict[str, list] = defaultdict(list)

    for r in results:
        f = r.get("faithfulness") or 0
        ar = r.get("answer_relevancy") or 0
        rc = r.get("context_recall") or 0
        avg = (f + ar + rc) / 3
        model_scores[r.get("model_used", "?")].append(avg)
        strategy_scores[r.get("chunking_strategy", "?")].append(avg)

    def _mean(lst): return round(statistics.mean(lst), 3) if lst else 0.0

    return {
        "by_model":    {k: _mean(v) for k, v in model_scores.items()},
        "by_strategy": {k: _mean(v) for k, v in strategy_scores.items()},
    }
