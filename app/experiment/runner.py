"""
Runs one fully-instrumented experiment.
Measures latency at each stage, runs hallucination detection,
failure classification, and logs everything to the DB.
"""

import json
import time
import uuid
import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    question: str
    ground_truth: str
    doc_type: str
    parsing_mode: str
    chunking_strategy: str
    embedding_model: str
    model_key: str
    benchmark_id: Optional[str] = None
    run_hallucination_check: bool = True


def run(cfg: ExperimentConfig, settings) -> dict:
    """
    Execute one experiment end-to-end and return the full result dict.
    Writes to DB via tracker.log_run().
    """
    import os
    from app.rag.indexer import RAGIndex
    from app.rag.retriever import HybridRetriever
    from app.llm.registry import get_provider
    from app.eval.ragas_eval import evaluate_response
    from app.evaluation.hallucination import detect
    from app.evaluation.failure_classifier import classify
    from app.experiment.tracker import log_run

    result: dict = {
        "run_id":          str(uuid.uuid4()),
        "benchmark_id":    cfg.benchmark_id,
        "doc_type":        cfg.doc_type,
        "parsing_mode":    cfg.parsing_mode,
        "chunking_strategy": cfg.chunking_strategy,
        "embedding_model": cfg.embedding_model,
        "model_used":      cfg.model_key,
        "question":        cfg.question,
        "ground_truth":    cfg.ground_truth,
        "reranker_used":   bool(settings.cohere_api_key),
    }

    # ── Retrieval ─────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        index_dir = f"data/indexes/{cfg.parsing_mode}"
        idx = RAGIndex.load(cfg.chunking_strategy, index_dir)
        retriever = HybridRetriever(idx, cohere_api_key=settings.cohere_api_key)
        retrieved = retriever.retrieve(
            cfg.question,
            top_k_faiss=settings.top_k_faiss,
            top_k_bm25=settings.top_k_bm25,
            top_k_rerank=settings.top_k_rerank,
        )
    except Exception as e:
        logger.error("Retrieval failed: %s", e)
        result["failure_category"] = "retrieval"
        result["failure_explanation"] = str(e)
        log_run(result)
        return result

    result["retrieval_latency_ms"] = int((time.perf_counter() - t0) * 1000)
    result["retrieved_chunk_ids"]   = json.dumps([r.chunk.chunk_id for r in retrieved])
    result["retrieved_chunk_texts"] = json.dumps([r.chunk.text or "" for r in retrieved])

    context_chunks = [r.chunk.text or "" for r in retrieved if r.chunk.text]
    chunk_types    = [r.chunk.content_type for r in retrieved]

    # ── Screenshots for Gemini ────────────────────────────────────────────────
    images_b64 = None
    if cfg.model_key == "gemini-flash":
        images_b64 = _collect_screenshots(idx, retrieved)

    # ── Generation ────────────────────────────────────────────────────────────
    t1 = time.perf_counter()
    try:
        provider = get_provider(cfg.model_key)
        answer = provider.generate(cfg.question, context_chunks, images_b64=images_b64)
    except Exception as e:
        logger.error("Generation failed [%s]: %s", cfg.model_key, e)
        answer = f"ERROR: {e}"

    result["generation_latency_ms"] = int((time.perf_counter() - t1) * 1000)
    result["total_latency_ms"]      = int((time.perf_counter() - t0) * 1000)
    result["answer"] = answer

    # ── RAGAS ─────────────────────────────────────────────────────────────────
    try:
        scores = evaluate_response(
            cfg.question, answer, context_chunks,
            cfg.ground_truth, settings.google_api_key,
        )
        result["faithfulness"]     = scores.faithfulness
        result["answer_relevancy"] = scores.answer_relevancy
        result["context_recall"]   = scores.context_recall
    except Exception as e:
        logger.warning("RAGAS eval failed: %s", e)
        scores = None

    # ── Hallucination detection ────────────────────────────────────────────────
    hall_score = 0.0
    if cfg.run_hallucination_check and context_chunks and "ERROR" not in answer:
        try:
            hall = detect(answer, context_chunks, settings.groq_api_key)
            result["hallucination_score"]    = hall.score
            result["hallucination_verdict"]  = hall.verdict
            result["hallucinated_sentences"] = json.dumps(
                [{"sentence": v.sentence, "supported": v.supported,
                  "explanation": v.explanation} for v in hall.sentences]
            )
            hall_score = hall.score
        except Exception as e:
            logger.warning("Hallucination check failed: %s", e)

    # ── Failure classification ────────────────────────────────────────────────
    f  = result.get("faithfulness")
    ar = result.get("answer_relevancy")
    r  = result.get("context_recall")
    chunk_ids = json.loads(result.get("retrieved_chunk_ids") or "[]")

    failure = classify(f, ar, r, chunk_types, chunk_ids, cfg.model_key, hall_score)
    result["failure_category"]    = failure.category.value
    result["failure_subcategory"] = failure.subcategory
    result["failure_explanation"] = failure.explanation
    result["failure_confidence"]  = failure.confidence

    log_run(result)
    return result


def _collect_screenshots(idx, retrieved) -> list[str] | None:
    seen: set = set()
    top_keys = []
    for r in retrieved[:3]:
        k = (r.chunk.doc_path or "", r.chunk.page_num or 0)
        if k not in seen and k[1] > 0:
            seen.add(k); top_keys.append(k)

    best: dict[tuple, tuple[int, str]] = {}
    for c in idx.chunk_store:
        if c.content_type == "screenshot" and c.image_b64 and c.page_num and c.doc_path:
            k = (c.doc_path, c.page_num)
            sz = len(c.image_b64)
            if k not in best or sz > best[k][0]:
                best[k] = (sz, c.image_b64)

    imgs = [best[k][1] for k in top_keys if k in best]
    return imgs or None
