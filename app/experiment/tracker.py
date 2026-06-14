"""Writes fully instrumented ExperimentRun records to the database."""

import json
import logging
import uuid
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class RunConfig:
    question: str
    ground_truth: str = ""
    doc_type: str = "general"
    parsing_mode: str = "multimodal"
    chunking_strategy: str = "fixed"
    embedding_model: str = "minilm"
    model_key: str = "llama3-8b"
    question_source: str = "text"   # text | visual
    benchmark_id: str | None = None


def run_and_track(cfg: RunConfig, retriever, settings) -> dict:
    """
    Execute one full RAG pipeline run and log every metric to the DB.
    Returns the result dict.
    """
    import json as _json
    from app.core.llm import generate
    from app.evaluation.ragas_eval import evaluate_response
    from app.evaluation.hallucination import detect as detect_hallucination
    from app.evaluation.retrieval_metrics import compute_all, find_relevant_ids
    from app.evaluation.failure_classifier import classify_failure

    run_id = str(uuid.uuid4())
    result: dict = {
        "run_id": run_id,
        "question": cfg.question,
        "ground_truth": cfg.ground_truth,
        "doc_type": cfg.doc_type,
        "parsing_mode": cfg.parsing_mode,
        "chunking_strategy": cfg.chunking_strategy,
        "embedding_model": cfg.embedding_model,
        "model_used": cfg.model_key,
        "question_source": cfg.question_source,
        "benchmark_id": cfg.benchmark_id,
        "reranker_used": True,
    }

    # ── Retrieval ─────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    retrieved = retriever.retrieve(
        cfg.question,
        top_k_faiss=settings.top_k_faiss,
        top_k_bm25=settings.top_k_bm25,
        top_k_rerank=settings.top_k_rerank,
    )
    result["retrieval_latency_ms"] = int((time.perf_counter() - t0) * 1000)

    retrieved_ids   = [r.chunk.chunk_id for r in retrieved]
    retrieved_texts = [r.chunk.text or "" for r in retrieved]
    context_chunks  = [t for t in retrieved_texts if t]

    result["retrieved_chunk_ids"]   = _json.dumps(retrieved_ids)
    result["retrieved_chunk_texts"] = _json.dumps(retrieved_texts)

    # Retrieval metrics (token-overlap heuristic against ground truth)
    if cfg.ground_truth:
        chunk_texts = {r.chunk.chunk_id: r.chunk.text or "" for r in retrieved}
        relevant_ids = find_relevant_ids(chunk_texts, cfg.ground_truth)
        metrics = compute_all(retrieved_ids, relevant_ids, k=5)
        result.update({
            "retrieval_precision": metrics["precision_at_k"],
            "retrieval_recall":    metrics["recall_at_k"],
            "retrieval_mrr":       metrics["mrr"],
            "retrieval_ndcg":      metrics["ndcg_at_k"],
        })

    # ── Generation ────────────────────────────────────────────────────────────
    idx = retriever.index
    images_b64 = None
    if cfg.model_key == "gemini-flash":
        seen, top_dp = set(), []
        for r in retrieved[:3]:
            k = (r.chunk.doc_path or "", r.chunk.page_num or 0)
            if k not in seen and k[1] > 0:
                seen.add(k); top_dp.append(k)
        dp_ss = {}
        for c in idx.chunk_store:
            if c.content_type == "screenshot" and c.image_b64 and c.page_num and c.doc_path:
                k = (c.doc_path, c.page_num)
                sz = len(c.image_b64)
                if k not in dp_ss or sz > dp_ss[k][0]:
                    dp_ss[k] = (sz, c.image_b64)
        images_b64 = [dp_ss[k][1] for k in top_dp if k in dp_ss] or None

    t1 = time.perf_counter()
    try:
        answer = generate(
            query=cfg.question,
            context_chunks=context_chunks,
            model_key=cfg.model_key,
            groq_api_key=settings.groq_api_key,
            google_api_key=settings.google_api_key,
            images_b64=images_b64,
        )
    except Exception as e:
        answer = f"ERROR: {e}"
    result["generation_latency_ms"] = int((time.perf_counter() - t1) * 1000)
    result["answer"] = answer

    # ── RAGAS ─────────────────────────────────────────────────────────────────
    try:
        scores = evaluate_response(
            cfg.question, answer, context_chunks,
            cfg.ground_truth, settings.google_api_key,
        )
        result.update({
            "faithfulness":     scores.faithfulness,
            "answer_relevancy": scores.answer_relevancy,
            "context_recall":   scores.context_recall,
            # legacy column names for old dashboard queries
            "groundedness_score": scores.faithfulness,
            "relevance_score":    scores.answer_relevancy,
            "recall_score":       scores.context_recall,
        })
    except Exception as e:
        logger.warning("RAGAS failed: %s", e)
        scores = None

    # ── Hallucination ─────────────────────────────────────────────────────────
    try:
        hall = detect_hallucination(answer, context_chunks, settings.groq_api_key)
        result.update({
            "hallucination_score":    hall.score,
            "hallucination_verdict":  hall.verdict,
            "hallucinated_sentences": _json.dumps([
                {"sentence": v.sentence, "supported": v.supported, "explanation": v.explanation}
                for v in hall.sentences
            ]),
        })
    except Exception as e:
        logger.warning("Hallucination detection failed: %s", e)

    # ── Failure Classification ────────────────────────────────────────────────
    try:
        if scores:
            failure = classify_failure(scores, retrieved, cfg.question, answer)
            result.update({
                "failure_category":    failure.failure_type.value,
                "failure_evidence":    failure.explanation,
                "failure_type":        failure.failure_type.value,
                "failure_explanation": failure.explanation,
            })
    except Exception as e:
        logger.warning("Failure classification failed: %s", e)

    # ── Persist ───────────────────────────────────────────────────────────────
    _save(result)
    return result


def _save(result: dict) -> None:
    from app.db.session import get_session
    from app.db.models import ExperimentRun
    try:
        with get_session() as session:
            run = ExperimentRun(
                run_id=result.get("run_id"),
                benchmark_id=result.get("benchmark_id"),
                doc_type=result.get("doc_type", "general"),
                parsing_mode=result.get("parsing_mode", "multimodal"),
                chunking_strategy=result.get("chunking_strategy", "fixed"),
                embedding_model=result.get("embedding_model", "minilm"),
                reranker_used=result.get("reranker_used", False),
                model_used=result.get("model_used", ""),
                question=result.get("question", ""),
                query=result.get("question", ""),
                ground_truth=result.get("ground_truth", ""),
                question_source=result.get("question_source", "text"),
                answer=result.get("answer", ""),
                retrieved_chunk_ids=result.get("retrieved_chunk_ids"),
                retrieved_chunk_texts=result.get("retrieved_chunk_texts"),
                retrieval_precision=result.get("retrieval_precision"),
                retrieval_recall=result.get("retrieval_recall"),
                retrieval_mrr=result.get("retrieval_mrr"),
                retrieval_ndcg=result.get("retrieval_ndcg"),
                retrieval_latency_ms=result.get("retrieval_latency_ms"),
                generation_latency_ms=result.get("generation_latency_ms"),
                faithfulness=result.get("faithfulness"),
                answer_relevancy=result.get("answer_relevancy"),
                context_recall=result.get("context_recall"),
                groundedness_score=result.get("groundedness_score"),
                relevance_score=result.get("relevance_score"),
                recall_score=result.get("recall_score"),
                hallucination_score=result.get("hallucination_score"),
                hallucination_verdict=result.get("hallucination_verdict"),
                hallucinated_sentences=result.get("hallucinated_sentences"),
                failure_category=result.get("failure_category"),
                failure_evidence=result.get("failure_evidence"),
                failure_type=result.get("failure_type"),
                failure_explanation=result.get("failure_explanation"),
            )
            session.add(run)
            session.commit()
    except Exception as e:
        logger.error("Failed to save experiment run: %s", e)


def fetch_runs(limit: int = 500, benchmark_id: str | None = None) -> list[dict]:
    from app.db.session import get_session
    from app.db.models import ExperimentRun
    session = get_session()
    try:
        q = session.query(ExperimentRun).order_by(ExperimentRun.timestamp.desc())
        if benchmark_id:
            q = q.filter(ExperimentRun.benchmark_id == benchmark_id)
        rows = q.limit(limit).all()
        return [
            {c.name: getattr(row, c.name) for c in ExperimentRun.__table__.columns}
            for row in rows
        ]
    finally:
        session.close()


def fetch_analytics() -> dict:
    from app.db.session import get_session
    from app.db.models import ExperimentRun
    from sqlalchemy import func
    session = get_session()
    try:
        rows = session.query(ExperimentRun).all()
        if not rows:
            return {"total": 0, "by_model": {}, "by_strategy": {}, "by_failure": {}}

        by_model: dict = {}
        by_strategy: dict = {}
        by_failure: dict = {}

        for row in rows:
            m = row.model_used or "unknown"
            s = row.chunking_strategy or "unknown"
            f = row.failure_type or row.failure_category or "none"

            for bucket, key in [(by_model, m), (by_strategy, s), (by_failure, f)]:
                if key not in bucket:
                    bucket[key] = {"count": 0, "faithfulness": [], "answer_relevancy": [], "context_recall": []}
                bucket[key]["count"] += 1
                bucket[key]["faithfulness"].append(row.groundedness_score or row.faithfulness or 0)
                bucket[key]["answer_relevancy"].append(row.relevance_score or row.answer_relevancy or 0)
                bucket[key]["context_recall"].append(row.recall_score or row.context_recall or 0)

        def _avg(lst):
            return round(sum(lst) / len(lst), 4) if lst else 0.0

        def _summarise(bucket):
            return {
                k: {
                    "count": v["count"],
                    "faithfulness": _avg(v["faithfulness"]),
                    "answer_relevancy": _avg(v["answer_relevancy"]),
                    "context_recall": _avg(v["context_recall"]),
                }
                for k, v in bucket.items()
            }

        return {
            "total": len(rows),
            "by_model": _summarise(by_model),
            "by_strategy": _summarise(by_strategy),
            "by_failure": {k: v["count"] for k, v in by_failure.items()},
        }
    finally:
        session.close()
