"""Convenience functions for logging experiment results."""

import json
import uuid
from datetime import datetime

from app.db.models import ExperimentRun as ExperimentResult
from app.db.session import get_session
from app.eval.ragas_eval import EvalScores
from app.eval.failure_classifier import FailureReport


def log_result(
    query: str,
    answer: str,
    model_used: str,
    chunking_strategy: str,
    doc_type: str,
    parsing_mode: str,
    scores: EvalScores,
    failure: FailureReport,
    retrieved_chunk_ids: list[str],
    ground_truth: str = "",
) -> int:
    """Persist one experiment result row. Returns the new row ID."""
    session = get_session()
    try:
        row = ExperimentResult(
            run_id=str(uuid.uuid4()),
            timestamp=datetime.utcnow(),
            # query stored in both legacy + new column
            query=query,
            question=query,
            ground_truth=ground_truth,
            model_used=model_used,
            chunking_strategy=chunking_strategy,
            doc_type=doc_type,
            parsing_mode=parsing_mode,
            answer=answer,
            retrieved_chunk_ids=json.dumps(retrieved_chunk_ids),
            # RAGAS — new columns
            faithfulness=scores.faithfulness,
            answer_relevancy=scores.answer_relevancy,
            context_recall=scores.context_recall,
            # RAGAS — legacy columns for dashboard backward compat
            groundedness_score=scores.faithfulness,
            relevance_score=scores.answer_relevancy,
            recall_score=scores.context_recall,
            # Failure — new columns
            failure_category=failure.failure_type.value,
            failure_explanation=failure.explanation,
            # Failure — legacy column
            failure_type=failure.failure_type.value,
        )
        session.add(row)
        session.commit()
        session.refresh(row)
        return row.id
    finally:
        session.close()


def fetch_all_results() -> list[dict]:
    session = get_session()
    try:
        rows = session.query(ExperimentResult).all()
        results = []
        for row in rows:
            results.append({
                "id": row.id,
                "timestamp": str(row.timestamp),
                "query": row.query or row.question or "",
                "answer": row.answer or "",
                "model_used": row.model_used or "",
                "chunking_strategy": row.chunking_strategy or "",
                "doc_type": row.doc_type or "",
                "parsing_mode": row.parsing_mode or "",
                "ground_truth": row.ground_truth or "",
                "groundedness_score": row.groundedness_score or row.faithfulness or 0.0,
                "relevance_score": row.relevance_score or row.answer_relevancy or 0.0,
                "recall_score": row.recall_score or row.context_recall or 0.0,
                "failure_type": row.failure_type or row.failure_category or "none",
                "failure_explanation": row.failure_explanation or "",
            })
        return results
    finally:
        session.close()
