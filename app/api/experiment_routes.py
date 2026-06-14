"""Research experiment API endpoints."""

import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from app.config import get_settings
from app.experiment.tracker import fetch_runs, fetch_analytics
from app.chunking.registry import ALL_CHUNKING_STRATEGIES
from app.llm.registry import ALL_MODELS

logger = logging.getLogger(__name__)
router = APIRouter()


class BenchmarkRequest(BaseModel):
    doc_type:     str = "general"
    parsing_mode: str = "multimodal"
    n_questions:  int = 5
    strategies:   list[str] = ["fixed", "overlap", "semantic"]
    models:       list[str] = ["llama3-8b", "llama3-70b", "gemini-flash"]
    embedding_model: str = "minilm"
    run_hallucination_check: bool = True


@router.post("/benchmark")
def run_benchmark(req: BenchmarkRequest):
    """Generate questions from indexed docs and run all model×strategy combos."""
    from app.experiment.benchmark import run_benchmark as _run

    # Validate
    bad_strategies = [s for s in req.strategies if s not in ALL_CHUNKING_STRATEGIES]
    if bad_strategies:
        raise HTTPException(400, f"Unknown strategies: {bad_strategies}. Available: {ALL_CHUNKING_STRATEGIES}")
    bad_models = [m for m in req.models if m not in ALL_MODELS]
    if bad_models:
        raise HTTPException(400, f"Unknown models: {bad_models}. Available: {ALL_MODELS}")

    settings = get_settings()
    result = _run(
        doc_type=req.doc_type,
        parsing_mode=req.parsing_mode,
        n_questions=req.n_questions,
        strategies=req.strategies,
        models=req.models,
        embedding_model=req.embedding_model,
        settings=settings,
        run_hallucination_check=req.run_hallucination_check,
    )
    return result


@router.get("/experiments")
def list_experiments(limit: int = 500, benchmark_id: Optional[str] = None):
    """Return all experiment runs, optionally filtered by benchmark_id."""
    runs = fetch_runs(limit=limit, benchmark_id=benchmark_id)
    return {"runs": runs, "total": len(runs)}


@router.get("/analytics")
def analytics():
    """Pre-aggregated analytics for dashboard pages."""
    return fetch_analytics()
