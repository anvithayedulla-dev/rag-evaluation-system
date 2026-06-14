"""
End-to-end experiment runner.

Runs 50 test questions across:
  - 3 chunking strategies (fixed, overlap, semantic)
  - 3 LLM models (llama3, mixtral, gemini-flash)
  - 3 doc types (sec, cfpb, policy)
  - 2 parsing modes (basic text-only, multimodal)

Total combinations: 3×3×2 = 18 per question; 50 questions → up to 900 rows.
In practice we run a subset proportioned by doc type.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from app.config import get_settings
from app.core.llm import generate, ALL_MODELS
from app.db.logger import log_result
from app.eval.failure_classifier import classify_failure
from app.eval.ragas_eval import evaluate_response
from app.parsing.extractor import extract_pdf
from app.rag.chunker import chunk_extracted, ChunkStrategy
from app.rag.indexer import RAGIndex, build_indexes
from app.rag.retriever import HybridRetriever

logger = logging.getLogger(__name__)

STRATEGIES: list[ChunkStrategy] = ["fixed", "overlap", "semantic"]
DOC_TYPES = ["sec", "cfpb", "policy"]


@dataclass
class ExperimentConfig:
    questions_path: str     # JSON file: list of {question, ground_truth, doc_type}
    doc_dir: str            # Root directory with sec/, cfpb/, policy/ subdirs
    index_dir: str          # Where FAISS indexes are persisted
    models: list[str]       # Subset of ALL_MODELS to run
    parsing_modes: list[str]  # ["basic", "multimodal"] or either
    groq_api_key: str
    google_api_key: str
    cohere_api_key: str


def _basic_extract(pdf_path: str):
    """Text-only extraction baseline (no images/screenshots)."""
    import fitz
    doc = fitz.open(pdf_path)
    chunks = []
    from app.parsing.extractor import ExtractedChunk
    for i, page in enumerate(doc):
        text = page.get_text("text").strip()
        if text:
            chunks.append(ExtractedChunk(
                chunk_id=f"{pdf_path}::p{i+1}::text",
                doc_path=pdf_path,
                page_num=i + 1,
                content_type="text",
                text=text,
                image_b64=None,
                metadata={"source": pdf_path, "page": i + 1},
            ))
    doc.close()
    return chunks


def build_all_indexes(
    doc_dir: str,
    index_dir: str,
    parsing_mode: str = "multimodal",
) -> dict[str, RAGIndex]:
    """
    Extract all PDFs and build one FAISS index per chunking strategy.
    Index directory: index_dir/{parsing_mode}/{strategy}.faiss
    """
    save_dir = Path(index_dir) / parsing_mode
    settings = get_settings()

    all_chunks_by_strategy: dict[str, list] = {s: [] for s in STRATEGIES}

    for doc_type in DOC_TYPES:
        type_dir = Path(doc_dir) / doc_type
        if not type_dir.exists():
            logger.warning("Document directory %s does not exist", type_dir)
            continue
        for pdf_path in type_dir.glob("**/*.pdf"):
            logger.info("Processing %s (mode=%s)", pdf_path, parsing_mode)
            if parsing_mode == "multimodal":
                raw = extract_pdf(pdf_path)
            else:
                raw = _basic_extract(str(pdf_path))

            for strategy in STRATEGIES:
                chunked = chunk_extracted(
                    raw, strategy,
                    fixed_size=settings.fixed_chunk_size,
                    overlap=settings.overlap_chunk_overlap,
                )
                all_chunks_by_strategy[strategy].extend(chunked)

    return build_indexes(all_chunks_by_strategy, save_dir)


def run_experiment(config: ExperimentConfig) -> list[dict]:
    """Run the full experiment and return all logged result rows."""
    settings = get_settings()
    results = []

    with open(config.questions_path) as f:
        questions = json.load(f)

    for parsing_mode in config.parsing_modes:
        logger.info("=== Parsing mode: %s ===", parsing_mode)
        indexes = build_all_indexes(config.doc_dir, config.index_dir, parsing_mode)

        for strategy in STRATEGIES:
            index = indexes.get(strategy)
            if index is None:
                logger.warning("No index for strategy=%s mode=%s", strategy, parsing_mode)
                continue

            retriever = HybridRetriever(index, cohere_api_key=config.cohere_api_key)

            for q_item in questions:
                question = q_item["question"]
                ground_truth = q_item.get("ground_truth", "")
                doc_type = q_item.get("doc_type", "unknown")

                retrieved = retriever.retrieve(
                    question,
                    top_k_faiss=settings.top_k_faiss,
                    top_k_bm25=settings.top_k_bm25,
                    top_k_rerank=settings.top_k_rerank,
                )
                context_chunks = [r.chunk.text or "" for r in retrieved if r.chunk.text]
                image_b64 = next(
                    (r.chunk.image_b64 for r in retrieved if r.chunk.image_b64), None
                )

                for model_key in config.models:
                    try:
                        answer = generate(
                            query=question,
                            context_chunks=context_chunks,
                            model_key=model_key,
                            groq_api_key=config.groq_api_key,
                            google_api_key=config.google_api_key,
                            image_b64=image_b64 if model_key == "gemini-flash" else None,
                        )
                    except Exception as e:
                        logger.error("LLM %s failed: %s", model_key, e)
                        answer = f"ERROR: {e}"

                    scores = evaluate_response(
                        question=question,
                        answer=answer,
                        contexts=context_chunks,
                        ground_truth=ground_truth,
                        google_api_key=config.google_api_key,
                    )
                    failure = classify_failure(scores, retrieved, question, answer)

                    row_id = log_result(
                        query=question,
                        answer=answer,
                        model_used=model_key,
                        chunking_strategy=strategy,
                        doc_type=doc_type,
                        parsing_mode=parsing_mode,
                        scores=scores,
                        failure=failure,
                        retrieved_chunk_ids=[r.chunk.chunk_id for r in retrieved],
                        ground_truth=ground_truth,
                    )
                    results.append({"id": row_id, "model": model_key, "strategy": strategy})
                    logger.info(
                        "Logged row %d | model=%s strategy=%s F=%.2f R=%.2f",
                        row_id, model_key, strategy, scores.faithfulness, scores.context_recall
                    )

    return results
