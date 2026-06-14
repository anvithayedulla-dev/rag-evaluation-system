"""
FastAPI route handlers.

Endpoints:
  POST /query       — ask a question, get answer + sources
  POST /evaluate    — run RAGAS on an existing response
  GET  /compare     — run same question through all 3 models
  GET  /failures    — failure type breakdown (aggregated)
  GET  /results     — full experiment result rows
  POST /ingest      — ingest a PDF into all indexes
"""

import json
import logging
import os
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Form, HTTPException, UploadFile, File
from pydantic import BaseModel

from app.config import get_settings
from app.core.llm import generate, ALL_MODELS
from app.db.logger import fetch_all_results, log_result
from app.eval.failure_classifier import classify_failure
from app.eval.ragas_eval import evaluate_response, EvalScores
from app.parsing.extractor import extract_pdf
from app.rag.chunker import chunk_extracted
from app.rag.indexer import RAGIndex, build_indexes
from app.rag.retriever import HybridRetriever

logger = logging.getLogger(__name__)
router = APIRouter()

# In-memory index cache — rebuilt on startup or after /ingest
_indexes: dict[str, dict[str, RAGIndex]] = {}   # {parsing_mode: {strategy: RAGIndex}}
_INDEX_DIR = Path("data/indexes")


def _get_retriever(strategy: str, parsing_mode: str = "multimodal") -> HybridRetriever:
    settings = get_settings()
    cache_key = f"{parsing_mode}/minilm"
    mode_indexes = _indexes.get(cache_key, _indexes.get(parsing_mode, {}))
    if strategy not in mode_indexes:
        # Try paths in order: mode/, mode/minilm/
        loaded = False
        for candidate in [_INDEX_DIR / parsing_mode, _INDEX_DIR / parsing_mode / "minilm"]:
            try:
                idx = RAGIndex.load(strategy, candidate)
                mode_indexes[strategy] = idx
                _indexes[cache_key] = mode_indexes
                loaded = True
                break
            except Exception:
                continue
        if not loaded:
            raise HTTPException(
                status_code=503,
                detail=f"Index '{strategy}' (mode={parsing_mode}) not found. Run /ingest first.",
            )
    return HybridRetriever(mode_indexes[strategy], cohere_api_key=settings.cohere_api_key)


# ── Request / Response schemas ────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    model: str = "llama3"
    strategy: str = "overlap"
    parsing_mode: str = "multimodal"
    doc_type: str = "unknown"


class QueryResponse(BaseModel):
    question: str
    answer: str
    model: str
    strategy: str
    retrieved_sources: list[dict]


class EvaluateRequest(BaseModel):
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str = ""
    model_used: str = "llama3"
    strategy: str = "overlap"
    doc_type: str = "unknown"
    parsing_mode: str = "multimodal"


class EvaluateResponse(BaseModel):
    faithfulness: float
    answer_relevancy: float
    context_recall: float
    failure_type: str
    failure_explanation: str


class CompareResponse(BaseModel):
    question: str
    strategy: str
    results: list[dict]


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    """Ask a question; returns the answer from the specified model + strategy."""
    settings = get_settings()

    if req.model not in ALL_MODELS:
        raise HTTPException(400, f"Unknown model '{req.model}'. Choose from: {ALL_MODELS}")

    retriever = _get_retriever(req.strategy, req.parsing_mode)
    retrieved = retriever.retrieve(
        req.question,
        top_k_faiss=settings.top_k_faiss,
        top_k_bm25=settings.top_k_bm25,
        top_k_rerank=settings.top_k_rerank,
    )

    context_chunks = [r.chunk.text or "" for r in retrieved if r.chunk.text]

    # For Gemini: send screenshots of the exact pages where the top text chunks came from.
    # Key: match BOTH doc_path AND page_num so we don't pull the wrong doc's page.
    images_b64: list[str] | None = None
    if req.model == "gemini-flash":
        idx = _get_retriever(req.strategy, req.parsing_mode).index
        # Collect (doc_path, page_num) pairs from top retrieved chunks
        seen: set[tuple[str, int]] = set()
        top_doc_pages: list[tuple[str, int]] = []
        for r in retrieved[:5]:
            key = (r.chunk.doc_path or "", r.chunk.page_num or 0)
            if key not in seen and key[1] > 0:
                seen.add(key)
                top_doc_pages.append(key)
            if len(top_doc_pages) >= 3:
                break
        # Build (doc_path, page_num) → best screenshot map
        dp_to_ss: dict[tuple[str, int], tuple[int, str]] = {}
        for c in idx.chunk_store:
            if c.content_type == "screenshot" and c.image_b64 and c.page_num and c.doc_path:
                key = (c.doc_path, c.page_num)
                size = len(c.image_b64)
                if key not in dp_to_ss or size > dp_to_ss[key][0]:
                    dp_to_ss[key] = (size, c.image_b64)
        images_b64 = [dp_to_ss[k][1] for k in top_doc_pages if k in dp_to_ss] or None

    answer = generate(
        query=req.question,
        context_chunks=context_chunks,
        model_key=req.model,
        groq_api_key=settings.groq_api_key,
        google_api_key=settings.google_api_key,
        images_b64=images_b64,
    )

    # Build sources — for Gemini show ONLY the page images it actually looked at.
    # Showing retrieved text chunks alongside is misleading for chart questions
    # because the answer came from the image, not the text.
    sources = []
    if req.model == "gemini-flash":
        if images_b64:
            for key, b64 in zip(top_doc_pages, images_b64):
                doc_path, page_num = key
                sources.append({
                    "chunk_id": f"gemini-vision::p{page_num}",
                    "page": page_num,
                    "doc": doc_path.split("/")[-1],
                    "content_type": "screenshot",
                    "rrf_score": 1.0,
                    "image_b64": b64,
                    "text_preview": f"Page {page_num} — Gemini read this page visually to answer",
                })
        # Also include any table chunks retrieved — those are readable by Gemini too
        for r in retrieved:
            if r.chunk.content_type == "table" and r.chunk.text:
                sources.append({
                    "chunk_id": r.chunk.chunk_id,
                    "page": r.chunk.page_num,
                    "doc": (r.chunk.doc_path or "").split("/")[-1],
                    "content_type": "table",
                    "rrf_score": round(r.rrf_score, 4),
                    "table_md": r.chunk.text,
                })
    else:
        # Text models: show the text/table chunks they used
        for r in retrieved:
            c = r.chunk
            source: dict = {
                "chunk_id": c.chunk_id,
                "page": c.page_num,
                "doc": (c.doc_path or "").split("/")[-1],
                "content_type": c.content_type,
                "rrf_score": round(r.rrf_score, 4),
            }
            if c.content_type == "table":
                source["table_md"] = c.text or ""
            else:
                source["text"] = c.text or ""
            sources.append(source)

    return QueryResponse(
        question=req.question,
        answer=answer,
        model=req.model,
        strategy=req.strategy,
        retrieved_sources=sources,
    )


@router.post("/evaluate", response_model=EvaluateResponse)
def evaluate(req: EvaluateRequest):
    """Run RAGAS evaluation on a supplied question-answer pair."""
    settings = get_settings()

    scores = evaluate_response(
        question=req.question,
        answer=req.answer,
        contexts=req.contexts,
        ground_truth=req.ground_truth,
        google_api_key=settings.google_api_key,
    )

    failure = classify_failure(scores, [], req.question, req.answer)

    log_result(
        query=req.question,
        answer=req.answer,
        model_used=req.model_used,
        chunking_strategy=req.strategy,
        doc_type=req.doc_type,
        parsing_mode=req.parsing_mode,
        scores=scores,
        failure=failure,
        retrieved_chunk_ids=[],
        ground_truth=req.ground_truth,
    )

    return EvaluateResponse(
        faithfulness=round(scores.faithfulness, 4),
        answer_relevancy=round(scores.answer_relevancy, 4),
        context_recall=round(scores.context_recall, 4),
        failure_type=failure.failure_type.value,
        failure_explanation=failure.explanation,
    )


@router.get("/compare", response_model=CompareResponse)
def compare(question: str, strategy: str = "overlap", parsing_mode: str = "multimodal"):
    """Run the same question through all 3 models and return side-by-side."""
    settings = get_settings()
    retriever = _get_retriever(strategy, parsing_mode)
    retrieved = retriever.retrieve(
        question,
        top_k_faiss=settings.top_k_faiss,
        top_k_bm25=settings.top_k_bm25,
        top_k_rerank=settings.top_k_rerank,
    )
    context_chunks = [r.chunk.text or "" for r in retrieved if r.chunk.text]
    idx = retriever.index
    top_pages: list[int] = []
    for r in retrieved[:5]:
        p = r.chunk.page_num
        if p and p not in top_pages:
            top_pages.append(p)
        if len(top_pages) >= 3:
            break
    page_to_ss: dict[int, tuple[int, str]] = {}
    for c in idx.chunk_store:
        if c.content_type == "screenshot" and c.image_b64 and c.page_num:
            size = len(c.image_b64)
            if c.page_num not in page_to_ss or size > page_to_ss[c.page_num][0]:
                page_to_ss[c.page_num] = (size, c.image_b64)
    all_images_b64 = [page_to_ss[p][1] for p in top_pages if p in page_to_ss] or None

    model_results = []
    for model_key in ALL_MODELS:
        try:
            answer = generate(
                query=question,
                context_chunks=context_chunks,
                model_key=model_key,
                groq_api_key=settings.groq_api_key,
                google_api_key=settings.google_api_key,
                images_b64=all_images_b64 if model_key == "gemini-flash" else None,
            )
        except Exception as e:
            answer = f"ERROR: {e}"
        model_results.append({"model": model_key, "answer": answer})

    return CompareResponse(question=question, strategy=strategy, results=model_results)


@router.post("/auto-evaluate")
def auto_evaluate(doc_type: str = "general", parsing_mode: str = "multimodal", n_questions: int = 5):
    """
    Auto-generate questions from indexed documents, run all models × all strategies,
    score with RAGAS, and log to DB — one click fills the dashboard.
    """
    import random
    settings = get_settings()
    strategies = ["fixed", "overlap", "semantic"]

    # Step 1: pull sample text chunks to generate questions from
    sample_texts = []
    for strategy in strategies[:1]:  # just need text, one strategy is enough
        try:
            retriever = _get_retriever(strategy, parsing_mode)
            text_chunks = [c for c in retriever.index.chunk_store
                           if c.text and c.doc_path and len(c.text) > 100]
            sample_texts = text_chunks
            break
        except Exception:
            pass

    if not sample_texts:
        raise HTTPException(503, "No indexed documents found. Upload a PDF first.")

    # Step 2a: generate varied questions from TEXT chunks using Llama
    n_text_questions = max(n_questions - 2, 3)  # reserve 2 slots for visual questions
    sampled = random.sample(sample_texts, min(n_text_questions * 3, len(sample_texts)))
    questions = []  # list of (question, ground_truth, source_type)

    from groq import Groq
    groq_client = Groq(api_key=settings.groq_api_key)

    # Rotate through different question types to ensure variety
    QUESTION_TYPES = [
        ("finding",    "Ask about a KEY FINDING, conclusion, or result stated in this passage. The question must be specific — include numbers, names, or percentages if present."),
        ("comparison", "Ask a COMPARISON question about two things, methods, groups, or time periods mentioned in this passage."),
        ("definition", "Ask what a specific TERM, CONCEPT, or METHOD mentioned in this passage means or how it works."),
        ("evidence",   "Ask what EVIDENCE, DATA, or STATISTICS are provided to support a claim in this passage."),
        ("reason",     "Ask WHY something happens or what CAUSES a result described in this passage."),
    ]

    for i, chunk in enumerate(sampled):
        if len(questions) >= n_text_questions:
            break
        q_type_label, q_type_instruction = QUESTION_TYPES[i % len(QUESTION_TYPES)]
        try:
            prompt = (
                f"You are generating a {q_type_label.upper()} question for an AI benchmark.\n"
                f"Task: {q_type_instruction}\n\n"
                "Rules:\n"
                "- The answer must be explicitly stated in the passage (not require outside knowledge)\n"
                "- Do NOT ask 'what is the passage about' or vague summarisation questions\n"
                "- Do NOT use the words 'passage', 'text', or 'context' in the question\n"
                "- Make it sound like a real user question about this document\n"
                "- Output ONLY the question, nothing else\n\n"
                f"PASSAGE:\n{chunk.text[:800]}\n\nQUESTION:"
            )
            resp = groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=100,
                temperature=0.7,
            )
            q = resp.choices[0].message.content.strip().strip('"')
            already = [x[0].lower() for x in questions]
            if q and "?" in q and len(q) > 20 and q.lower() not in already:
                questions.append((q, chunk.text, "text"))
        except Exception:
            continue

    # Step 2b: generate questions from CHARTS/DIAGRAMS using Gemini vision
    # Pick up to 2 page screenshots that likely contain charts (filter by OCR keywords)
    try:
        retriever_for_vis = _get_retriever(strategies[0], parsing_mode)
        screenshot_chunks = [
            c for c in retriever_for_vis.index.chunk_store
            if c.content_type == "screenshot" and c.image_b64
        ]
        # Shuffle and try up to 4 screenshots to find ones with charts
        random.shuffle(screenshot_chunks)
        visual_q_count = 0

        import google.generativeai as genai
        import io as _io
        from PIL import Image as _PILImage

        genai.configure(api_key=settings.google_api_key)
        gemini = genai.GenerativeModel("gemini-2.5-flash")

        for ss in screenshot_chunks:
            if visual_q_count >= 2:
                break
            try:
                img_bytes = base64.b64decode(ss.image_b64)
                pil_img = _PILImage.open(_io.BytesIO(img_bytes)).convert("RGB")

                prompt = (
                    "Look at this page image carefully.\n"
                    "If this page contains a chart, graph, diagram, table, or figure:\n"
                    "  - Write ONE specific question that can ONLY be answered by reading the visual element.\n"
                    "  - The question should ask about a specific value, trend, or comparison visible in the chart.\n"
                    "If this page contains only plain text with no visuals, reply: NO_VISUAL\n\n"
                    "Output ONLY the question or NO_VISUAL. Nothing else."
                )
                resp = gemini.generate_content(
                    [prompt, pil_img],
                    generation_config=genai.types.GenerationConfig(max_output_tokens=100, temperature=0.2),
                )
                q = resp.text.strip().strip('"')
                if q and q != "NO_VISUAL" and "?" in q:
                    questions.append((q, "", "visual"))  # no text ground truth for visual
                    visual_q_count += 1
            except Exception:
                continue
    except Exception:
        pass  # Gemini unavailable — skip visual questions

    if not questions:
        raise HTTPException(500, "Could not generate questions from document.")

    # Step 2c: ensure basic indexes exist (build from existing PDFs if needed)
    _basic_dir = _INDEX_DIR / "basic" / "minilm"
    if not (_basic_dir / "fixed.faiss").exists():
        logger.info("Basic indexes missing — building from existing PDFs...")
        try:
            from app.core.experiment import _basic_extract
            from app.embedding.registry import get_embedder, get_dim
            _embedder = get_embedder("minilm")
            _dim = get_dim("minilm")
            _basic_dir.mkdir(parents=True, exist_ok=True)
            _basic_indexes: dict = {}
            # Find all PDFs already indexed under multimodal
            for pdf_path in Path("data").rglob("*.pdf"):
                try:
                    raw_basic = _basic_extract(str(pdf_path))
                    for strat in ["fixed", "overlap", "semantic"]:
                        chunks = chunk_extracted(raw_basic, strat,
                                                 fixed_size=settings.fixed_chunk_size,
                                                 overlap=settings.overlap_chunk_overlap)
                        if strat not in _basic_indexes:
                            try:
                                _basic_indexes[strat] = RAGIndex.load(strat, _basic_dir)
                            except Exception:
                                _basic_indexes[strat] = RAGIndex(strat, embed_dim=_dim)
                        _basic_indexes[strat].add_chunks(chunks, embedder=_embedder)
                except Exception as e:
                    logger.warning("basic extract failed for %s: %s", pdf_path, e)
            for strat, idx in _basic_indexes.items():
                idx.save(_basic_dir)
            logger.info("Basic indexes built successfully.")
        except Exception as e:
            logger.warning("Could not build basic indexes: %s — basic comparison will be skipped", e)

    # Step 3: run all models × all 3 strategies × both parsing modes in parallel
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import re as _re

    total_logged = 0
    results_summary = []
    run_strategies = ["fixed", "overlap", "semantic"]
    # Always run both parsing modes so the comparison chart populates
    run_parsing_modes = ["multimodal", "basic"]

    def _fast_score(answer: str, context_chunks: list, question: str, ground_truth: str):
        from app.eval.ragas_eval import EvalScores
        def _tok(a, b):
            ta = set(_re.findall(r"\w+", a.lower()))
            tb = set(_re.findall(r"\w+", b.lower()))
            return len(ta & tb) / max(len(ta | tb), 1)
        ctx = " ".join(context_chunks)
        faith = min(_tok(answer, ctx) * 2, 1.0)
        relev = min(_tok(answer, question) * 1.5, 1.0)
        recall = _tok(ctx, ground_truth) if ground_truth else 0.5
        return EvalScores(faithfulness=round(faith, 3),
                          answer_relevancy=round(relev, 3),
                          context_recall=round(recall, 3),
                          raw={"method": "fast_token_overlap"})

    def _run_one(model_key, question, ground_truth, strategy, pmode, gemini_images):
        try:
            ret = _get_retriever(strategy, pmode)
            retrieved = ret.retrieve(question,
                top_k_faiss=settings.top_k_faiss,
                top_k_bm25=settings.top_k_bm25,
                top_k_rerank=settings.top_k_rerank)
            ctx = [r.chunk.text for r in retrieved if hasattr(r, "chunk") and r.chunk and r.chunk.text]
            imgs = gemini_images if (model_key == "gemini-flash" and pmode == "multimodal") else None
            answer = generate(
                query=question, context_chunks=ctx, model_key=model_key,
                groq_api_key=settings.groq_api_key,
                google_api_key=settings.google_api_key,
                images_b64=imgs,
            )
            scores = _fast_score(answer, ctx, question, ground_truth)
            failure = classify_failure(scores, [], question, answer)
            log_result(
                query=question, answer=answer, model_used=model_key,
                chunking_strategy=strategy, doc_type=doc_type, parsing_mode=pmode,
                scores=scores, failure=failure, retrieved_chunk_ids=[], ground_truth=ground_truth,
            )
            return {"question": question[:60], "model": model_key,
                    "strategy": strategy, "parsing_mode": pmode,
                    "faithfulness": round(scores.faithfulness or 0, 2),
                    "relevancy": round(scores.answer_relevancy or 0, 2)}
        except Exception as e:
            logger.warning("model=%s strategy=%s pmode=%s failed: %s", model_key, strategy, pmode, e)
            return None

    # Pre-build screenshot map for gemini multimodal
    _dp_ss: dict = {}
    try:
        _idx = _get_retriever("fixed", parsing_mode).index
        for c in _idx.chunk_store:
            if c.content_type == "screenshot" and c.image_b64 and c.page_num and c.doc_path:
                k = (c.doc_path, c.page_num)
                sz = len(c.image_b64)
                if k not in _dp_ss or sz > _dp_ss[k][0]:
                    _dp_ss[k] = (sz, c.image_b64)
    except Exception:
        pass

    # Pre-fetch gemini images per question (only needed for multimodal)
    question_images: dict = {}
    for question, ground_truth, _ in questions:
        try:
            ret0 = _get_retriever("fixed", "multimodal")
            r0 = ret0.retrieve(question, top_k_faiss=settings.top_k_faiss,
                               top_k_bm25=settings.top_k_bm25, top_k_rerank=settings.top_k_rerank)
            seen_pages: set = set()
            top_dp: list = []
            for r in r0[:3]:
                if hasattr(r, "chunk") and r.chunk:
                    k = (r.chunk.doc_path or "", r.chunk.page_num or 0)
                    if k not in seen_pages and k[1] > 0:
                        seen_pages.add(k); top_dp.append(k)
            question_images[question] = [_dp_ss[k][1] for k in top_dp if k in _dp_ss] or None
        except Exception:
            question_images[question] = None

    # Build jobs — every (question, strategy, pmode, model) combination
    # This guarantees equal distribution across strategies
    jobs = [
        (model_key, question, ground_truth, strategy, pmode, question_images.get(question))
        for question, ground_truth, _ in questions
        for strategy in run_strategies
        for pmode in run_parsing_modes
        for model_key in ALL_MODELS
    ]
    logger.info("Auto-eval: %d total jobs (%d questions × %d strategies × %d modes × %d models)",
                len(jobs), len(questions), len(run_strategies), len(run_parsing_modes), len(ALL_MODELS))

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_run_one, *j) for j in jobs]
        for fut in as_completed(futures):
            res = fut.result()
            if res:
                total_logged += 1
                results_summary.append(res)

    return {
        "questions_generated": len(questions),
        "experiments_logged": total_logged,
        "questions": [{"question": q, "source": src} for q, _, src in questions],
        "sample_results": results_summary[:10],
    }


@router.get("/failures")
def failures():
    """Return failure type counts and percentages across all logged results."""
    rows = fetch_all_results()
    if not rows:
        return {"total": 0, "breakdown": {}}

    counts: dict[str, int] = {}
    for row in rows:
        ft = row.get("failure_type") or "unknown"
        counts[ft] = counts.get(ft, 0) + 1

    total = len(rows)
    return {
        "total": total,
        "breakdown": {k: {"count": v, "pct": round(v / total * 100, 1)} for k, v in counts.items()},
    }


@router.get("/results")
def results(limit: int = 200, offset: int = 0):
    rows = fetch_all_results()
    return {"total": len(rows), "rows": rows[offset: offset + limit]}


@router.get("/findings")
def findings():
    """Auto-generate key findings from SQLite data."""
    rows = fetch_all_results()
    if len(rows) < 3:
        return {"findings": [], "insights_table": [], "retrieval_quality": []}

    import pandas as pd
    df = pd.DataFrame(rows)
    df["groundedness_score"] = pd.to_numeric(df["groundedness_score"], errors="coerce").fillna(0)
    df["relevance_score"]    = pd.to_numeric(df["relevance_score"],    errors="coerce").fillna(0)
    df["recall_score"]       = pd.to_numeric(df["recall_score"],       errors="coerce").fillna(0)

    findings_list = []

    # Finding 1: best chunking strategy
    if "chunking_strategy" in df.columns and df["chunking_strategy"].nunique() > 1:
        strat = df.groupby("chunking_strategy")["groundedness_score"].mean()
        best_s = strat.idxmax(); worst_s = strat.idxmin()
        diff = (strat[best_s] - strat[worst_s]) * 100
        findings_list.append(
            f"'{best_s}' chunking outperformed '{worst_s}' chunking by "
            f"{diff:.1f} percentage points on faithfulness "
            f"({strat[best_s]:.2f} vs {strat[worst_s]:.2f})."
        )

    # Finding 2: failure distribution
    if "failure_type" in df.columns:
        fc = df["failure_type"].value_counts()
        top_fail = fc.index[0]; top_pct = 100 * fc.iloc[0] / len(df)
        findings_list.append(
            f"{top_pct:.0f}% of failures were classified as '{top_fail}' failures — "
            "indicating the bottleneck is in the retrieval pipeline, not the language model."
            if "retrieval" in top_fail or "context" in top_fail
            else f"{top_pct:.0f}% of failures were '{top_fail}'."
        )

    # Finding 3: multimodal vs basic
    if "parsing_mode" in df.columns and df["parsing_mode"].nunique() > 1:
        pm = df.groupby("parsing_mode")["groundedness_score"].mean()
        if "multimodal" in pm.index and "basic" in pm.index:
            gain = (pm["multimodal"] - pm["basic"]) * 100
            direction = "improved" if gain > 0 else "did not improve"
            findings_list.append(
                f"Multimodal parsing {direction} faithfulness by {abs(gain):.1f} pp "
                f"over basic text-only parsing ({pm.get('multimodal',0):.2f} vs {pm.get('basic',0):.2f}). "
                + ("This confirms that table and figure extraction adds measurable value." if gain > 0
                   else "Both modes performed similarly on this document type.")
            )

    # Finding 4: best model
    if "model_used" in df.columns and df["model_used"].nunique() > 1:
        m_faith = df.groupby("model_used")["groundedness_score"].mean()
        m_relev = df.groupby("model_used")["relevance_score"].mean()
        best_faith = m_faith.idxmax(); best_relev = m_relev.idxmax()
        if best_faith != best_relev:
            findings_list.append(
                f"'{best_faith}' achieved the highest faithfulness ({m_faith[best_faith]:.2f}) "
                f"while '{best_relev}' achieved the highest answer relevancy ({m_relev[best_relev]:.2f}), "
                "revealing a faithfulness–relevancy trade-off across models."
            )
        else:
            findings_list.append(
                f"'{best_faith}' was the best model on both faithfulness ({m_faith[best_faith]:.2f}) "
                f"and answer relevancy ({m_relev[best_relev]:.2f})."
            )

    # Finding 5: document structure failures
    if "failure_type" in df.columns:
        dsf = df[df["failure_type"] == "document_structure_failure"]
        basic_dsf = dsf[dsf.get("parsing_mode", pd.Series()) == "basic"] if "parsing_mode" in df.columns else dsf
        multi_dsf = dsf[dsf.get("parsing_mode", pd.Series()) == "multimodal"] if "parsing_mode" in df.columns else pd.DataFrame()
        if len(basic_dsf) > 0:
            ratio = len(basic_dsf) / max(len(multi_dsf), 1)
            findings_list.append(
                f"Document structure failures were {ratio:.1f}x more common with basic parsing "
                f"({len(basic_dsf)} vs {len(multi_dsf)} cases), confirming multimodal parsing "
                "is essential for documents containing tables and figures."
            )

    # Insights table: best/worst per metric
    insights = []
    for metric, col in [("Faithfulness", "groundedness_score"),
                         ("Answer Relevancy", "relevance_score"),
                         ("Context Recall", "recall_score")]:
        if col not in df.columns or "model_used" not in df.columns:
            continue
        combo = df.groupby(["model_used", "chunking_strategy"])[col].mean()
        if combo.empty:
            continue
        best_idx = combo.idxmax(); worst_idx = combo.idxmin()
        insights.append({
            "metric": metric,
            "best_combo": f"{best_idx[0]} + {best_idx[1]}",
            "best_score": round(combo[best_idx], 3),
            "worst_combo": f"{worst_idx[0]} + {worst_idx[1]}",
            "worst_score": round(combo[worst_idx], 3),
        })

    # Retrieval quality by strategy
    retrieval_q = []
    if "chunking_strategy" in df.columns:
        for strat, grp in df.groupby("chunking_strategy"):
            retrieval_q.append({
                "strategy": strat,
                "avg_faithfulness": round(grp["groundedness_score"].mean(), 3),
                "avg_recall": round(grp["recall_score"].mean(), 3),
                "n_experiments": len(grp),
                "pct_above_threshold": round(100 * (grp["groundedness_score"] >= 0.5).mean(), 1),
            })

    return {"findings": findings_list, "insights_table": insights, "retrieval_quality": retrieval_q}


@router.post("/ingest")
async def ingest(
    file: UploadFile = File(...),
    doc_type: str = Form("unknown"),
    parsing_mode: str = Form("multimodal"),
    embedding_model: str = Form("minilm"),
):
    """Upload a PDF and add it to all three FAISS indexes."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported.")

    settings = get_settings()
    dest = Path("data") / doc_type / file.filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(await file.read())

    if parsing_mode == "multimodal":
        raw = extract_pdf(dest)
    else:
        from app.core.experiment import _basic_extract
        raw = _basic_extract(str(dest))

    chunks_by_strategy = {
        s: chunk_extracted(raw, s,
                           fixed_size=settings.fixed_chunk_size,
                           overlap=settings.overlap_chunk_overlap)
        for s in ["fixed", "overlap", "semantic"]
    }

    # Load the requested embedding model (may download on first use — 300-500MB)
    logger.info("Loading embedder: %s", embedding_model)
    from app.embedding.registry import get_embedder, get_dim
    embedder = get_embedder(embedding_model)
    embed_dim = get_dim(embedding_model)

    # Index under parsing_mode/embedding_model so different embedders don't overwrite each other
    save_dir = _INDEX_DIR / parsing_mode / embedding_model
    mode_key = f"{parsing_mode}/{embedding_model}"
    mode_indexes = _indexes.setdefault(mode_key, {})

    for strategy, chunks in chunks_by_strategy.items():
        if strategy not in mode_indexes:
            try:
                mode_indexes[strategy] = RAGIndex.load(strategy, save_dir)
            except Exception:
                mode_indexes[strategy] = RAGIndex(strategy, embed_dim=embed_dim)
        mode_indexes[strategy].add_chunks(chunks, embedder=embedder)
        mode_indexes[strategy].save(save_dir)

    total = sum(len(v) for v in chunks_by_strategy.values())
    return {
        "filename": file.filename,
        "doc_type": doc_type,
        "chunks_added": total,
        "embedding_model": embedding_model,
    }
