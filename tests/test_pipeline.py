"""
Smoke tests for the core pipeline components.
Run with:  pytest tests/ -v
"""

import base64
import io
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# 1. Chunker
# ---------------------------------------------------------------------------

def test_fixed_chunker_produces_chunks():
    from app.types import ExtractedChunk
    from app.rag.chunker import chunk_extracted

    long_text = "This is a sentence. " * 300  # ~600 words
    ec = ExtractedChunk(
        chunk_id="test::p1::text",
        doc_path="test.pdf",
        page_num=1,
        content_type="text",
        text=long_text,
        image_b64=None,
        metadata={},
    )
    chunks = chunk_extracted([ec], strategy="fixed", fixed_size=512, overlap=0)
    assert len(chunks) >= 1
    for c in chunks:
        assert c.text is not None
        assert len(c.text) > 0


def test_overlap_chunker_has_more_chunks_than_fixed():
    from app.types import ExtractedChunk
    from app.rag.chunker import chunk_extracted

    text = "Word " * 2000
    ec = ExtractedChunk("id", "f.pdf", 1, "text", text, None, {})
    fixed = chunk_extracted([ec], strategy="fixed", fixed_size=512, overlap=0)
    overlap = chunk_extracted([ec], strategy="overlap", fixed_size=512, overlap=100)
    assert len(overlap) >= len(fixed)


def test_semantic_chunker_splits_on_paragraphs():
    from app.types import ExtractedChunk
    from app.rag.chunker import chunk_extracted

    text = "First paragraph with enough content to form a chunk.\n\nSecond paragraph here.\n\nThird paragraph."
    ec = ExtractedChunk("id", "f.pdf", 1, "text", text, None, {})
    chunks = chunk_extracted([ec], strategy="semantic")
    assert len(chunks) >= 1


def test_image_chunk_passes_through():
    from app.types import ExtractedChunk
    from app.rag.chunker import chunk_extracted

    # Create a minimal base64 PNG (1×1 red pixel)
    img = b'\x89PNG\r\n\x1a\n' + b'\x00' * 100
    b64 = base64.b64encode(img).decode()
    ec = ExtractedChunk("img_id", "f.pdf", 1, "image", None, b64, {})
    chunks = chunk_extracted([ec], strategy="fixed")
    assert len(chunks) == 1
    assert chunks[0].image_b64 == b64


# ---------------------------------------------------------------------------
# 2. FAISS index
# ---------------------------------------------------------------------------

def test_faiss_index_add_and_search(monkeypatch):
    """Mock the embedder so torch is not required."""
    import sys, types as _types
    fake_embedder = _types.ModuleType("app.parsing.embedder")
    fake_embedder.embed_text = lambda texts: np.random.rand(len(texts), 512).astype(np.float32)
    fake_embedder.embed_image_b64 = lambda b64: np.random.rand(1, 512).astype(np.float32)
    monkeypatch.setitem(sys.modules, "app.parsing.embedder", fake_embedder)

    from app.rag.indexer import RAGIndex
    from app.types import TextChunk

    idx = RAGIndex("test")
    chunk = TextChunk(
        chunk_id="c1", doc_path="f.pdf", page_num=1,
        content_type="text", strategy="fixed",
        text="The quick brown fox jumps over the lazy dog",
        image_b64=None, metadata={},
    )
    idx.add_chunks([chunk])
    assert idx.faiss_index.ntotal == 1
    query_vec = np.random.rand(1, 512).astype(np.float32)
    results = idx.search(query_vec, top_k=1)
    assert len(results) == 1
    assert results[0][1].chunk_id == "c1"


def test_faiss_index_save_load(tmp_path, monkeypatch):
    import sys, types as _types
    fake_embedder = _types.ModuleType("app.parsing.embedder")
    fake_embedder.embed_text = lambda texts: np.random.rand(len(texts), 512).astype(np.float32)
    fake_embedder.embed_image_b64 = lambda b64: np.random.rand(1, 512).astype(np.float32)
    monkeypatch.setitem(sys.modules, "app.parsing.embedder", fake_embedder)

    from app.rag.indexer import RAGIndex
    from app.types import TextChunk

    idx = RAGIndex("fixed")
    chunk = TextChunk("c1", "f.pdf", 1, "text", "fixed", "Sample text chunk", None, {})
    idx.add_chunks([chunk])
    idx.save(tmp_path)
    loaded = RAGIndex.load("fixed", tmp_path)
    assert loaded.faiss_index.ntotal == 1
    assert loaded.chunk_store[0].chunk_id == "c1"


# ---------------------------------------------------------------------------
# 3. Failure classifier
# ---------------------------------------------------------------------------

def test_failure_classifier_detects_hallucination():
    from app.eval.ragas_eval import EvalScores
    from app.eval.failure_classifier import classify_failure, FailureType

    scores = EvalScores(faithfulness=0.2, answer_relevancy=0.8, context_recall=0.7, raw={})
    report = classify_failure(scores, [], "What is X?", "X is 42 because I know it.")
    assert report.failure_type == FailureType.LLM_HALLUCINATION


def test_failure_classifier_detects_missing_context():
    from app.eval.ragas_eval import EvalScores
    from app.eval.failure_classifier import classify_failure, FailureType

    scores = EvalScores(faithfulness=0.3, answer_relevancy=0.5, context_recall=0.2, raw={})
    report = classify_failure(scores, [], "What is Y?", "Not sure.")
    assert report.failure_type in (FailureType.MISSING_CONTEXT, FailureType.WRONG_CHUNK_BOUNDARY)


def test_failure_classifier_returns_none_for_good_scores():
    from app.eval.ragas_eval import EvalScores
    from app.eval.failure_classifier import classify_failure, FailureType

    scores = EvalScores(faithfulness=0.9, answer_relevancy=0.85, context_recall=0.8, raw={})
    report = classify_failure(scores, [], "Q?", "A.")
    assert report.failure_type == FailureType.NONE


# ---------------------------------------------------------------------------
# 4. Database logger
# ---------------------------------------------------------------------------

def test_db_log_and_fetch(monkeypatch, tmp_path):
    db_path = tmp_path / "test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    # Reset cached engine
    import app.db.session as sess
    sess._engine = None
    sess._SessionLocal = None
    sess.init_db()

    from app.eval.ragas_eval import EvalScores
    from app.eval.failure_classifier import FailureReport, FailureType
    from app.db.logger import log_result, fetch_all_results

    scores = EvalScores(faithfulness=0.8, answer_relevancy=0.75, context_recall=0.7, raw={})
    failure = FailureReport(FailureType.NONE, 1.0, "All good.", scores)

    row_id = log_result(
        query="Test question?",
        answer="Test answer.",
        model_used="llama3",
        chunking_strategy="fixed",
        doc_type="sec",
        parsing_mode="basic",
        scores=scores,
        failure=failure,
        retrieved_chunk_ids=["c1", "c2"],
    )
    assert isinstance(row_id, int)

    rows = fetch_all_results()
    assert len(rows) == 1
    assert rows[0]["query"] == "Test question?"
    assert abs(rows[0]["groundedness_score"] - 0.8) < 0.001
