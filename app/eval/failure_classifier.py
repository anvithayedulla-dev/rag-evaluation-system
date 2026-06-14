"""
5-category failure classifier — real detection logic for each type.

Types:
1. wrong_chunk_boundary  — answer split across chunk borders
2. missing_context       — needs multi-chunk info, only got one
3. semantic_mismatch     — high BM25 rank but low faithfulness
4. llm_ignored_context   — good retrieval but model hallucinated
5. document_structure_failure — table/figure not parsed correctly
6. retrieval             — chunk never reached top-k
7. context               — chunk retrieved but insufficient
8. hallucination         — model invented facts
9. modality              — visual content, text model failed
10. none                 — all scores good
"""

import logging
import re
from dataclasses import dataclass
from enum import Enum

from app.eval.ragas_eval import EvalScores
from app.types import RetrievedChunk

logger = logging.getLogger(__name__)

F_THRESH  = 0.5
R_THRESH  = 0.4
AR_THRESH = 0.4

VISUAL_KEYWORDS = re.compile(
    r"\b(table|figure|chart|graph|diagram|image|picture|plot|"
    r"percent|percentage|increase|decrease|trend|number|value|score)\b",
    re.IGNORECASE,
)


class FailureType(str, Enum):
    RETRIEVAL                  = "retrieval"
    CONTEXT                    = "context"
    HALLUCINATION              = "hallucination"
    REASONING                  = "reasoning"
    MODALITY                   = "modality"
    WRONG_CHUNK_BOUNDARY       = "wrong_chunk_boundary"
    MISSING_CONTEXT            = "missing_context"
    SEMANTIC_MISMATCH          = "semantic_mismatch"
    LLM_HALLUCINATION          = "llm_hallucination"
    DOCUMENT_STRUCTURE_FAILURE = "document_structure_failure"
    NONE                       = "none"


@dataclass
class FailureReport:
    failure_type: FailureType
    confidence: float
    explanation: str
    scores: EvalScores


def classify_failure(
    scores: EvalScores,
    retrieved: list,   # list[RetrievedChunk] or list[str]
    query: str,
    answer: str,
) -> FailureReport:
    f  = scores.faithfulness    or 0.0
    r  = scores.context_recall  or 0.0
    ar = scores.answer_relevancy or 0.0

    # Normalise retrieved to objects if strings were passed
    retrieved_objs = [x for x in retrieved if hasattr(x, "chunk")]

    # ── All good ──────────────────────────────────────────────────────────────
    if f >= F_THRESH and r >= R_THRESH and ar >= AR_THRESH:
        return FailureReport(FailureType.NONE, 1.0, "All scores above threshold.", scores)

    # ── 5. Document structure failure ─────────────────────────────────────────
    # Question asks about a visual element AND faithfulness is low
    if VISUAL_KEYWORDS.search(query) and f < 0.3:
        return FailureReport(
            FailureType.DOCUMENT_STRUCTURE_FAILURE, 0.87,
            f"Query mentions visual/numeric content ('{_first_match(query)}') "
            f"but faithfulness={f:.2f}. "
            "Answer likely came from a table or figure that basic parsing failed to extract. "
            "Switch to multimodal parsing to fix this.",
            scores,
        )

    # ── Modality ──────────────────────────────────────────────────────────────
    has_visual = any(
        getattr(c.chunk, "content_type", "") in ("screenshot", "table", "image")
        for c in retrieved_objs
    )
    if has_visual and f < F_THRESH and r < R_THRESH:
        return FailureReport(
            FailureType.MODALITY, 0.9,
            f"Visual/table chunk retrieved but faithfulness={f:.2f}, recall={r:.2f}. "
            "Text-only model cannot read chart/image data. Use Gemini Flash.",
            scores,
        )

    # ── 4. LLM ignored context ────────────────────────────────────────────────
    # Good retrieval but model hallucinated
    if r >= 0.6 and f < 0.2:
        return FailureReport(
            FailureType.LLM_HALLUCINATION, 0.91,
            f"Context recall={r:.2f} (retrieval excellent) but faithfulness={f:.2f}. "
            "Model received the correct chunks but generated unsupported claims. "
            "Stronger instruction-following model (llama3-70b, qwen3) may fix this.",
            scores,
        )

    # ── Hallucination ─────────────────────────────────────────────────────────
    if r >= R_THRESH and f < F_THRESH:
        return FailureReport(
            FailureType.HALLUCINATION, 0.88,
            f"Context recall={r:.2f} (retrieval ok) but faithfulness={f:.2f}. "
            "Model generated claims not entailed by retrieved context.",
            scores,
        )

    # ── 1. Wrong chunk boundary ───────────────────────────────────────────────
    unique_pages = {getattr(c.chunk, "page_num", None) for c in retrieved_objs}
    if f < F_THRESH and len(retrieved_objs) > 1 and len(unique_pages) == 1:
        return FailureReport(
            FailureType.WRONG_CHUNK_BOUNDARY, 0.78,
            f"Multiple chunks from page {unique_pages} but faithfulness={f:.2f}. "
            "Answer was split across a chunk boundary. "
            "Semantic or sliding-window chunking would keep this answer intact.",
            scores,
        )

    # ── 2. Missing context ────────────────────────────────────────────────────
    # Low recall + very few chunks retrieved
    if r < 0.3 and len(retrieved_objs) <= 2:
        return FailureReport(
            FailureType.MISSING_CONTEXT, 0.80,
            f"Context recall={r:.2f} with only {len(retrieved_objs)} chunks retrieved. "
            "Question needs information spread across multiple sections "
            "but retrieval only found one relevant chunk. Increase top_k or use sliding window.",
            scores,
        )

    # ── Retrieval failure ─────────────────────────────────────────────────────
    if r < 0.3:
        return FailureReport(
            FailureType.RETRIEVAL, 0.82,
            f"Context recall={r:.2f}. "
            "Relevant chunk was not in top-k — answer exists in the document "
            "but the retriever missed it. Try a different embedding model or chunking strategy.",
            scores,
        )

    # ── 3. Semantic mismatch ──────────────────────────────────────────────────
    bm25_top = any(
        getattr(c, "bm25_rank", None) is not None and c.bm25_rank <= 2
        for c in retrieved_objs
    )
    if bm25_top and f < F_THRESH and r < R_THRESH:
        return FailureReport(
            FailureType.SEMANTIC_MISMATCH, 0.75,
            f"BM25 top-2 but faithfulness={f:.2f}, recall={r:.2f}. "
            "Keyword overlap retrieved a superficially related chunk that lacks the actual answer. "
            "Dense-only retrieval or reranking would fix this.",
            scores,
        )

    # ── Context insufficient ──────────────────────────────────────────────────
    if r < R_THRESH:
        return FailureReport(
            FailureType.CONTEXT, 0.75,
            f"Context recall={r:.2f}. Chunk retrieved but answer needed more surrounding context. "
            "Try larger chunk size or overlap strategy.",
            scores,
        )

    # ── Reasoning ─────────────────────────────────────────────────────────────
    if r >= R_THRESH and f >= F_THRESH and ar < AR_THRESH:
        return FailureReport(
            FailureType.REASONING, 0.65,
            f"Retrieval and faithfulness ok but answer_relevancy={ar:.2f}. "
            "Model retrieved correct context but failed to synthesise the right answer.",
            scores,
        )

    return FailureReport(
        FailureType.CONTEXT, 0.5,
        f"faithfulness={f:.2f}, recall={r:.2f}, relevancy={ar:.2f}.",
        scores,
    )


def _first_match(text: str) -> str:
    m = VISUAL_KEYWORDS.search(text)
    return m.group(0) if m else ""
