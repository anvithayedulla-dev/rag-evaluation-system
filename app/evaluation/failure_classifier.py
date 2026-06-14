"""
5-category failure taxonomy with subcategories.

Category     Subcategory               Detection signal
────────────────────────────────────────────────────────────────────
RETRIEVAL    missing_chunk             recall < 0.3 — chunk never ranked
             bad_ranking               chunk exists but ranked >10
             wrong_chunk_selected      BM25 top but irrelevant content
CONTEXT      context_truncation        answer needs >top-k chunks
             insufficient_context      retrieved but incomplete
HALLUCINATION model_confabulation      recall≥0.5 but faithfulness<0.4
             self_knowledge_bleed      model uses parametric knowledge
REASONING    incorrect_inference       had context, answer logically wrong
             calculation_error         numeric answer wrong despite data
MODALITY     chart_reading_failure     visual chunk retrieved, text model used
             table_parsing_failure     table chunk poorly extracted
NONE         —                         all scores above threshold
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)

F_THRESH = 0.5   # faithfulness threshold
R_THRESH = 0.4   # recall threshold
AR_THRESH = 0.4  # answer relevancy threshold


class FailureCategory(str, Enum):
    RETRIEVAL     = "retrieval"
    CONTEXT       = "context"
    HALLUCINATION = "hallucination"
    REASONING     = "reasoning"
    MODALITY      = "modality"
    NONE          = "none"


@dataclass
class FailureReport:
    category: FailureCategory
    subcategory: str
    explanation: str
    confidence: float


def classify(
    faithfulness: Optional[float],
    answer_relevancy: Optional[float],
    context_recall: Optional[float],
    retrieved_chunk_types: list[str],
    retrieved_chunk_ids: list[str],
    model_name: str,
    hallucination_score: float = 0.0,
) -> FailureReport:

    f  = faithfulness or 0.0
    ar = answer_relevancy or 0.0
    r  = context_recall or 0.0

    has_visual = any(t in ("screenshot", "image", "table") for t in retrieved_chunk_types)
    is_text_only_model = model_name != "gemini-flash"

    # ── MODALITY ──────────────────────────────────────────────────────────────
    if has_visual and is_text_only_model and r < R_THRESH:
        sub = "chart_reading_failure" if any(t == "screenshot" for t in retrieved_chunk_types) \
              else "table_parsing_failure"
        return FailureReport(
            category=FailureCategory.MODALITY,
            subcategory=sub,
            explanation=(
                f"Answer required visual content (types: {set(retrieved_chunk_types)}) "
                f"but '{model_name}' is text-only. Faithfulness={f:.2f}, recall={r:.2f}. "
                "Use Gemini Flash for chart/table questions."
            ),
            confidence=0.92,
        )

    # ── ALL GOOD ──────────────────────────────────────────────────────────────
    if f >= F_THRESH and r >= R_THRESH and ar >= AR_THRESH:
        return FailureReport(
            category=FailureCategory.NONE,
            subcategory="none",
            explanation=f"All scores above threshold (F={f:.2f} R={r:.2f} AR={ar:.2f}).",
            confidence=1.0,
        )

    # ── HALLUCINATION ─────────────────────────────────────────────────────────
    if r >= R_THRESH and f < F_THRESH:
        sub = "self_knowledge_bleed" if hallucination_score > 0.6 else "model_confabulation"
        return FailureReport(
            category=FailureCategory.HALLUCINATION,
            subcategory=sub,
            explanation=(
                f"Retrieval was adequate (recall={r:.2f}) but faithfulness={f:.2f}. "
                f"Hallucination score={hallucination_score:.2f}. "
                "Model generated claims not entailed by the retrieved context."
            ),
            confidence=0.88,
        )

    # ── RETRIEVAL ─────────────────────────────────────────────────────────────
    if r < 0.3:
        unique_pages = len({cid.split("::")[1] for cid in retrieved_chunk_ids if "::" in cid})
        sub = "missing_chunk" if unique_pages <= 2 else "bad_ranking"
        return FailureReport(
            category=FailureCategory.RETRIEVAL,
            subcategory=sub,
            explanation=(
                f"Context recall={r:.2f} — relevant chunk not in top-k. "
                f"Retrieved from {unique_pages} unique page(s). "
                "Possible causes: wrong embedding space, poor BM25 keyword overlap, "
                "or answer exists in un-indexed section."
            ),
            confidence=0.82,
        )

    # ── CONTEXT ───────────────────────────────────────────────────────────────
    if 0.3 <= r < R_THRESH and f < F_THRESH:
        return FailureReport(
            category=FailureCategory.CONTEXT,
            subcategory="insufficient_context",
            explanation=(
                f"Partial retrieval (recall={r:.2f}) — some relevant chunks retrieved "
                f"but not enough for a complete answer. Faithfulness={f:.2f}. "
                "Try larger top-k or sliding window chunking."
            ),
            confidence=0.75,
        )

    # ── REASONING ─────────────────────────────────────────────────────────────
    if r >= R_THRESH and f >= F_THRESH and ar < AR_THRESH:
        return FailureReport(
            category=FailureCategory.REASONING,
            subcategory="incorrect_inference",
            explanation=(
                f"Context was present and faithful (F={f:.2f}, R={r:.2f}) but "
                f"answer relevancy={ar:.2f}. Model answered adjacent to but not "
                "exactly what was asked — reasoning or instruction following failure."
            ),
            confidence=0.70,
        )

    return FailureReport(
        category=FailureCategory.CONTEXT,
        subcategory="context_truncation",
        explanation=f"F={f:.2f} R={r:.2f} AR={ar:.2f} — likely context window truncation.",
        confidence=0.50,
    )
