"""
Standard IR evaluation metrics: Precision@K, Recall@K, MRR, NDCG@K.
Used in BEIR and MTEB benchmarks for RAG retrieval evaluation.
"""

import math
import re


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.lower()))


def _is_relevant(chunk_text: str, ground_truth: str, threshold: float = 0.3) -> bool:
    if not ground_truth or not chunk_text:
        return False
    gt_tokens = _tokenize(ground_truth)
    chunk_tokens = _tokenize(chunk_text)
    if not gt_tokens:
        return False
    return len(gt_tokens & chunk_tokens) / len(gt_tokens) >= threshold


def find_relevant_ids(chunk_texts: dict, ground_truth: str) -> set:
    return {cid for cid, text in chunk_texts.items() if _is_relevant(text, ground_truth)}


def precision_at_k(retrieved_ids: list, relevant_ids: set, k: int) -> float:
    hits = sum(1 for cid in retrieved_ids[:k] if cid in relevant_ids)
    return round(hits / k, 4) if k > 0 else 0.0


def recall_at_k(retrieved_ids: list, relevant_ids: set, k: int) -> float:
    if not relevant_ids:
        return 0.0
    hits = sum(1 for cid in retrieved_ids[:k] if cid in relevant_ids)
    return round(hits / len(relevant_ids), 4)


def mean_reciprocal_rank(retrieved_ids: list, relevant_ids: set) -> float:
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return round(1.0 / rank, 4)
    return 0.0


def ndcg_at_k(retrieved_ids: list, relevant_ids: set, k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, cid in enumerate(retrieved_ids[:k]) if cid in relevant_ids)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant_ids), k)))
    return round(dcg / ideal, 4) if ideal > 0 else 0.0


def compute_all(retrieved_ids: list, relevant_ids: set, k: int = 5) -> dict:
    return {
        "precision_at_k": precision_at_k(retrieved_ids, relevant_ids, k),
        "recall_at_k":    recall_at_k(retrieved_ids, relevant_ids, k),
        "mrr":            mean_reciprocal_rank(retrieved_ids, relevant_ids),
        "ndcg_at_k":      ndcg_at_k(retrieved_ids, relevant_ids, k),
    }
